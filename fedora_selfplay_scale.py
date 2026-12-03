"""Supervise private localhost matches and train from verified two-seat rollouts."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
from pickle import UnpicklingError
import shutil
import signal
import socket
import subprocess
import sys
import time

from fedora_selfplay import (
    BACKENDS, MESA_VULKAN_DRIVER, PINNED_HISTORY_PERCENT, add_pinned_history_arguments,
    atomic_json, emit, load_pinned_history, resolve_pinned_history_arguments,
)


GPU_PRESSURE_LIMIT = 95
VRAM_PRESSURE_LIMIT = 93
VRAM_PER_VULKAN_PAIR_MIB = 580
RAM_PER_BOOTING_PAIR_GIB = 1.25
RAMP_INTERVAL_SECONDS = 10
CAUTIOUS_RAMP_INTERVAL_SECONDS = 35
START_CPU_LIMIT = 80
RECOVERY_CPU_LIMIT = 70
RECOVERY_CHECKS = 6
FIRST_COOLDOWN_SECONDS = 45
MAX_COOLDOWN_SECONDS = 300
POLL_INTERVAL_SECONDS = 5
UPDATE_MIN_ROLLOUTS = 4
UPDATE_MIN_SAMPLES = 2000
UPDATE_MAX_WAIT_SECONDS = 25
STARTUP_FAILURE_LIMIT = 3
THROUGHPUT_WINDOW_SECONDS = 300
CAPACITY_DRAIN_MARKER = "capacity-drain.json"


@dataclass
class Lane:
    process: subprocess.Popen
    path: Path
    started: float
    backend: str
    offset: int = 0
    verified: int = 0
    attempted: int = 0
    unverified_streak: int = 0
    booted: int = 0
    last_match: float = 0.0
    exploration: bool = False
    league: bool = False

    def poll(self):
        completed = []
        with (self.path / "worker.jsonl").open("rb") as log:
            log.seek(self.offset)
            while (line := log.readline()).endswith(b"\n"):
                self.offset = log.tell()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "seat_booted":
                    self.booted += 1
                elif event.get("event") == "match_finished":
                    self.attempted += 1
                    if event["verified"] and event["samples"] > 0:
                        self.verified += 1
                        self.unverified_streak = 0
                        completed.append(event["samples"])
                    else:
                        self.unverified_streak += 1
                        completed.append(0)
                    self.last_match = time.monotonic()
        return completed

    def stop(self):
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        # The controller gets time to neutralize and close its child emulators.
        try:
            self.process.wait(timeout=14)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=4)


@dataclass
class CapacityControl:
    path: Path
    max_pairs: int = 0
    read_error: str | None = None
    draining: Lane | None = None
    drain_error: str | None = None

    def effective_limit(self, cli_limit):
        try:
            source = json.loads(self.path.read_bytes())
            limit = source.get("max_pairs") if isinstance(source, dict) else None
            if type(limit) is not int or limit < 1:
                raise ValueError("max_pairs must be a positive integer")
        except FileNotFoundError:
            self.max_pairs = 0
            self.read_error = None
        except (OSError, ValueError) as error:
            self.read_error = str(error)
        else:
            self.max_pairs = limit
            self.read_error = None
        return min((limit for limit in (cli_limit, self.max_pairs) if limit), default=0)

    def rebalance(self, lanes, limit, proven_matches=1):
        if self.draining not in lanes:
            self.draining = None
        self.drain_error = None
        if not limit or len(lanes) <= limit:
            if self.draining is not None:
                try:
                    (self.draining.path / CAPACITY_DRAIN_MARKER).unlink(missing_ok=True)
                except OSError as error:
                    self.drain_error = str(error)
                else:
                    emit("capacity_drain_cancelled", pair=self.draining.path.name)
                    self.draining = None
            return
        if self.draining is not None:
            return
        drainable = (lane for lane in lanes if lane.backend in {"VULKAN_CPU", "NULL"})
        lane = max(drainable, key=lambda candidate: (candidate.verified < proven_matches, candidate.started), default=None)
        if lane is None:
            self.drain_error = "no software Vulkan or null pair available for graceful drain"
            return
        request = {"reason": "runtime capacity cap", "max_pairs": limit, "requested_at": time.time()}
        try:
            atomic_json(lane.path / CAPACITY_DRAIN_MARKER, request)
        except OSError as error:
            self.drain_error = str(error)
            return
        self.draining = lane
        emit("capacity_drain_requested", pair=lane.path.name, max_pairs=limit)

    def status(self, limit):
        return {"path": str(self.path), "requested_max_pairs": self.max_pairs or None,
                "effective_max_pairs": limit or None, "read_error": self.read_error,
                "draining_pair": self.draining.path.name if self.draining is not None else None,
                "drain_error": self.drain_error}


@dataclass
class RampRecovery:
    reason: str | None = None
    last_limit: str | None = None
    resume_at: float = 0.0
    cooldown_seconds: int = 0
    quiet_checks: int = 0
    cautious: bool = False

    def pause(self, now, reason):
        if self.reason is not None:
            return False
        self.reason = self.last_limit = reason
        self.cautious = True
        self.quiet_checks = 0
        self.cooldown_seconds = min(MAX_COOLDOWN_SECONDS, max(FIRST_COOLDOWN_SECONDS, self.cooldown_seconds * 2))
        self.resume_at = now + self.cooldown_seconds
        return True

    def observe(self, now, headroom):
        if self.reason is None:
            return False
        self.quiet_checks = self.quiet_checks + 1 if headroom else 0
        if now < self.resume_at or self.quiet_checks < RECOVERY_CHECKS:
            return False
        self.reason = None
        self.quiet_checks = 0
        return True


class HostLoad:
    def __init__(self):
        self.previous = None

    def sample(self, directory):
        slots = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        counters = (sum(slots), slots[3] + slots[4])
        cpu = 0.0
        if self.previous is not None:
            before, idle = self.previous
            cpu = (1 - (counters[1] - idle) / max(1, counters[0] - before)) * 100
        self.previous = counters
        memory = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, value = line.split(":", 1)
            if name in ("MemTotal", "MemAvailable"):
                memory[name] = int(value.split()[0]) / 1024**2
        gpu = vram = used = total = None
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=4,
            )
            gpu, used, total = (float(part) for part in output.splitlines()[0].split(","))
            vram = 100 * used / total
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return {"cpu": round(cpu, 1), "gpu": gpu, "vram": round(vram, 1) if vram is not None else None,
                "vram_used_mib": used, "vram_total_mib": total,
                "ram_available_gib": round(memory["MemAvailable"], 2),
                "disk_free_gib": round(shutil.disk_usage(directory).free / 1024**3, 2)}


def gpu_pressure(load):
    for key, limit in (("gpu", GPU_PRESSURE_LIMIT), ("vram", VRAM_PRESSURE_LIMIT)):
        if load[key] is not None and load[key] >= limit:
            return f"{key} at or above {limit}%"
    return None


def pressure(load, backend, *, limit_cpu=True):
    if load["disk_free_gib"] < 1:
        return "disk free below 1 GiB"
    if load["ram_available_gib"] < 2:
        return "available memory below 2 GiB"
    if limit_cpu and load["cpu"] >= 90:
        return "cpu at or above 90%"
    if backend in ("OPENGL", "VULKAN"):
        return gpu_pressure(load)
    return None


def choose_backend(backend, load, lanes, baseline_vram):
    if backend != "AUTO":
        return backend
    used = load["vram_used_mib"]
    total = load["vram_total_mib"]
    if used is None or not total or gpu_pressure(load):
        return "VULKAN_CPU"
    # Compare the measured load and the expected peak without counting booted pairs twice.
    device_pairs = sum(lane.backend == "VULKAN" for lane in lanes)
    projected = max(used + VRAM_PER_VULKAN_PAIR_MIB,
                    (baseline_vram or 0) + (device_pairs + 1) * VRAM_PER_VULKAN_PAIR_MIB)
    return "VULKAN" if projected < total * VRAM_PRESSURE_LIMIT / 100 else "VULKAN_CPU"


def launch(args, model, queue, number, backend, *, exploration=False):
    path = args.directory / f"pair-{number:02d}"
    path.mkdir()
    arena = getattr(args, "arena", False)
    league = getattr(args, "league_champion", None) is not None
    worker = Path(__file__).with_name("fedora_arena_pilot.py" if arena else "fedora_selfplay.py")
    command = [
        "unshare", "--user", "--map-root-user", "--net", "sh", "-c", 'ip link set lo up && exec "$@"', "indexai",
        sys.executable, "-B", "-u", str(worker),
        *(["--collect"] if arena else []),
        "--exe", str(args.exe), "--iso", str(args.iso), "--save-template", str(args.save_template),
        "--checkpoint", str(model), "--queue", str(queue), "--directory", str(path / "clients"),
        "--backend", backend, "--render-skip", str(args.render_skip),
        "--second-slot", str(args.second_slot), "--seed", str(args.seed + number * 7919),
    ]
    if args.opponent_history_percent and not exploration and not league:
        command.extend(("--opponent-history", str(args.directory / "checkpoints"),
                        "--opponent-history-percent", str(args.opponent_history_percent)))
    if exploration or league:
        command.extend(("--explore-directory", str(args.exploration_directory),
                        "--explore-temperature", str(args.exploration_temperature)))
    if league:
        command.extend(("--league-champion", str(args.league_champion), "--league-history", str(args.league_history)))
    approved = getattr(args, "approved_opponents", None)
    if arena and approved is not None and not exploration:
        command.extend(("--approved-opponents", str(approved),
                        "--approved-opponent-percent", str(args.approved_opponent_percent)))
    low_health_percent = getattr(args, "low_health_percent", 0)
    if arena and low_health_percent:
        command.extend(("--low-health-percent", str(low_health_percent)))
    style_archive = getattr(args, "opponent_style_archive", None)
    if arena and style_archive is not None:
        command.extend(("--opponent-style-archive", str(style_archive)))
    if not arena and args.opponent_history_percent:
        pinned_paths = getattr(args, "opponent_history_pinned", ())
        pinned_share = getattr(args, "opponent_history_pinned_percent", PINNED_HISTORY_PERCENT)
        if pinned_paths and pinned_share:
            command.extend(("--opponent-history-pinned-percent", str(pinned_share)))
            for checkpoint in pinned_paths:
                command.extend(("--opponent-history-pinned", str(checkpoint)))
    if not arena and getattr(args, "guest_combat_clock", False):
        command.append("--guest-combat-clock")
    with (path / "worker.jsonl").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    emit("pair_added", number=number, pid=process.pid, backend=backend, exploration=exploration or league, league=league)
    return Lane(process, path, time.monotonic(), backend, exploration=exploration, league=league)


def train_queue(policy, queue, journal, *, load_rollout=None, publish_not_before=None):
    if load_rollout is None:
        from fedora_selfplay_policy import SelfPlayRollout

        load_rollout = SelfPlayRollout.load

    # Generation change proves whether an update committed before a restart.
    if journal.is_file():
        state = json.loads(journal.read_text(encoding="utf-8"))
        if policy.generation > state["generation"]:
            for file in state["files"]:
                (queue / file).unlink(missing_ok=True)
        journal.unlink()
    paths = sorted((not path.name.startswith("cvn-"), path.stat().st_mtime_ns, path)
                   for path in queue.glob("*.pt"))[:32]
    rollouts = []
    for _, modified, path in paths:
        try:
            rollouts.append((modified, path, load_rollout(path)))
        except (OSError, ValueError, RuntimeError, EOFError, UnpicklingError) as exc:
            emit("rollout_rejected", path=path.name, reason=str(exc))
            path.rename(path.with_suffix(".rejected"))
    if not rollouts:
        return
    oldest_age = max(0.0, (time.time_ns() - min(modified for modified, _, _ in rollouts)) / 1e9)
    samples = sum(rollout.training_samples for _, _, rollout in rollouts)
    # Flush before the next poll would put the oldest rollout over its wait budget.
    if (len(rollouts) < UPDATE_MIN_ROLLOUTS and samples < UPDATE_MIN_SAMPLES
            and oldest_age + POLL_INTERVAL_SECONDS < UPDATE_MAX_WAIT_SECONDS):
        return {"rollouts": len(rollouts), "samples": samples, "oldest_age_seconds": round(oldest_age, 1)}
    paths = [path for _, path, _ in rollouts]
    atomic_json(journal, {"generation": policy.generation, "files": [path.name for path in paths]})
    options = {"publish_not_before": publish_not_before} if publish_not_before is not None else {}
    report = policy.update([rollout for _, _, rollout in rollouts], **options)
    for path in paths:
        path.unlink(missing_ok=True)
    journal.unlink()
    emit("update", **report)


def benchmark_directory(args):
    return args.directory / ("eval-pulse" if args.benchmark_inference == "pulse-greedy" else "eval")


def launch_benchmark(args, model, generation):
    directory = benchmark_directory(args) / f"generation-{generation:05d}"
    directory.mkdir(parents=True)
    frozen = directory / "frozen.pt"
    shutil.copyfile(model, frozen)
    frozen.chmod(0o400)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [
        "nice", "-n", "10", sys.executable, "-B", "-u", str(Path(__file__).with_name("fedora_fixed_benchmark.py")),
        "run", "--continuous", "--exe", str(args.benchmark_exe), "--iso", str(args.iso),
        "--roster", str(args.benchmark_roster), "--checkpoint", str(frozen),
        "--report", str(directory / "result.json"), "--port", str(port),
    ]
    if args.benchmark_inference == "pulse-greedy":
        command.extend(("--inference", args.benchmark_inference))
    with (directory / "eval.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    emit("benchmark_started", generation=generation, directory=str(directory), pid=process.pid)
    return process


def supervise(args):
    import torch

    torch.set_num_threads(1)
    arena = getattr(args, "arena", False)
    limit_cpu = not getattr(args, "no_cpu_limit", False)
    start_all = getattr(args, "start_all", False)
    min_update_interval = getattr(args, "min_update_interval", 0.0)
    exploration_pairs = getattr(args, "exploration_pairs", 0)
    league = getattr(args, "league_champion", None) is not None
    pinned_paths = getattr(args, "opponent_history_pinned", ())
    pinned_share = getattr(args, "opponent_history_pinned_percent", PINNED_HISTORY_PERCENT)
    if pinned_paths and pinned_share:
        load_pinned_history(pinned_paths)
    model = args.directory / "policy.pt"
    queue = args.directory / "queue"
    load_rollout = None
    kl_limit = args.ppo_kl_limit
    initial_generation = 0
    if arena:
        from fedora_arena_training import ArenaLearner, ArenaRollout, round_memory_version
        from fedora_selfplay_policy import ARENA_CONTROL_VERSION

        learner_options = {"ppo_kl_limit": kl_limit} if kl_limit is not None else {}
        if (args.opponent_history_percent or args.low_health_percent or args.priority_opponent is not None
                or args.fast_win_max_bonus is not None or args.arena_gae_lambda is not None):
            learner_options["action_version"] = ARENA_CONTROL_VERSION
        if args.linear_fast_win_reward:
            learner_options["linear_fast_win_reward"] = True
        if args.fast_win_max_bonus is not None:
            learner_options["fast_win_max_bonus"] = args.fast_win_max_bonus
        if args.arena_gae_lambda is not None:
            learner_options["gae_lambda"] = args.arena_gae_lambda
        if args.priority_opponent is not None:
            learner_options.update(priority_opponent=args.priority_opponent,
                                   priority_opponent_weight=args.priority_opponent_weight)
        policy = ArenaLearner(model, initial_checkpoint=args.initial_checkpoint, seed=args.seed,
                              device=args.learner_device,
                              round_memory_parent=getattr(args, "round_memory_parent", None),
                              opponent_style_parent=getattr(args, "opponent_style_parent", None), **learner_options)
        initial_generation = policy.base_generation
        kl_limit = policy._ppo_kl_limit

        def load_rollout(path):
            if policy.model.uses_round_memory and path.name.startswith("cvn-"):
                from fedora_arena_public_rollout import ArenaPublicRollout

                rollout = ArenaPublicRollout.load(path)
            else:
                rollout = ArenaRollout.load(path)
            if (rollout.lineage != policy.lineage
                    or not policy.base_generation <= rollout.native.generation <= policy.generation):
                raise ValueError("Structured rollout belongs to another training run or generation")
            if round_memory_version(rollout.round_memory) != policy.round_memory_version:
                raise ValueError("Structured rollout belongs to a different round memory architecture")
            return rollout
    else:
        from fedora_selfplay_policy import SelfPlayPolicy

        if args.initial_checkpoint is not None and not model.exists():
            initial = SelfPlayPolicy(args.initial_checkpoint, device="cpu", training=False)
            if initial.generation != 0:
                raise ValueError("A new self-play run must start from random generation zero")
            shutil.copyfile(args.initial_checkpoint, model)
        policy = SelfPlayPolicy(model, seed=args.seed, device=args.learner_device, training=True,
                                ppo_kl_limit=kl_limit)
    queue.mkdir(exist_ok=True)
    snapshots = args.directory / "checkpoints"
    snapshots.mkdir(exist_ok=True)
    if not model.is_file():
        policy.save()
    if policy.generation == initial_generation:
        initial_snapshot = snapshots / f"generation-{initial_generation:05d}.pt"
        if not initial_snapshot.exists():
            shutil.copyfile(model, initial_snapshot)
    load_monitor = HostLoad()
    baseline_vram = load_monitor.sample(args.directory)["vram_used_mib"]
    lanes = []
    count = max((int(path.name[5:]) for path in args.directory.glob("pair-*")
                 if path.is_dir() and path.name[5:].isdigit()), default=0)
    ramp = RampRecovery()
    capacity = CapacityControl(args.capacity_control) if args.capacity_control is not None else None
    startup_failures = 0
    consecutive_pressure = 0
    last_launch = float("-inf")
    started = time.monotonic()
    last_published = float("-inf")
    recent_results = deque()
    benchmark = None
    last_benchmark = max((int(path.name[11:]) for path in benchmark_directory(args).glob("generation-*")
                          if path.is_dir() and path.name[11:].isdigit()), default=0)
    try:
        while True:
            now = time.monotonic()
            for lane in lanes:
                was_pending = lane.verified < args.proven_matches
                recent_results.extend((now, samples, lane.exploration) for samples in lane.poll())
                if was_pending and lane.verified >= args.proven_matches:
                    startup_failures = 0
                    ramp.cooldown_seconds = 0
            publish_not_before = (last_published + min_update_interval
                                  if min_update_interval and last_published != float("-inf") else None)
            previous_generation = policy.generation
            learner_waiting = train_queue(policy, queue, args.directory / "update.json",
                                          load_rollout=load_rollout, publish_not_before=publish_not_before)
            if min_update_interval and policy.generation != previous_generation:
                last_published = time.monotonic()
            if policy.generation > 0 and policy.generation % 5 == 0:
                saved = snapshots / f"generation-{policy.generation:05d}.pt"
                if not saved.exists():
                    temporary = saved.with_suffix(".pending")
                    shutil.copyfile(model, temporary)
                    temporary.replace(saved)
            load = load_monitor.sample(args.directory)
            overloaded = pressure(load, args.backend, limit_cpu=limit_cpu)
            consecutive_pressure = consecutive_pressure + 1 if overloaded else 0
            for lane in list(lanes):
                reference = lane.last_match or lane.started
                returncode = lane.process.poll()
                drained = capacity is not None and capacity.draining is lane and returncode == 0
                if returncode is None and now - reference < args.stall_seconds:
                    if lane.unverified_streak < 4:
                        continue
                    reason = "four consecutive fights without a verified native result"
                elif drained:
                    reason = "runtime capacity drain"
                else:
                    reason = f"worker exited ({returncode})" if returncode is not None else "worker stalled"
                lane.stop()
                lanes.remove(lane)
                if not drained and lane.verified < args.proven_matches:
                    startup_failures += 1
                emit("pair_closed", pair=lane.path.name, backend=lane.backend, reason=reason,
                     startup_failures=startup_failures, verified_matches=lane.verified)
            pending = [lane for lane in lanes if lane.verified < args.proven_matches]
            stable = len(lanes) - len(pending)
            if consecutive_pressure >= 3:
                if ramp.pause(now, overloaded):
                    emit("scale_limit", verified_instances=stable * 2, reason=overloaded,
                         cooldown_seconds=ramp.cooldown_seconds, **load)
                for lane in reversed(pending):
                    lane.stop()
                    lanes.remove(lane)
                pending.clear()
            if startup_failures >= STARTUP_FAILURE_LIMIT and not pending:
                reason = f"{startup_failures} failed launches without a new verified pair"
                if ramp.pause(now, reason):
                    emit("scale_limit", verified_instances=stable * 2, reason=reason,
                         cooldown_seconds=ramp.cooldown_seconds)
                startup_failures = 0
            pair_limit = args.max_pairs
            if capacity is not None:
                pair_limit = capacity.effective_limit(args.max_pairs)
                capacity.rebalance(lanes, pair_limit, args.proven_matches)
            at_cap = bool(pair_limit and len(lanes) >= pair_limit)
            cap_reason = "runtime pair limit" if capacity is not None and capacity.max_pairs == pair_limit else "requested pair limit"
            ram_for_pair = 2 + (len(pending) + 1) * RAM_PER_BOOTING_PAIR_GIB
            if start_all and not ramp.cautious:
                ram_for_pair = 2
            enough_ram = load["ram_available_gib"] >= ram_for_pair
            if not at_cap and not pending and not enough_ram:
                reason = "too little available memory to start another pair"
                if ramp.pause(now, reason):
                    emit("scale_limit", verified_instances=stable * 2, reason=reason,
                         cooldown_seconds=ramp.cooldown_seconds, **load)
            if ramp.observe(now, not overloaded and enough_ram and (not limit_cpu or load["cpu"] < RECOVERY_CPU_LIMIT)):
                emit("scale_resumed", verified_instances=stable * 2, previous_reason=ramp.last_limit, **load)

            pending_limit = 1 if ramp.cautious else pair_limit if start_all else args.ramp_pending
            launch_interval = POLL_INTERVAL_SECONDS if args.backend == "NULL" else RAMP_INTERVAL_SECONDS
            if ramp.cautious:
                launch_interval = CAUTIOUS_RAMP_INTERVAL_SECONDS
            launch_block = overloaded or ramp.reason
            if launch_block is None:
                if at_cap:
                    launch_block = cap_reason
                elif not enough_ram:
                    launch_block = "waiting for startup memory"
                elif limit_cpu and load["cpu"] >= START_CPU_LIMIT:
                    launch_block = "waiting for CPU startup headroom"
                elif startup_failures >= STARTUP_FAILURE_LIMIT or len(pending) >= pending_limit:
                    launch_block = "waiting for running pairs to verify"
                elif now - last_launch < launch_interval:
                    launch_block = "spacing out pair launches"
            if launch_block is None:
                launch_count = pair_limit - len(lanes) if start_all and not ramp.cautious else 1
                missing_exploration = max(0, min(exploration_pairs, pair_limit - 1)
                                          - sum(lane.exploration for lane in lanes))
                for _ in range(launch_count):
                    count += 1
                    backend = choose_backend(args.backend, load, lanes, baseline_vram)
                    if missing_exploration:
                        lanes.append(launch(args, model, queue, count, backend, exploration=True))
                        missing_exploration -= 1
                    else:
                        lanes.append(launch(args, model, queue, count, backend))
                last_launch = now
            if (
                not arena and args.benchmark_roster is not None and not overloaded
                and policy.generation >= last_benchmark + args.benchmark_every
                and (benchmark is None or benchmark.poll() is not None)
            ):
                last_benchmark = policy.generation
                benchmark = launch_benchmark(args, model, last_benchmark)
            while recent_results and recent_results[0][0] < now - THROUGHPUT_WINDOW_SECONDS:
                recent_results.popleft()
            elapsed = min(THROUGHPUT_WINDOW_SECONDS, now - started)
            recent_verified = sum(samples > 0 for _, samples, _ in recent_results)
            recent_samples = sum(samples for _, samples, exploration in recent_results if not exploration)
            recent_exploration = sum(samples > 0 and exploration for _, samples, exploration in recent_results)
            rate = 60 / max(1, elapsed)
            atomic_json(args.directory / "status.json", {
                "generation": policy.generation, "verified_instances": stable * 2,
                "live_instances": sum(lane.booted for lane in lanes),
                "scale_limit": ramp.reason or (cap_reason if at_cap else None), "load": load,
                "last_scale_limit": ramp.last_limit, "launch_block": launch_block,
                "capacity_control": capacity.status(pair_limit) if capacity is not None else None,
                "cautious_ramp": ramp.cautious, "cooldown_remaining_seconds": round(max(0, ramp.resume_at - now), 1),
                "recovery_headroom_checks": ramp.quiet_checks, "recovery_headroom_checks_required": RECOVERY_CHECKS,
                "consecutive_startup_failures": startup_failures,
                "pending_instances": sum(lane.verified < args.proven_matches for lane in lanes) * 2,
                "throughput": {"window_seconds": round(elapsed, 1), "attempted_matches": len(recent_results),
                               "verified_matches": recent_verified, "samples": recent_samples,
                               "verified_per_min": round(recent_verified * rate, 2),
                               "samples_per_min": round(recent_samples * rate)},
                "learner_waiting": learner_waiting,
                "ppo_kl_limit": kl_limit,
                "backend": args.backend, "render_skip": args.render_skip,
                "guest_combat_clock": args.guest_combat_clock,
                "benchmark_inference": args.benchmark_inference,
                "opponent_history_percent": args.opponent_history_percent,
                **({"exploration": {
                    "configured_pairs": args.max_pairs if league else exploration_pairs,
                    "live_instances": sum(lane.booted for lane in lanes if lane.exploration or lane.league),
                    "verified_instances": 2 * sum((lane.exploration or lane.league) and lane.verified >= args.proven_matches
                                                  for lane in lanes),
                    "verified_recent": recent_verified if league else recent_exploration,
                    "league": league,
                }} if exploration_pairs or league else {}),
                **({"policy_kind": "arena", "base_generation": policy.base_generation,
                    "low_health_percent": args.low_health_percent} if arena else {}),
                **({"opponent_history_pinned": [str(checkpoint) for checkpoint in pinned_paths],
                    "opponent_history_pinned_percent": pinned_share} if pinned_paths and pinned_share else {}),
                "benchmark_active": benchmark is not None and benchmark.poll() is None,
                "lanes": [{"path": str(lane.path), "pid": lane.process.pid, "verified_matches": lane.verified,
                           "matches": lane.attempted, "booted": lane.booted, "backend": lane.backend,
                           "exploration": lane.exploration or lane.league, "league": lane.league} for lane in lanes],
            })
            time.sleep(max(0, POLL_INTERVAL_SECONDS - (time.monotonic() - now)))
    finally:
        for lane in reversed(lanes):
            lane.stop()
        if benchmark is not None and benchmark.poll() is None:
            os.killpg(benchmark.pid, signal.SIGTERM)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--iso", required=True, type=Path)
    parser.add_argument("--save-template", required=True, type=Path)
    parser.add_argument("--backend", choices=(*BACKENDS, "AUTO"), default="VULKAN")
    parser.add_argument("--render-skip", type=int, choices=range(9), default=0)
    parser.add_argument("--learner-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ppo-kl-limit", type=float,
                        help="Optional maximum anchor-to-updated policy KL per PPO batch")
    parser.add_argument("--min-update-interval", type=float, default=0.0,
                        help="Minimum wall seconds between successful policy publications")
    parser.add_argument("--second-slot", type=int, choices=(0, 1), default=0)
    parser.add_argument("--arena", action="store_true",
                        help="Train an independent candidate from structured arena trajectories")
    parser.add_argument("--linear-fast-win-reward", action="store_true",
                        help="Use a decisive-win bonus that decreases linearly to zero in 70 guest seconds (Arena V2)")
    parser.add_argument("--fast-win-max-bonus", type=float,
                        help="Set the Arena V2 decisive-win maximum speed bonus from 0 to 1 (default: 0.5)")
    parser.add_argument("--arena-gae-lambda", type=float,
                        help="Set Arena V2 GAE lambda from 0 to 1 (default: 0.96)")
    parser.add_argument("--priority-opponent", type=int, choices=range(1, 15), metavar="1..14",
                        help="Prioritize PPO actor gradients for seats facing this main fighter (Arena V2)")
    parser.add_argument("--priority-opponent-weight", type=float,
                        help="Weight for those actor samples, between 1 and 2")
    parser.add_argument("--no-cpu-limit", action="store_true", help="Allow starting pairs under high CPU load")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--initial-checkpoint", type=Path,
                       help="Generation-zero seed, or an existing legacy policy when starting with --arena")
    start.add_argument("--round-memory-parent", type=Path,
                       help="Start outcome-only Arena training with 90-second round memory from V2 weights")
    start.add_argument("--opponent-style-parent", type=Path,
                       help="Start opponent style retrieval training from an Arena round memory checkpoint")
    start.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark-exe", type=Path)
    parser.add_argument("--benchmark-roster", type=Path)
    parser.add_argument("--benchmark-every", type=int, default=10)
    parser.add_argument("--benchmark-inference", choices=("legacy-greedy", "pulse-greedy"), default="legacy-greedy")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--opponent-history-percent", type=int, choices=range(0, 101), default=0,
                        metavar="0..100", help="Share of local sets using one earlier learner as opponent")
    parser.add_argument("--low-health-percent", type=int, choices=range(0, 101), default=0,
                        metavar="0..100", help="Share of private Arena V2 rounds with one reduced opening HP")
    parser.add_argument("--opponent-style-archive", type=Path,
                        help="Save compact verified private decisions for the opponent style index")
    add_pinned_history_arguments(parser)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--exploration-pairs", type=int, default=0,
                        help="Allocate this many existing private pairs to independent exploration")
    parser.add_argument("--exploration-directory", type=Path,
                        help="Store verified exploratory evidence outside the learner queue")
    parser.add_argument("--exploration-temperature", type=float, default=1.5,
                        help="Sampling temperature used by the assigned exploratory seat")
    parser.add_argument("--approved-opponents", type=Path,
                        help="Retested exploratory snapshots eligible as historical opponents")
    parser.add_argument("--approved-opponent-percent", type=int, choices=range(101), default=10,
                        metavar="0..100", help="Share of normal sets drawing from the approved opponent pool")
    parser.add_argument("--league-champion", type=Path,
                        help="Enable all Arena pairs as a heated learner against a frozen defender")
    parser.add_argument("--league-history", type=Path,
                        help="Directory of frozen league defender checkpoints")
    parser.add_argument("--start-all", action="store_true",
                        help="Launch all requested null-backend pairs in one batch")
    parser.add_argument("--capacity-control", type=Path,
                        help="Optional atomic JSON file containing a positive max_pairs runtime cap")
    parser.add_argument("--guest-combat-clock", action="store_true",
                        help="Use the guest clock for worker combat decisions and pulses")
    parser.add_argument("--ramp-pending", type=int, choices=range(1, 7), default=1,
                        help="Maximum number of new pairs proving stability at once")
    parser.add_argument("--proven-matches", type=int, default=1)
    parser.add_argument("--stall-seconds", type=float, default=420)
    args = parser.parse_args()
    if args.proven_matches < 1 or args.max_pairs < 0 or args.stall_seconds <= 0:
        parser.error("Expected positive proof and stall windows and a nonnegative pair cap")
    if args.exploration_pairs < 0 or (args.exploration_pairs and (
        not args.arena or args.backend != "NULL" or args.exploration_pairs >= args.max_pairs
        or args.exploration_directory is None
        or not isfinite(args.exploration_temperature) or args.exploration_temperature <= 1
    )):
        parser.error("Exploration requires private Arena NULL pairs, a separate directory, and temperature above one")
    if (args.league_champion is None) != (args.league_history is None) or (
        args.league_champion is not None and (
            not args.arena or args.backend != "NULL" or args.exploration_pairs
            or args.exploration_directory is None or not args.league_champion.is_file()
            or not args.league_history.is_dir() or not isfinite(args.exploration_temperature)
            or args.exploration_temperature <= 1
        )
    ):
        parser.error("A league requires an Arena NULL run, frozen defender sources and an exploration directory")
    if args.start_all and (args.backend != "NULL" or not args.max_pairs):
        parser.error("--start-all requires --backend NULL and a positive --max-pairs")
    if args.ppo_kl_limit is not None and (not isfinite(args.ppo_kl_limit) or args.ppo_kl_limit <= 0):
        parser.error("PPO KL limit must be finite and positive")
    if (not isfinite(args.min_update_interval) or args.min_update_interval < 0
            or (args.min_update_interval and not args.arena)):
        parser.error("A positive minimum update interval requires Arena training")
    if bool(args.benchmark_exe) != bool(args.benchmark_roster) or args.benchmark_every < 1:
        parser.error("Expected both benchmark paths and a positive interval")
    if args.linear_fast_win_reward and not args.arena:
        parser.error("--linear-fast-win-reward requires Arena V2 training")
    if args.fast_win_max_bonus is not None:
        from fedora_arena_training import FAST_WIN_BONUS_LIMIT

        if not args.arena or not 0 <= args.fast_win_max_bonus <= FAST_WIN_BONUS_LIMIT:
            parser.error("--fast-win-max-bonus requires Arena V2 training and a value from 0 to 1")
    if args.arena_gae_lambda is not None and (not args.arena or not 0 <= args.arena_gae_lambda <= 1):
        parser.error("--arena-gae-lambda requires Arena V2 training and a value from 0 to 1")
    if args.priority_opponent is not None or args.priority_opponent_weight is not None:
        from fedora_arena_training import MAX_PRIORITY_OPPONENT_WEIGHT

        if (not args.arena or args.priority_opponent is None or args.priority_opponent_weight is None
                or not 1 <= args.priority_opponent_weight <= MAX_PRIORITY_OPPONENT_WEIGHT):
            parser.error("Arena V2 priority requires both --priority-opponent and --priority-opponent-weight (1..2)")
    if args.low_health_percent and (not args.arena or args.backend != "NULL"):
        parser.error("--low-health-percent requires Arena V2 training with --backend NULL")
    if (args.round_memory_parent is not None or args.opponent_style_parent is not None) and (
        not args.arena or args.linear_fast_win_reward or args.fast_win_max_bonus is not None
        or args.priority_opponent is not None or args.arena_gae_lambda is not None
    ):
        parser.error("Round memory and opponent style migration require --arena and only native outcome rewards")
    if args.opponent_style_archive is not None and not args.arena:
        parser.error("--opponent-style-archive requires --arena")
    if args.approved_opponents is not None and not args.arena:
        parser.error("--approved-opponents requires --arena")
    if args.arena:
        if not args.resume and all(parent is None for parent in
                                   (args.initial_checkpoint, args.round_memory_parent, args.opponent_style_parent)):
            parser.error("Provide one parent for the new Arena checkpoint, or use --resume")
        if args.benchmark_exe is not None:
            parser.error("The built-in benchmark accepts legacy checkpoints. Use a structured evaluator for --arena")
        if args.opponent_history_pinned:
            parser.error("Arena V2 historical opponents are drawn only from the training checkpoint directory")
        if args.opponent_history_percent and args.backend != "NULL":
            parser.error("Arena V2 historical opponents require --backend NULL")
        if args.guest_combat_clock:
            parser.error("Guest combat clock is not available with --arena")
    resolve_pinned_history_arguments(parser, args)
    if args.backend in ("AUTO", "VULKAN_CPU") and not MESA_VULKAN_DRIVER.is_file():
        parser.error(f"Mesa's CPU Vulkan driver is missing at {MESA_VULKAN_DRIVER}")
    for name in ("directory", "exe", "iso", "save_template"):
        setattr(args, name, getattr(args, name).resolve())
    if args.capacity_control is not None:
        args.capacity_control = args.capacity_control.resolve()
    if args.opponent_style_archive is not None:
        args.opponent_style_archive = args.opponent_style_archive.resolve()
        if args.opponent_style_archive.is_relative_to(args.directory / "queue"):
            parser.error("The opponent style archive must be separate from the learner queue")
    if args.exploration_directory is not None:
        args.exploration_directory = args.exploration_directory.resolve()
        if args.exploration_directory.is_relative_to(args.directory / "queue"):
            parser.error("The exploration directory must be separate from the learner queue")
    if args.approved_opponents is not None:
        args.approved_opponents = args.approved_opponents.resolve()
    if args.league_champion is not None:
        args.league_champion = args.league_champion.resolve()
        args.league_history = args.league_history.resolve()
    if args.resume:
        if not (args.directory / "policy.pt").is_file():
            parser.error("Cannot resume without the existing policy.pt")
    else:
        args.directory.mkdir(parents=True)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    with (args.directory / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args)


if __name__ == "__main__":
    main()
