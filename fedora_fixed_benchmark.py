"""Measure a frozen policy on a pinned sequence of native Challenge fights."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import file_digest, sha256
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time

from encounter_bank import TEAM, inspect_saved_opening
from fedora_render_capture import RenderedArenaFrame
from game_state import DISC_ID
from policy import InputAction
from ppsspp import PPSSPPClient, PPSSPPError, PPSSPPReadManyTimeout
from survival_bench import BoutOptions, run_bout

_STAGES = tuple(range(1, 31))
_SCHEMA = "native-challenge-opener-suite-v1"
_ROUTE_SCHEMA = "native-challenge-fixed-route-v1"
_PULSE_SCHEMA = "native-challenge-fixed-route-pulse-v1"
_ARENA_PULSE_SCHEMA = "native-challenge-fixed-route-arena-pulse-v6"
_RENDERED_ARENA_SCHEMA = "native-challenge-fixed-route-rendered-arena-pulse-v1"
ARENA_REPORT_FIELDS = {
    "policy_kind": "indexai-arena-ppo",
    "observation_scope": "fighters_hud_moves_controls_and_contacts_with_rendered_itsuwa_elements",
}
RENDERED_ARENA_REPORT_FIELDS = {
    **ARENA_REPORT_FIELDS,
    "observation_scope": "fighters_hud_moves_controls_contacts_and_renderer_certified_ordinary_assists",
    "renderer": "vulkan",
    "audio_observation": False,
    "stage_retries": 0,
}
NATIVE_ARENA_REPORT_FIELDS = {
    "policy_kind": "indexai-arena-ppo",
    "observation_scope": "fighters_native_hud_controls_contacts_actors_and_attachments",
}
BENCHMARK_SEED = 17
LEGACY_TICK_MS = 40
PULSE_TICK_MS = 25
PULSE_DECISION_MS = 100
PULSE_BUTTON_MS = 75
CONTINUOUS_OPENER_WALL_LIMIT = 180.0
CLEAR_GOAL_GUEST_SECONDS = 20 * 60
NATIVE_TRANSITION_START_SKIP = "psp-start-phase-26-v1"
NATIVE_OPENER_START_SKIP = "psp-start-phase-3-v1"
# The native stage constructor consumes the first nonempty ID in each pool.
# Its support lookup also excludes the chosen opposing main character.
_OPPONENT_POOL = 0x08A44766
_SUPPORT_POOL = 0x08A44788
_POOL_FORMAT = "<17H"


def continuous_benchmark_protocol(inference: str, *, arena: bool = False, rendered_arena: bool = False,
                                  native_arena_version: int | None = None,
                                  native_transition_start_skip: bool = False,
                                  native_opener_start_skip: bool = False) -> dict:
    """Metadata required for comparing complete fixed native routes."""
    if rendered_arena and not arena:
        raise ValueError("Rendered arena evaluation requires a structured checkpoint")
    if native_arena_version is not None and (
        not arena or rendered_arena or type(native_arena_version) is not int or native_arena_version not in (1, 2)
    ):
        raise ValueError("Native Arena control protocol requires a supported version and the direct observer")
    transition_protocol = {
        **({"native_transition_skip": NATIVE_TRANSITION_START_SKIP} if native_transition_start_skip else {}),
        **({"native_opener_skip": NATIVE_OPENER_START_SKIP} if native_opener_start_skip else {}),
    }
    if inference == "legacy-greedy":
        if arena:
            raise ValueError("Arena evaluation requires --continuous with pulse-greedy or pulse-sampled inference")
        return {"schema": _ROUTE_SCHEMA, "tick_ms": LEGACY_TICK_MS, "seed": BENCHMARK_SEED, **transition_protocol}
    if inference not in ("pulse-greedy", "pulse-sampled"):
        raise ValueError(f"Unknown benchmark inference protocol {inference!r}")
    schema = _ARENA_PULSE_SCHEMA if arena else _PULSE_SCHEMA
    if native_arena_version is not None:
        schema = f"native-challenge-fixed-route-arena-native-v{native_arena_version}"
    if rendered_arena:
        schema = _RENDERED_ARENA_SCHEMA
    return {
        "schema": schema,
        "tick_ms": PULSE_TICK_MS, "seed": BENCHMARK_SEED,
        "inference": inference, "policy_decision_ms": PULSE_DECISION_MS, "button_pulse_ms": PULSE_BUTTON_MS,
        **({"action_version": native_arena_version} if native_arena_version is not None else {}),
        **transition_protocol,
    }


def arena_checkpoint_action_version(weights: bytes) -> int:
    from fedora_arena_training import ArenaLearner

    return ArenaLearner._read_checkpoint(BytesIO(weights))["version"]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_report(path: Path, report: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            scratch.unlink(missing_ok=True)
            raise
    try:
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def prepare_roster(destination: Path, sources: list[Path]) -> Path:
    """Pin one verified opener per stage without editing the source snapshots."""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    matches = defaultdict(list)
    paths = set()
    for source in sources:
        source = source.resolve(strict=True)
        paths.update(source.glob("*.ppst") if source.is_dir() else [source])
    for path in sorted(paths, key=lambda entry: (entry.name.casefold(), str(entry))):
        state = inspect_saved_opening(path)
        if state is not None:
            stage, enemy, support, phase = state
            matches[stage].append((enemy, support, phase, path))
    missing = [stage for stage in _STAGES if not matches[stage]]
    if missing:
        raise ValueError(f"Missing verified native openers for stages {missing}")

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".pin-roster-") as temporary:
        root = Path(temporary) / "roster"
        root.mkdir()
        entries = []
        opponents = set()
        for stage in _STAGES:
            enemy, support, phase, source = min(matches[stage], key=lambda record: record[0] in opponents)
            opponents.add(enemy)
            file = f"stage{stage:02}-enemy{enemy:02}-assist{support:02}.ppst"
            copy = root / file
            shutil.copyfile(source, copy)
            if inspect_saved_opening(copy) != (stage, enemy, support, phase):
                raise ValueError(f"Source opener changed while copying {source}")
            entries.append({"stage": stage, "opponent": enemy, "support": support, "phase": phase,
                            "snapshot": file, "sha256": _digest(copy)})
        _write_report(root / "roster.json", {
            "schema": _SCHEMA, "disc_id": DISC_ID, "player_main": TEAM[0], "player_support": TEAM[1],
            "health_carry": False, "stages": entries,
        })
        root.rename(destination)
    return destination / "roster.json"


def _verified_roster(path: Path) -> tuple[str, list[tuple[dict, Path]]]:
    raw = path.read_bytes()
    roster = json.loads(raw)
    if (
        roster.get("schema") != _SCHEMA or roster.get("disc_id") != DISC_ID
        or (roster.get("player_main"), roster.get("player_support")) != TEAM
        or roster.get("health_carry") is not False
        or tuple(record.get("stage") for record in roster.get("stages", [])) != _STAGES
    ):
        raise ValueError("Expected all 30 native Challenge opener stages in their pinned order")
    verified = []
    for record in roster["stages"]:
        stage, enemy, support, phase = (record[key] for key in ("stage", "opponent", "support", "phase"))
        filename = f"stage{stage:02}-enemy{enemy:02}-assist{support:02}.ppst"
        if record.get("snapshot") != filename:
            raise ValueError(f"Unexpected snapshot filename at stage {stage}")
        snapshot = path.parent / filename
        if _digest(snapshot) != record.get("sha256") or inspect_saved_opening(snapshot) != (stage, enemy, support, phase):
            raise ValueError(f"Pinned opener does not match its manifest at stage {stage}")
        verified.append((record, snapshot))
    return sha256(raw).hexdigest(), verified


def _connect(process: subprocess.Popen, port: int) -> PPSSPPClient:
    deadline = time.monotonic() + 30
    last_error = None
    while process.poll() is None and time.monotonic() < deadline:
        client = None
        try:
            client = PPSSPPClient(port, timeout=1)
            if client.version().get("pid") != process.pid:
                raise RuntimeError("Benchmark debugger port is owned by a different process")
            game = client.status().get("game")
            if game and game.get("id") != DISC_ID:
                raise RuntimeError("Benchmark emulator booted an unexpected game")
            if game:
                return client
        except PPSSPPError as error:
            last_error = error
        except BaseException:
            if client:
                client.close()
            raise
        if client:
            client.close()
        time.sleep(0.1)
    raise PPSSPPError(f"Benchmark debugger did not boot (emulator exit {process.poll()})") from last_error


@contextmanager
def _offline_emulator(exe: Path, iso: Path, root: Path, port: int, wall_budget: float, log: Path):
    with socket.socket() as probe:
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    if os.name == "nt":
        os.link(iso, root / "game.iso")
    else:
        (root / "game.iso").symlink_to(iso)
    (root / "memstick" / "PSP" / "SAVEDATA").mkdir(parents=True)
    (root / "offline.ini").write_text(
        "[Network]\nEnableWlan = False\nEnableAdhocServer = False\n", encoding="ascii",
    )
    with log.open("xb") as stdout:
        process = subprocess.Popen(
            [str(exe), "game.iso", "--graphics=null", f"--debugger={port}",
             "--memstick=memstick", "--appendconfig=offline.ini", f"--timeout-wall={wall_budget:g}"],
            cwd=root, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
        )
        try:
            with _connect(process, port) as client:
                yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)


@contextmanager
def _rendered_offline_emulator(exe: Path, iso: Path, root: Path, port: int, _wall_budget: float, log: Path,
                               *, display_ready=None):
    """Run the patched Vulkan SDL executable with a private native-size display."""
    from fedora_selfplay import close_process, start_display

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    memstick = root / "memstick"
    (memstick / "PSP" / "SAVEDATA").mkdir(parents=True)
    config = root / "offline.ini"
    config.write_text(
        "[General]\nPauseOnLostFocus = False\nRemoteShareOnStartup = False\n"
        "[Graphics]\nGraphicsBackend = VULKAN\nVerticalSync = False\n"
        "InternalResolution = 1\nFrameSkip = 0\nAutoFrameSkip = False\nShowTouchControls = False\n"
        "[Network]\nEnableWlan = False\nEnableAdhocServer = False\n[Sound]\nEnable = False\n",
        encoding="ascii",
    )
    with ExitStack() as stack:
        display = start_display(stack, root)
        if display_ready is not None:
            display_ready(display)
        env = {**os.environ, "DISPLAY": display, "SDL_VIDEODRIVER": "x11", "SDL_AUDIODRIVER": "dummy",
               "LP_NUM_THREADS": "1"}
        stdout = stack.enter_context(log.open("xb"))
        process = subprocess.Popen(
            [str(exe), str(iso), "--fullscreen", "--graphics=vulkan", f"--debugger={port}",
             f"--memstick={memstick}", f"--config={config}"],
            cwd=exe.parent, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
        )
        stack.callback(close_process, process)
        yield stack.enter_context(_connect(process, port))


class _FrozenController:
    neural = None  # run_bout must never find a trainer on the benchmark controller.
    teacher_style = None

    def __init__(self, client: PPSSPPClient, bout, supports: tuple[int, int]):
        self.client = client
        self.bout = bout
        self.supports = supports
        self.action = None
        self.buttons = frozenset()

    def step(self, battle, now: float) -> InputAction:
        return self.apply(self.choose(battle, now), now)

    def choose(self, battle, _now: float):
        return self.bout.act(battle, 0, supports=self.supports)

    def apply(self, buttons, _now: float) -> InputAction:
        desired = frozenset(buttons)
        if desired != self.buttons:
            self.client.set_buttons({button: button in desired for button in desired ^ self.buttons})
            self.buttons = desired
        self.action = InputAction("benchmark_policy", buttons)
        return self.action

    def clear(self) -> None:
        self.client.neutral()
        self.action = None
        self.buttons = frozenset()


class _PulseController(_FrozenController):
    def __init__(self, client, bout, supports, decision_us, pulse_us):
        super().__init__(client, bout, supports)
        self.decision_us = decision_us
        self.pulse_us = pulse_us
        self.last_decision = -1
        self.policy_decisions = 0

    def step(self, battle, now: float) -> InputAction:
        decision, elapsed = divmod(round(now * 1_000_000), self.decision_us)
        if decision != self.last_decision or self.action is None:
            self.last_decision = decision
            self.policy_decisions += 1
            return super().step(battle, now)
        if self.pulse_active and elapsed >= self.pulse_us:
            return self.release_pulse(now)
        return self.action

    @property
    def pulse_active(self):
        return bool(self.buttons)

    def release_pulse(self, now):
        return self.apply((), now)


def _signature_batch_plan(requests):
    ranges = []
    slices = [None] * len(requests)
    # Merge only nearby bytes so one debugger call can stay within its
    # 32-range limit. Pass just the original signature slices to the matcher.
    for index, (address, size) in sorted(enumerate(requests), key=lambda entry: entry[1]):
        if ranges and address <= ranges[-1][1] + 32:
            start, end = ranges[-1]
            ranges[-1] = (start, max(end, address + size))
        else:
            start = address
            ranges.append((address, address + size))
        slices[index] = (len(ranges) - 1, address - start, size)
    paths = tuple((start, (), end - start) for start, end in ranges)
    if len(paths) > 32 or sum(size for _, _, size in paths) > 65_536:
        raise PPSSPPError("Native signature reads exceed the debugger's single-dispatch limits")
    return paths, slices


class _ArenaPulseController(_PulseController):
    """Feed the frozen arena actor the same structured observation used in self-play."""

    def __init__(self, client, bout, supports, *, world_observer=None):
        from fedora_arena_entities import RegisteredAttachmentReader
        from fedora_arena_observation import ArenaInputHistory, ControlHistory
        from fedora_combat_input import CombatButtons

        super().__init__(client, bout, supports, PULSE_DECISION_MS * 1000, PULSE_BUTTON_MS * 1000)
        self.history = ArenaInputHistory(0)
        self.controls = ControlHistory()
        self.round_memory = None
        if getattr(bout._model, "uses_round_memory", False):
            from fedora_arena_round_memory import ArenaRoundMemory

            self.round_memory = ArenaRoundMemory()
        self._combat_buttons = CombatButtons()
        self.hud_samples = 0
        self.sister_hud_samples = 0
        self.timer_hud_samples = 0
        self.gauge_hud_samples = 0
        self.itsuwa_hud_samples = 0
        self.itsuwa_element_samples = 0
        self.origami_hud_samples = 0
        self.visible_clone_samples = 0
        self.visible_assist_samples = 0
        self.visible_attachment_samples = 0
        self.rendered_world_samples = 0
        self.native_clone_samples = 0
        self.native_assist_samples = 0
        self.native_attachment_samples = 0
        self.world_observer = world_observer
        self._registered = RegisteredAttachmentReader(client) if world_observer is None else None
        self._public_layout = None
        self.public_signature_read_retries = 0
        self.public_signature_batch_reads = 0
        self._public_stamp = None
        self._guest_us = None

    def sample_guest_clock(self, now, _active_from, _battle, _controller):
        self._guest_us = now

    def choose(self, battle, now: float):
        from fedora_arena_entities import decode_native_world_objects
        from fedora_arena_observation import hud_entities
        from fedora_arena_training import fixed_arena_history

        runes, network, round_seconds, gauges, marks, origami, elements, secondary_actors = self._public_values(battle)
        attachments = ()
        world_objects = ()
        if self.world_observer is not None:
            if self._public_stamp is None:
                raise PPSSPPError("Rendered arena evaluation requires exact batched public state")
            self.rendered_world_samples += 1
            frame = self.world_observer.observe(battle, self.supports, *self._public_stamp)
            if isinstance(frame, RenderedArenaFrame):
                secondary_actors, attachments = frame.certified_inputs(
                    self.client, battle, self.supports, self._public_stamp,
                )
            self.visible_clone_samples += any(actor.role == 2 for actor in secondary_actors)
            self.visible_assist_samples += any(actor.role == 1 for actor in secondary_actors)
            self.visible_attachment_samples += bool(attachments)
        else:
            if self._public_stamp is not None:
                guest_us, vblank = self._public_stamp
                registered = self._registered.sample(battle, expected_vblank=vblank, native_only=True)
                if registered is not None and registered.guest_us == guest_us:
                    world_objects = decode_native_world_objects(battle, registered)
            self.native_clone_samples += any(actor.role == 2 for actor in secondary_actors)
            self.native_assist_samples += any(actor.role == 1 for actor in secondary_actors)
            self.native_attachment_samples += bool(world_objects)
        self.hud_samples += any(value is not None for value in runes)
        self.sister_hud_samples += any(value is not None for value in network)
        self.timer_hud_samples += round_seconds is not None
        self.gauge_hud_samples += any(gauge is not None for gauge in gauges)
        self.itsuwa_hud_samples += any(mark is not None for mark in marks)
        self.itsuwa_element_samples += any(element not in (0, None) for element in elements)
        self.origami_hud_samples += any(mask is not None for mask in origami)
        guest_us = self._observation_clock(now)
        entities = hud_entities(battle, 0, runes, network, round_seconds=round_seconds, gauges=gauges,
                                itsuwa_marks=marks, origami_masks=origami, itsuwa_elements=elements)
        entities += (*attachments, *self.controls.entities(guest_us))
        self.history.observe(battle, guest_us, entities, secondary_actors=secondary_actors,
                             world_objects=world_objects, native_objects=self._registered is not None)
        arena = fixed_arena_history(self.history.tensors())
        options = {}
        if self.round_memory is not None:
            options["round_memory"] = self.round_memory.observe(battle, 0, guest_us)
        return self.bout.act(battle, 0, supports=self.supports, arena=arena, **options)

    def apply(self, buttons, now: float) -> InputAction:
        held = self._combat_buttons.issue(buttons, self.client.set_buttons)
        return self._record_buttons(held, now, buttons if isinstance(buttons, tuple) else tuple(sorted(held)))

    @property
    def pulse_active(self):
        return self._combat_buttons.pulse_active

    def release_pulse(self, now):
        held = self._combat_buttons.release_pulse(self.client.set_buttons)
        return self._record_buttons(held, now, tuple(sorted(held)))

    def _observation_clock(self, now):
        return self._guest_us if self._guest_us is not None else round(now * 1_000_000)

    def _record_buttons(self, held, now, buttons):
        previous = self.buttons
        self.buttons = held
        if held != previous:
            self.controls.record(held, self._observation_clock(now))
        self.action = InputAction("benchmark_policy", buttons)
        return self.action

    def clear(self):
        self._combat_buttons.clear(self.client.set_buttons)
        self._record_buttons(frozenset(), 0, ())
        self.action = None

    def _read_public_signatures(self, requests, *, native=False):
        if native and self._guest_us is not None:
            paths, slices = _signature_batch_plan(requests)
            batch = self.client.read_batch(paths)
            if batch is not None:
                guest_us, _, values = batch
                if guest_us != self._guest_us:
                    raise PPSSPPError("Signature memory.readBatch did not use the expected guest timestamp")
                if len(values) != len(paths) or any(
                    type(value) is not bytes or len(value) != size
                    for value, (_, _, size) in zip(values, paths, strict=True)
                ):
                    raise PPSSPPError("Signature memory.readBatch omitted a complete direct read")
                self.public_signature_batch_reads += 1
                return tuple(values[range_index][offset:offset + size] for range_index, offset, size in slices)
        # read_batch returns None only for an older, unsupported debugger.
        # Historical rendered observations retain the existing reader.
        try:
            return self.client.read_many(requests)
        except PPSSPPReadManyTimeout:
            guest_us = self._guest_us
            if guest_us is None:
                raise
            # A fresh status ticket drains stale replies and confirms the
            # exact stepping boundary before any second signature read.
            before = self.client.request("cpu.status")
            if before.get("stepping") is not True or before.get("us") != guest_us:
                raise PPSSPPError("Guest was not stopped at the signature-read timestamp")
            values = self.client.read_many(requests)
            after = self.client.request("cpu.status")
            if after.get("stepping") is not True or after.get("us") != guest_us:
                raise PPSSPPError("Guest advanced during the signature read retry")
            self.public_signature_read_retries += 1
            return values

    def _public_values(self, battle):
        from fedora_arena_entities import SECONDARY_ACTOR_SIGNATURES
        from fedora_arena_hud_extra import (
            GAUGE_PATHS, GAUGE_SIGNATURES, ITSUWA_SIGNATURES, TIMER_PATHS, TIMER_SIGNATURES, TSUCHIMIKADO_SIGNATURES,
            decode_gauge_hud, decode_timer_hud,
        )
        from fedora_arena_reader import (
            _HUD_PATHS, _HUD_ROOT_SIGNATURE, _RUNE_HUD_WRITE_SIGNATURE,
            _SISTER_HUD_SIGNATURES, _hud_actor_matches, NATIVE_SECONDARY_PATHS, decode_matched_move_hud,
            decode_native_gauges, decode_native_origami, decode_native_secondary_actors, decode_native_timer,
            decode_sister_hud, decode_stiyl_hud,
        )
        from fedora_itsuwa_native import ITSUWA_NATIVE_PATHS, ITSUWA_NATIVE_SIGNATURES, decode_itsuwa_native_elements
        from game_state import _BATTLE_TABLE, _MAIN_OBJECT_FIELDS

        native = self._registered is not None
        if not native:
            from fedora_itsuwa_render import ITSUWA_RENDER_PATHS, ITSUWA_RENDER_SIGNATURES, decode_itsuwa_render_elements

        self._public_stamp = None
        characters = {fighter.character for fighter in battle.fighters}
        if self._public_layout is None:
            element_signatures = ITSUWA_NATIVE_SIGNATURES if native else ITSUWA_RENDER_SIGNATURES
            signature_groups = (
                (_HUD_ROOT_SIGNATURE,), (_RUNE_HUD_WRITE_SIGNATURE,), _SISTER_HUD_SIGNATURES,
                TIMER_SIGNATURES, GAUGE_SIGNATURES, ITSUWA_SIGNATURES, TSUCHIMIKADO_SIGNATURES,
                element_signatures if 11 in characters else (),
                SECONDARY_ACTOR_SIGNATURES if native else (),
            )
            requests = tuple((address, len(signature)) for group in signature_groups for address, signature in group)
            received = iter(self._read_public_signatures(requests, native=native))
            same_root, stiyl, sister, timer, gauge, itsuwa, origami, element, secondary = (
                tuple(next(received) for _ in group) == tuple(signature for _, signature in group)
                for group in signature_groups
            )
            self._public_layout = (
                same_root and stiyl, same_root and sister, timer and (native or same_root), same_root and gauge,
                same_root and itsuwa, same_root and origami, element and (native or same_root), native and secondary,
            )
        stiyl_ok, sister_ok, timer_ok, gauge_ok, itsuwa_ok, origami_ok, element_ok, secondary_ok = self._public_layout
        stiyl_ok = stiyl_ok and 3 in characters
        sister_ok = sister_ok and 6 in characters
        unknown = (None, None)
        unavailable = (unknown, unknown, None, unknown, unknown, unknown, unknown, ())
        if not any(self._public_layout):
            return unavailable

        actor_paths = tuple((_BATTLE_TABLE, (offset,), 4) for offset in _MAIN_OBJECT_FIELDS)
        hud_paths = _HUD_PATHS + actor_paths
        timer_paths = (TIMER_PATHS[:1] if native else TIMER_PATHS) if timer_ok else ()
        gauge_paths = (GAUGE_PATHS[-1:] if native else GAUGE_PATHS) if gauge_ok else ()
        secondary_paths = NATIVE_SECONDARY_PATHS if secondary_ok else ()
        element_paths = ()
        if element_ok and 11 in characters and (native or itsuwa_ok):
            element_paths = ITSUWA_NATIVE_PATHS if native else ITSUWA_RENDER_PATHS
        paths = hud_paths + timer_paths + gauge_paths + secondary_paths + element_paths
        batch = self.client.read_batch(paths)
        if batch is None:
            # Exact stepping pauses combat. Confirm a consistent fallback on older headless builds.
            before = self.client.request("cpu.status")
            if not before["stepping"] or (self._guest_us is not None and before["us"] != self._guest_us):
                return unavailable
            fields = _read_paused_paths(self.client, paths)
            after = self.client.request("cpu.status")
            if not after["stepping"] or before["us"] != after["us"]:
                return unavailable
        else:
            guest_us, vblank, fields = batch
            if self._guest_us is not None and guest_us != self._guest_us:
                return unavailable
            self._public_stamp = (guest_us, vblank)
        hud, first, second, actor_one, actor_two = fields[:len(hud_paths)]
        roster = (actor_one, actor_two)
        hud_seats = (first, second)
        runes = decode_stiyl_hud(battle, hud, hud_seats, roster) if stiyl_ok else unknown
        network = decode_sister_hud(battle, hud, hud_seats, roster) if sister_ok else unknown
        timer_end = len(hud_paths) + len(timer_paths)
        gauge_end = timer_end + len(gauge_paths)
        secondary_end = gauge_end + len(secondary_paths)
        timer_fields = fields[len(hud_paths):timer_end]
        gauge_fields = fields[timer_end:gauge_end]
        elements = unknown
        actors = ()
        if native:
            elements = decode_itsuwa_native_elements(battle, fields[secondary_end:])
            marks = tuple(None if element is None else int(element != 0) for element in elements)
            origami = decode_native_origami(battle, hud, hud_seats, roster) if origami_ok and hud else unknown
            seconds = decode_native_timer(timer_fields[0]) if timer_fields else None
            decoded = decode_native_gauges(battle, self.supports, gauge_fields[0]) if gauge_fields else unknown
            actors = decode_native_secondary_actors(battle, self.supports, fields[gauge_end:secondary_end])
        else:
            marks, origami = decode_matched_move_hud(
                battle, hud, hud_seats, roster, itsuwa_ok=itsuwa_ok, origami_ok=origami_ok,
            )
            seconds = decode_timer_hud(hud, timer_fields) if timer_fields else None
            decoded = decode_gauge_hud(hud, gauge_fields) if gauge_fields else unknown
            if element_paths:
                verified = tuple(raw if mark == 1 else None for raw, mark in zip(hud_seats, marks, strict=True))
                elements = decode_itsuwa_render_elements(hud, verified, fields[secondary_end:])
        gauges = tuple(gauge if hud and gauge is not None and _hud_actor_matches(hud, slot, roster[slot]) else None
                       for slot, gauge in enumerate(decoded))
        return runes, network, seconds, gauges, marks, origami, elements, actors


def _read_paused_paths(client: PPSSPPClient, paths) -> tuple[bytes | None, ...]:
    """Resolve all same-depth fields together while the guest clock is paused."""
    from game_state import _valid_pointer

    remaining = list(enumerate(paths))
    fields = [None] * len(paths)
    while remaining:
        requests = tuple(dict.fromkeys((address, 4 if offsets else size)
                                       for _, (address, offsets, size) in remaining))
        values = dict(zip(requests, client.read_many(requests), strict=True))
        following = []
        for index, (address, offsets, size) in remaining:
            if offsets:
                pointer = int.from_bytes(values[address, 4], "little")
                if _valid_pointer(pointer):
                    following.append((index, (pointer + offsets[0], offsets[1:], size)))
            else:
                fields[index] = values[address, size]
        remaining = following
    return tuple(fields)


class _SampledLogits:
    """Run the same seeded categorical draw as self-play without recording actions."""

    def __init__(self, model, seed):
        import torch

        self.model = model
        self.uses_round_memory = getattr(model, "uses_round_memory", False)
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, categories, features, *arena, **kwargs):
        import torch

        logits, value = self.model(categories, features, *arena, **kwargs)
        log_prob = torch.log_softmax(logits[0], dim=-1).cpu()
        selected = int(torch.multinomial(log_prob.exp(), 1, generator=self.generator).item())
        chosen = torch.full_like(logits, -torch.inf)
        chosen[0, selected] = 0.0
        return chosen, value


def _pin_next_opponent(client: PPSSPPClient, opponent: int, support: int) -> None:
    """Set the next draft in the paused native evaluator, leaving health and combat alone."""
    if not (1 <= opponent <= 14 and 1 <= support <= 16 and opponent != support):
        raise ValueError("Invalid fixed-route opponent pair")
    if client.request("cpu.status").get("stepping") is not True:
        raise PPSSPPError("Cannot pin a native roster while the guest is running")
    for address, limit, desired, excluded in (
        (_OPPONENT_POOL, 14, opponent, 0),
        (_SUPPORT_POOL, 16, support, opponent),
    ):
        values = struct.unpack(_POOL_FORMAT, client.read_bytes(address, struct.calcsize(_POOL_FORMAT)))
        if any(value > limit for value in values):
            raise PPSSPPError("Native roster pool contains unexpected character IDs")
        first = next((index for index, value in enumerate(values) if value not in (0, excluded)), 0)
        if values[first] == desired:
            continue
        if desired in values:
            other = values.index(desired)
            client.request("memory.write_u16", address=address + 2 * other, value=values[first])
        response = client.request("memory.write_u16", address=address + 2 * first, value=desired)
        if response.get("value") != desired:
            raise PPSSPPError("Native roster pool update was not retained")


def native_clear_timing(report: dict) -> dict | None:
    stages = report.get("stages", [])
    if (report.get("status") != "complete" or report.get("health_carry") is not True or report.get("stage_retries") != 0
            or report.get("wins") != 30 or report.get("losses") != 0 or len(stages) != 30):
        return None
    lower_start = stages[0].get("last_inactive_before_active_us")
    observed_start = stages[0].get("first_active_us")
    observed_victory = stages[-1].get("native_victory_us")
    if not all(type(stamp) is int for stamp in (lower_start, observed_start, observed_victory)):
        return None
    if not 0 <= lower_start <= observed_start <= observed_victory:
        return None
    upper_elapsed = observed_victory - lower_start
    return {
        "first_active_us": observed_start,
        "last_inactive_before_active_us": lower_start,
        "native_victory_us": observed_victory,
        "guest_elapsed_seconds": (observed_victory - observed_start) / 1_000_000,
        # The active phase can begin between samples. Conservatively count from
        # the previous known inactive sample when certifying the deadline.
        "guest_elapsed_upper_bound_seconds": upper_elapsed / 1_000_000,
        "goal_guest_seconds": CLEAR_GOAL_GUEST_SECONDS,
        "goal_met": upper_elapsed <= CLEAR_GOAL_GUEST_SECONDS * 1_000_000,
    }


def run_benchmark(args: argparse.Namespace, *, world_observer_factory=None, emulator_factory=None,
                  on_progress=None) -> dict:
    """Evaluate frozen weights, with an optional per-stage exact renderer observer context."""
    from fedora_selfplay_policy import LEGACY_CONTROL_VERSION, SelfPlayBout, SelfPlayPolicy

    roster = args.roster.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    exe = args.exe.resolve(strict=True)
    iso = args.iso.resolve(strict=True)
    report_path = args.report.resolve()
    inference = getattr(args, "inference", "legacy-greedy")
    arena = getattr(args, "arena", False)
    rendered_arena = world_observer_factory is not None
    weights = checkpoint.read_bytes()
    version = arena_checkpoint_action_version(weights) if arena else LEGACY_CONTROL_VERSION
    if rendered_arena and version != LEGACY_CONTROL_VERSION:
        raise ValueError("The historical rendered route requires a V1 Arena checkpoint")
    native_transition_start_skip = getattr(args, "native_transition_start_skip", False)
    native_opener_start_skip = getattr(args, "native_opener_start_skip", False)
    if (native_transition_start_skip or native_opener_start_skip) and not args.continuous:
        raise ValueError("Native transition input requires a continuous fixed route")
    protocol = continuous_benchmark_protocol(
        inference, arena=arena, rendered_arena=rendered_arena,
        native_arena_version=version if arena and not rendered_arena else None,
        native_transition_start_skip=native_transition_start_skip,
        native_opener_start_skip=native_opener_start_skip,
    )
    use_pulses = inference != "legacy-greedy"
    tick_ms = args.tick_ms if args.tick_ms is not None else protocol["tick_ms"]
    if not (1 <= args.port <= 65535 and 1 <= args.smoke_stages <= 30 and 16 <= tick_ms <= 200
            and isfinite(args.wall_limit) and 1 <= args.wall_limit <= 600):
        raise ValueError("Expected a valid port, 1–30 stages, a 16–200 ms tick, and a 1–600 second wall limit")
    if use_pulses and (not args.continuous or PULSE_DECISION_MS % tick_ms or PULSE_BUTTON_MS % tick_ms):
        raise ValueError("Pulse experiments require a continuous route and a tick dividing both training intervals")
    roster_sha, fixtures = _verified_roster(roster)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.touch(exist_ok=False)
    report = {
        **protocol, "schema": protocol["schema"] if args.continuous else _SCHEMA,
        "status": "running", "roster_sha256": roster_sha,
        "checkpoint_sha256": sha256(weights).hexdigest(), "engine_sha256": _digest(exe),
        "game_sha256": _digest(iso), "player_main": TEAM[0], "player_support": TEAM[1],
        "health_carry": args.continuous, "tick_ms": tick_ms, "seed": args.seed,
        "stages_requested": args.smoke_stages, "stages": [],
        **({"stage_retries": 0} if args.continuous else {}),
    }
    if arena:
        report.update(RENDERED_ARENA_REPORT_FIELDS if rendered_arena else NATIVE_ARENA_REPORT_FIELDS)
    _write_report(report_path, report)
    # The native route sometimes needs 15 guest seconds just to advance the setup.
    # Exact stepping and capture can make that take longer than the default wall budget.
    opener_wall = min(args.wall_limit, CONTINUOUS_OPENER_WALL_LIMIT) if args.continuous else 0
    options = BoutOptions(exact=True, tick_us=tick_ms * 1000, game_limit=150, wall_limit=args.wall_limit,
                          native_opener_wall_limit=opener_wall,
                          native_transition_start_skip=native_transition_start_skip,
                          native_opener_start_skip=native_opener_start_skip)
    emulator_wall_budget = args.smoke_stages * (args.wall_limit + opener_wall) + 50
    try:
        with tempfile.TemporaryDirectory(dir=report_path.parent, prefix=".fixed-benchmark-") as temporary:
            root = Path(temporary)
            pinned = root / "pinned.pt"
            pinned.write_bytes(weights)
            if arena:
                from fedora_arena_training import ArenaLearner

                model = ArenaLearner(pinned, device=args.device, seed=args.seed, training=False)
            else:
                model = SelfPlayPolicy(pinned, device=args.device, seed=args.seed, training=False)
            report["generation"] = model.generation
            if arena and getattr(model.model, "uses_round_memory", False):
                report["round_memory"] = True
            _write_report(report_path, report)
            if on_progress is not None:
                on_progress(report)
            log = report_path.with_name(report_path.name + ".emulator.log")
            emulator = emulator_factory or (_rendered_offline_emulator if rendered_arena else _offline_emulator)
            with emulator(exe, iso, root, args.port, emulator_wall_budget, log) as client:
                if args.continuous:
                    client.set_stepping(True)
                    client.request("game.state.load", path=str(fixtures[0][1]), wait=True, _timeout=18)
                if rendered_arena:
                    clock = client.request("gpu.record.frameClock")
                    if type(clock.get("vblank")) is not int:
                        raise PPSSPPError("Rendered arena evaluation requires the patched Vulkan debugger")
                route_wall_start = time.monotonic()
                for fixture, snapshot in fixtures[:args.smoke_stages]:
                    stage, enemy, assist = (fixture[field] for field in ("stage", "opponent", "support"))
                    if _digest(snapshot) != fixture["sha256"]:
                        raise ValueError(f"Pinned opener changed before stage {stage}")
                    stage_seed = args.seed + stage
                    if arena:
                        bout = SelfPlayBout(model.model, model.device, model.generation, stage_seed, training=False,
                                            action_version=model.action_version)
                    else:
                        bout = model.new_bout(seed=stage_seed, training=False)
                    if inference == "pulse-sampled":
                        # Change this bout's inference output only, keeping the actor and trajectory recorder frozen.
                        bout._model = _SampledLogits(bout._model, stage_seed)

                    def verify_and_pin(reader, battle) -> None:
                        if (battle.fighters[1].character, reader.support_character(1)) != (enemy, assist):
                            raise PPSSPPError(f"Native route diverged from the pinned roster at stage {stage}")
                        if stage < args.smoke_stages:
                            next_fixture = fixtures[stage][0]
                            _pin_next_opponent(client, next_fixture["opponent"], next_fixture["support"])

                    supports = (TEAM[1], assist)
                    observation = world_observer_factory(client, args.port, supports) if rendered_arena else nullcontext()
                    with observation as observer:
                        if rendered_arena and (
                            not callable(getattr(observer, "observe", None))
                            or not callable(getattr(observer, "before_guest_advance", None))
                        ):
                            raise ValueError("Rendered arena evaluation requires an exact native Survival observer")
                        if arena:
                            controller = _ArenaPulseController(client, bout, supports, world_observer=observer)
                        elif use_pulses:
                            controller = _PulseController(
                                client, bout, supports, PULSE_DECISION_MS * 1000, PULSE_BUTTON_MS * 1000,
                            )
                        else:
                            controller = _FrozenController(client, bout, supports)
                        result = run_bout(
                            client, snapshot, lambda _client: controller, options, train=False, track_route=True,
                            continue_stage=stage - 1 if args.continuous else None,
                            on_native_opener=verify_and_pin if args.continuous else None,
                            **({"before_policy_step": controller.sample_guest_clock} if arena else {}),
                            **({"before_guest_advance": observer.before_guest_advance} if rendered_arena else {}),
                        )
                    if use_pulses:
                        result["policy_decisions"] = controller.policy_decisions
                    if arena:
                        result["public_signature_read_retries"] = controller.public_signature_read_retries
                        result["public_signature_batch_reads"] = controller.public_signature_batch_reads
                        result["stiyl_hud_samples"] = controller.hud_samples
                        result["sister_hud_samples"] = controller.sister_hud_samples
                        result["timer_hud_samples"] = controller.timer_hud_samples
                        result["gauge_hud_samples"] = controller.gauge_hud_samples
                        result["itsuwa_hud_samples"] = controller.itsuwa_hud_samples
                        result["itsuwa_element_samples"] = controller.itsuwa_element_samples
                        result["origami_hud_samples"] = controller.origami_hud_samples
                        if rendered_arena:
                            result["visible_clone_samples"] = controller.visible_clone_samples
                            result["visible_assist_samples"] = controller.visible_assist_samples
                            result["rendered_world_samples"] = controller.rendered_world_samples
                            result["visible_attachment_samples"] = controller.visible_attachment_samples
                            result["world_capture_attempts"] = observer.capture_attempts
                            result["world_capture_rejections"] = observer.capture_rejections
                        else:
                            result["native_clone_samples"] = controller.native_clone_samples
                            result["native_assist_samples"] = controller.native_assist_samples
                            result["native_attachment_samples"] = controller.native_attachment_samples
                    if (result["stage"], result["enemy"], result["enemy_support"]) != (stage, enemy, assist):
                        raise PPSSPPError(f"Game did not enter the pinned stage {stage}")
                    if not args.continuous or stage == 1:
                        if result["start_phase"] != fixture["phase"]:
                            raise PPSSPPError(f"Game did not restore the pinned setup phase at stage {stage}")
                        result["snapshot_sha256"] = fixture["sha256"]
                        result["route_entry"] = "initial_snapshot"
                    else:
                        del result["snapshot"]
                    result["route_wall_elapsed_seconds"] = round(time.monotonic() - route_wall_start, 3)
                    report["stages"].append(result)
                    _write_report(report_path, report)
                    if on_progress is not None:
                        on_progress(report)
                    print(json.dumps({"event": "fixed_benchmark_stage", **result}), flush=True)
                    if not result["native_fight_observed"] or result["outcome"] not in ("win", "loss"):
                        raise PPSSPPError(f"Stage {stage} did not produce a verified native result")
                    if args.continuous and result["outcome"] == "loss":
                        break
        results = report["stages"]
        report.update(
            status="complete" if args.smoke_stages == 30 else "smoke_complete",
            wins=sum(result["outcome"] == "win" for result in results),
            losses=sum(result["outcome"] == "loss" for result in results),
            mean_enemy_hp_fraction_removed=sum(
                max(0, 1 - result["hp_end"][1] / result["hp_start"][1]) for result in results
            ) / len(results),
        )
        if args.continuous:
            report["native_total_score"] = results[-1]["score"]
            if (timing := native_clear_timing(report)) is not None:
                report["native_clear_timing"] = timing
    except BaseException as error:
        report.update(status="incomplete", error=str(error))
        raise
    finally:
        _write_report(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Snapshot the fixed 30 benchmark fixtures")
    prepare.add_argument("destination", type=Path)
    prepare.add_argument("sources", type=Path, nargs="+")
    run = commands.add_parser("run", help="Evaluate a pinned checkpoint in an offline emulator")
    for name in ("exe", "iso", "roster", "checkpoint", "report"):
        run.add_argument(f"--{name}", required=True, type=Path)
    run.add_argument("--port", default=49970, type=int)
    run.add_argument("--seed", default=BENCHMARK_SEED, type=int)
    run.add_argument("--tick-ms", type=int, help="Default 40 ms for the standard benchmark and 25 ms for pulses")
    run.add_argument("--inference", choices=("legacy-greedy", "pulse-greedy", "pulse-sampled"),
                     default="legacy-greedy")
    run.add_argument("--arena", action="store_true", help="Read a structured arena checkpoint for evaluation only")
    run.add_argument("--arena-rendered-assist", action="store_true",
                     help="Use the patched Fedora Vulkan renderer to observe certified ordinary assists")
    run.add_argument("--wall-limit", default=100, type=float)
    run.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    run.add_argument("--continuous", action="store_true", help="Use one native campaign with carryover and a fixed draft")
    run.add_argument("--native-transition-start-skip", action="store_true",
                     help="Use PSP Start to skip phase-26 post-KO movies before the final stage")
    run.add_argument("--native-opener-start-skip", action="store_true",
                     help="Use PSP Start to skip the next stage’s phase-3 entrance cutscene")
    run.add_argument("--smoke-stages", default=30, type=int, help="An abbreviated test never counts as a complete benchmark")
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare_roster(args.destination, args.sources))
    else:
        import torch

        torch.set_num_threads(1)
        observer_factory = None
        if args.arena_rendered_assist:
            if not args.arena or not args.continuous or args.inference == "legacy-greedy":
                parser.error("--arena-rendered-assist requires --arena --continuous with pulse inference")
            from fedora_benchmark_assist import survival_assist_observer

            observer_factory = survival_assist_observer
        report = run_benchmark(args, world_observer_factory=observer_factory)
        print(json.dumps({"event": "fixed_benchmark_finished", "report": str(args.report),
                          **{key: report[key] for key in ("status", "wins", "losses")}}), flush=True)


if __name__ == "__main__":
    main()
