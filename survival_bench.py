"""Benchmark or train on Survival openers in one isolated PPSSPP instance."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
import inspect
from itertools import product
import json
from math import hypot, isfinite
from pathlib import Path
from random import Random
import shutil
import socket
from statistics import mean
import subprocess
import tempfile
import time
from typing import TYPE_CHECKING

from accel_policy import NATIVE_ASSIST_STYLES, TEACHER_STYLES
from game_state import BattleState, GameStateReader
from player import FighterController, PACKAGE_DIR, PROJECT_DIR
from policy import InputAction
from ppsspp import PPSSPPClient, PPSSPPError, launch
from ppsspp import wait_guest_clock as _wait_clock

if TYPE_CHECKING:
    from neural_policy import NeuralPolicy


_TEAM = (5, 8)
_OFFENSE = frozenset({"square", "triangle", "circle"})
_HOST_LIMIT = 75.0
_POLICIES = ("baseline", "gru", *TEACHER_STYLES)
_BRANCH_PULSE_US = 83_333
_BRANCH_GUARD_US = 166_667
_BRANCH_COUNTER_US = 420_000
_BRANCH_COUNTER = ("up", "triangle")
_FAR_QUAKE_RAW_DISTANCE = 1.65
_POLICY_CLOCK_TOLERANCE_US = 2
# The emulator can stop a few CPU instructions past the deadline. Whole-round
# comparisons also check the guest VBlank to reject any shifted input frame.
_ROUND_CLOCK_TOLERANCE_US = 50
_PSP_FRAME_US = 16_667
_BRANCH_ARMS = (
    ("neutral", (), _BRANCH_PULSE_US),
    ("sidestep_left", ("left", "cross"), _BRANCH_PULSE_US),
    ("sidestep_right", ("right", "cross"), _BRANCH_PULSE_US),
    ("guard", ("cross",), _BRANCH_GUARD_US),
    ("interrupt_gust", _BRANCH_COUNTER, _BRANCH_PULSE_US),
)


@dataclass(frozen=True)
class BoutOptions:
    exact: bool = False
    tick_us: int = 60_000
    game_limit: float = 150.0
    wall_limit: float = 340.0
    native_opener_wall_limit: float = 20.0
    native_transition_start_skip: bool = False
    native_opener_start_skip: bool = False


def host_load() -> dict[str, float]:
    """Average several CPU, RAM and RTX measurements before adding an instance."""
    import psutil

    series = []
    for _ in range(3):
        cpu = psutil.cpu_percent(interval=0.6)
        ram = psutil.virtual_memory().percent
        gpu_result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        total, free, gpu = (float(value) for value in gpu_result.splitlines()[0].split(","))
        series.append((cpu, ram, 100.0 * (total - free) / total, gpu))
    return {
        field: round(mean(values), 1)
        for field, values in zip(("cpu", "ram", "vram", "gpu"), zip(*series))
    }


def _status(client: PPSSPPClient) -> tuple[int, bool]:
    reply = client.request("cpu.status")
    return int(reply["us"]), reply["stepping"]


def _request_cpu_transition(client: PPSSPPClient, *, stepping: bool) -> int:
    now, current = _status(client)
    if current == stepping:
        return now
    event = "cpu.stepping" if stepping else "cpu.resume"
    # CPU transitions are broadcasts and have no same-ticket reply.
    client._ws.send(json.dumps({"event": event}))
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        now, current = _status(client)
        if current == stepping:
            return now
        time.sleep(0.002)
    raise PPSSPPError(f"CPU did not enter the state requested by {event}")


def _step_clock(client: PPSSPPClient, delta_us: int) -> int:
    reply = client.request("cpu.runUntilTime", relativeUs=delta_us)
    return _wait_clock(client, int(reply["targetUs"]), exact=True)


def _step_round_clock(client: PPSSPPClient, target_us: int) -> int:
    reply = client.request("cpu.runUntilTime", us=target_us)
    if int(reply["targetUs"]) != target_us:
        raise PPSSPPError("Emulator acknowledged a different round comparison deadline")
    return _wait_clock(client, target_us, exact=True)


def _advance_exact_tick(client, now, target_us, active_from, battle, before_guest_advance):
    """Allow one paused observation inside a tick without moving its deadline."""
    stepped = False

    def advance_to(intermediate_us):
        nonlocal stepped
        if (stepped or type(intermediate_us) is not int
                or not now + _POLICY_CLOCK_TOLERANCE_US < intermediate_us < target_us - _ROUND_CLOCK_TOLERANCE_US):
            raise ValueError("Observation must split the current guest tick once at an interior time")
        stepped = True
        reached = _step_round_clock(client, intermediate_us)
        if not now < reached < target_us or abs(reached - intermediate_us) > _ROUND_CLOCK_TOLERANCE_US:
            raise PPSSPPError("Observation split missed its guest deadline")
        return reached

    before_guest_advance(now, target_us, active_from, battle, advance_to)
    following = _step_round_clock(client, target_us)
    if abs(following - target_us) > _ROUND_CLOCK_TOLERANCE_US:
        raise PPSSPPError("Observation tick missed its guest deadline")
    return following


def _guest_vblank(client: PPSSPPClient) -> int:
    vblank = client.request("cpu.evaluate", expression="vcount").get("uintValue")
    if type(vblank) is not int or not 0 <= vblank < 2**32:
        raise PPSSPPError("Emulator did not report a valid guest VBlank counter")
    return vblank


def _sample_vblank(client: PPSSPPClient, reader: GameStateReader, now: int) -> int:
    if reader.sample_us == now and reader.sample_vblank is not None:
        return reader.sample_vblank
    return _guest_vblank(client)


def _fighter_samples(battle: BattleState) -> list[dict]:
    return [
        {
            "action_id": fighter.action_id, "action_ticks": fighter.action_ticks,
            "hp": fighter.hp, "overdrive_hp": fighter.overdrive_hp,
            "flags": fighter.flags, "combo_received": fighter.combo_received,
            "assist_cooldown": fighter.assist_cooldown, "position": fighter.position,
        }
        for fighter in battle.fighters
    ]


def _is_native_opener(battle: BattleState | None, stage: int) -> bool:
    return bool(
        battle is not None and battle.survival and battle.stage == stage
        and battle.survival_phase in (4, 5, 6)
        and battle.fighters[1].hp == battle.fighters[1].max_hp
    )


def _await_native_opener(
    client: PPSSPPClient, reader: GameStateReader, stage: int, options: BoutOptions,
    *, metrics: dict | None = None,
) -> tuple[int, BattleState]:
    start, _ = _status(client)
    wall_start = time.monotonic()
    now = start
    deadline = wall_start + min(options.wall_limit, options.native_opener_wall_limit)
    guest_deadline = start + 25_000_000
    start_pressed = False
    next_input = start
    presses = 0
    try:
        while time.monotonic() < deadline and now < guest_deadline:
            battle = reader.sample(native_survival=True)
            if _is_native_opener(battle, stage):
                opened = reader.sample_us if reader.sample_us is not None else now
                if metrics is not None:
                    metrics.update(native_opener_skip_presses=presses,
                                   native_opener_guest_elapsed_seconds=(opened - start) / 1_000_000)
                return opened, battle
            if battle is not None and battle.survival and (
                battle.stage > stage or battle.stage == stage and battle.active
            ):
                raise PPSSPPError(f"Missed the native opener for stage {stage + 1}")
            # Phase 3 is the incoming fighters' native entrance cutscene.
            # Require the next stage's initialized fighters, and release
            # Start before returning to the warning and first active samples.
            can_skip = (
                options.native_opener_start_skip and options.exact and stage > 0
                and battle is not None and battle.survival and battle.stage == stage
                and battle.survival_phase == 3 and not battle.active
                and battle.fighters[0].character == _TEAM[0]
                and not any(fighter.native_knockout for fighter in battle.fighters)
                and battle.fighters[1].hp == battle.fighters[1].max_hp
            )
            if start_pressed and (not can_skip or now >= next_input):
                client.set_buttons({"start": False})
                start_pressed = False
                next_input = now + 50_000
            elif can_skip and now >= next_input:
                start_pressed = True
                client.set_buttons({"start": True})
                next_input = now + 50_000
                presses += 1
            now = (_step_clock(client, options.tick_us) if options.exact
                   else _wait_clock(client, now + options.tick_us, exact=False))
    finally:
        if start_pressed:
            client.set_buttons({"start": False})
    elapsed_wall = time.monotonic() - wall_start
    elapsed_guest = (now - start) / 1_000_000
    reason = "guest" if now >= guest_deadline else "wall"
    raise PPSSPPError(
        f"No initialized native opener for stage {stage + 1}: {reason} time limit reached "
        f"({elapsed_guest:.3f} guest seconds, {elapsed_wall:.3f} wall seconds)"
    )


def _capture_native_opener(
    reader: GameStateReader, expected: BattleState, directory: Path, port: int, pid: int,
) -> dict:
    from encounter_bank import save_current_opening

    client = reader.client
    event = {"event": "native_route_opener", "stage": expected.stage + 1,
             "enemy": expected.fighters[1].character, "opener_snapshot": None}
    resume = False
    try:
        _, stepping = _status(client)
        resume = not stepping
        if resume:
            _request_cpu_transition(client, stepping=True)
        armed = reader.sample(native_survival=True)
        if not _is_native_opener(armed, expected.stage) or armed.fighters[1].character != event["enemy"]:
            return {**event, "reason": "setup no longer verifiable"}
        event.update(enemy_support=reader.support_character(1), phase=armed.survival_phase)
        path = save_current_opening(reader, port, pid, directory, minimum=expected.stage + 1)
        if path is None:
            return {**event, "reason": "no new verified opener saved"}
        return {**event, "opener_snapshot": str(path)}
    except (OSError, PPSSPPError) as exc:
        return {**event, "reason": str(exc)}
    finally:
        if resume:
            _request_cpu_transition(client, stepping=False)


def run_bout(
    client: PPSSPPClient,
    snapshot: Path,
    policy_factory: Callable[[PPSSPPClient], FighterController],
    options: BoutOptions = BoutOptions(),
    *,
    on_sample: Callable[[dict], None] | None = None,
    train: bool = False,
    stop_before_input: Callable[[int, BattleState], bool] | None = None,
    stop_after_input: Callable[[int, BattleState, InputAction | None], bool] | None = None,
    pause_for_decision: Callable[[int, BattleState], bool] | None = None,
    before_policy_step: Callable[[int, int, BattleState, FighterController], None] | None = None,
    continue_stage: int | None = None,
    on_native_opener: Callable[[GameStateReader, BattleState], None] | None = None,
    track_route: bool = False,
    controller: FighterController | None = None,
    before_guest_advance: Callable[
        [int, int, int | None, BattleState | None, Callable[[int], int]], None
    ] | None = None,
) -> dict:
    """Replay one opener and optionally learn from its native outcome."""
    if continue_stage is not None and train:
        raise ValueError("Native route continuation requires a frozen policy")
    if train and (stop_before_input is not None or stop_after_input is not None or before_policy_step is not None):
        raise ValueError("Diagnostic forks cannot train on the prefix")
    if stop_after_input is not None and not options.exact and pause_for_decision is None:
        raise ValueError("A policy decision fork requires paused emulation")
    if before_guest_advance is not None and (train or not options.exact):
        raise ValueError("Observation tick splitting requires frozen exact emulation")
    if (options.native_transition_start_skip or options.native_opener_start_skip) and (
        train or not options.exact or continue_stage is None
    ):
        raise ValueError("Native transition input requires a frozen continuous route")
    opener_metrics = {} if options.native_opener_start_skip else None
    reader = GameStateReader(client)
    if continue_stage is None:
        _request_cpu_transition(client, stepping=True)
        client.neutral()
        client.request("game.state.load", path=str(snapshot.resolve(strict=True)), wait=True, _timeout=18)
        start, stepping = _status(client)
        if not stepping:
            raise PPSSPPError("Snapshot restore unexpectedly resumed emulation")
        first = reader.sample(native_survival=True)
    else:
        start, first = _await_native_opener(client, reader, continue_stage, options, metrics=opener_metrics)
    if first is None or not first.survival:
        raise ValueError("Snapshot does not contain an initialized Survival battle")
    if first.survival_phase is not None and first.survival_phase > 7:
        raise ValueError(f"Snapshot is past the Survival opener and fight (phase {first.survival_phase})")
    if (first.fighters[0].character, reader.support_character(0)) != _TEAM:
        raise ValueError("The snapshot does not use Accelerator and Tsuchimikado")
    if continue_stage is not None and on_native_opener is not None:
        on_native_opener(reader, first)
    enemy_support = reader.support_character(1) if track_route else None
    if controller is None:
        controller = policy_factory(client)
    adapter_switches_at_start = (
        controller.neural.decision_adapter_switches
        if getattr(controller.neural, "decision_adapter", None) is not None else None
    )
    neural = controller.neural if train else None
    if train and (neural is None or not neural.training or neural.rollout_dir is not None):
        raise ValueError("Training bouts require a local neural learner")
    played_generation = neural.updates if neural is not None else None
    if not options.exact and continue_stage is None:
        _request_cpu_transition(client, stepping=False)

    wall_start = time.monotonic()
    now = start
    last = first
    active_from = None
    last_inactive_before_active = start
    native_victory_at = None
    first_active_hp = None
    winner = None
    result_source = "incomplete"
    score = None
    attack_starts = 0
    attack_us = 0
    previous_attack = False
    previous_cross_only = False
    guard_presses = 0
    ukemi_presses = 0
    samples = 0
    dealt = 0
    taken = 0
    opener_release = None
    opener_next = start
    transition_release = None
    transition_next = start
    transition_presses = 0
    seen_phases = set()
    observed_native_fight = False
    learn_from_bout = False
    try:
        while now - start < options.game_limit * 1_000_000 and time.monotonic() - wall_start < options.wall_limit:
            battle = reader.sample(native_survival=True)
            if not options.exact and reader.sample_us is not None:
                now = reader.sample_us
            if battle is not None and battle.survival_phase is not None:
                seen_phases.add(battle.survival_phase)
            if active_from is None and now - start > 15_000_000:
                result_source = "no_active_battle"
                break
            if battle is not None:
                if active_from is not None and first.stage < 29 and battle.stage == first.stage + 1:
                    winner, result_source = 0, "stage_advanced"
                    break
                if battle.stage != first.stage:
                    result_source = "unexpected_stage"
                    break
                taken += max(0, last.fighters[0].hp - battle.fighters[0].hp)
                dealt += max(0, last.fighters[1].hp - battle.fighters[1].hp)
                last = battle
                if (track_route and first.stage == 29 and active_from is not None and battle.survival_phase in (0x1B, 0x1C)
                        and native_victory_at is None and battle.survival_winner == 0):
                    native_victory_at = now
                if active_from is not None and battle.survival_phase == 0x1C and battle.survival_winner is not None:
                    winner, result_source = battle.survival_winner, "survival_result"
                    score = reader.survival_result_score(battle)
                    break

            active = battle is not None and battle.active
            if track_route and battle is not None and not active and active_from is None:
                last_inactive_before_active = now
            if opener_release is not None and (now >= opener_release or active):
                client.set_buttons({"square": False})
                opener_release = None
            if battle is not None and battle.survival_phase == 6 and now >= opener_next:
                client.set_buttons({"square": True})
                opener_release = now + 110_000
                opener_next = now + 1_000_000

            attacking = cross_only = False
            if active:
                if stop_before_input is not None and stop_before_input(now, battle):
                    result_source = "diagnostic_fork_saved"
                    break
                observed_native_fight |= battle.survival and battle.survival_phase == 7
                if active_from is None:
                    active_from = now
                    if track_route:
                        first_active_hp = [fighter.hp for fighter in battle.fighters]
                paused_for_input = False
                if pause_for_decision is not None and pause_for_decision(now, battle):
                    armed_at = _request_cpu_transition(client, stepping=True)
                    armed = reader.sample(native_survival=True)
                    if armed is not None and armed.active and armed.survival and armed.stage == battle.stage:
                        if reader.sample_us is not None:
                            armed_at = reader.sample_us
                        taken += max(0, battle.fighters[0].hp - armed.fighters[0].hp)
                        dealt += max(0, battle.fighters[1].hp - armed.fighters[1].hp)
                        now, battle, last = armed_at, armed, armed
                        paused_for_input = True
                    else:
                        _request_cpu_transition(client, stepping=False)
                if before_policy_step is not None and (options.exact or paused_for_input):
                    before_policy_step(now, active_from, battle, controller)
                action = controller.step(battle, (now - active_from) / 1_000_000)
                if stop_after_input is not None and (options.exact or paused_for_input) and stop_after_input(now, battle, action):
                    result_source = "diagnostic_fork_saved"
                    break
                if paused_for_input:
                    _request_cpu_transition(client, stepping=False)
                attacking = action is not None and not _OFFENSE.isdisjoint(action.buttons)
                cross_only = action is not None and action.buttons == ("cross",)
                if cross_only and not previous_cross_only:
                    if action.name in {"ukemi", "accel_ukemi"}:
                        ukemi_presses += 1
                    else:
                        guard_presses += 1
                attack_starts += attacking and not previous_attack
                samples += 1
                if on_sample is not None:
                    on_sample({
                        "us": now - start, "action": action.name if action else None,
                        "buttons": action.buttons if action else (), "distance": battle.distance,
                        "fighters": _fighter_samples(battle),
                        **({"stage": battle.stage + 1} if track_route else {}),
                    })
            elif controller.action is not None:
                controller.clear()
            if options.native_transition_start_skip:
                # The native post-KO movie accepts a fresh Start edge. Start in
                # an active fight opens the pause menu, so scope it to phase 26.
                can_skip = (
                    observed_native_fight and battle is not None and first.stage < 29
                    and battle.survival_phase == 0x1A
                    and battle.fighters[1].native_knockout and not battle.fighters[0].native_knockout
                )
                if transition_release is not None and (not can_skip or now >= transition_release):
                    client.set_buttons({"start": False})
                    transition_release = None
                if can_skip and now >= transition_next:
                    client.set_buttons({"start": True})
                    transition_release = now + 50_000
                    transition_next = now + 100_000
                    transition_presses += 1
            previous_attack = attacking
            previous_cross_only = cross_only

            if before_guest_advance is not None:
                following = _advance_exact_tick(client, now, now + options.tick_us, active_from, battle,
                                                before_guest_advance)
            elif options.exact:
                following = _step_clock(client, options.tick_us)
            else:
                following = _wait_clock(client, now + options.tick_us, exact=False)
            if attacking:
                attack_us += following - now
            now = following
        learn_from_bout = observed_native_fight and winner in (0, 1)
    finally:
        wall_elapsed = time.monotonic() - wall_start
        if neural is not None and not learn_from_bout:
            neural.abort_round()
        controller.clear()
        client.neutral()

    idle_actions = getattr(controller.neural, "idle_positioning_actions", None)
    pursuit_choices = getattr(controller.neural, "pursuit_choices", None)
    update = None
    if neural is not None and winner in (0, 1):
        if learn_from_bout:
            update = neural.finish_round(winner == 0, last)
        else:
            winner, result_source = None, "native_fight_not_observed"
    if result_source == "incomplete":
        result_source = "wall_time_limit" if wall_elapsed >= options.wall_limit else "guest_time_limit"
    guest_elapsed = (now - start) / 1_000_000
    result = {
        "snapshot": snapshot.name,
        "stage": first.stage + 1,
        "enemy": first.fighters[1].character,
        "outcome": "win" if winner == 0 else "loss" if winner == 1 else "incomplete",
        "source": result_source,
        "score": score,
        "start_us": start,
        "start_phase": first.survival_phase,
        "observed_phases": sorted(seen_phases),
        "game_seconds": round(guest_elapsed, 3),
        "wall_seconds": round(wall_elapsed, 3),
        "effective_speed_percent": round(100 * guest_elapsed / wall_elapsed, 1) if wall_elapsed else None,
        "samples": samples,
        "attack_starts": attack_starts,
        "guard_presses": guard_presses, "ukemi_presses": ukemi_presses,
        "attack_seconds": round(attack_us / 1_000_000, 3),
        "hp_start": [fighter.hp for fighter in first.fighters],
        "hp_end": [fighter.hp for fighter in last.fighters],
        "overdrive_end": [fighter.overdrive_hp for fighter in last.fighters],
        "hp_dealt": dealt,
        "hp_taken": taken,
    }
    if adapter_switches_at_start is not None:
        result["decision_adapter_switches"] = controller.neural.decision_adapter_switches - adapter_switches_at_start
    if getattr(controller.neural, "idle_positioning", False):
        result["idle_positioning_actions"] = idle_actions
    if controller.teacher_style == "zoning_pursuit":
        result["pursuit_choices"] = pursuit_choices
    if track_route:
        result.update(route_entry="initial_snapshot" if continue_stage is None else "native_advance",
                      enemy_support=enemy_support, native_fight_observed=observed_native_fight,
                      hp_first_active=first_active_hp, first_active_us=active_from,
                      last_inactive_before_active_us=last_inactive_before_active if active_from is not None else None,
                      native_victory_us=native_victory_at)
    if options.native_transition_start_skip:
        result["native_transition_skip_presses"] = transition_presses
    if opener_metrics is not None:
        result.update(opener_metrics)
    if neural is not None:
        result.update(
            played_generation=played_generation, updated_generation=neural.updates,
            decisions=update.samples if update is not None else 0,
            update_loss=update.loss if update is not None else None,
            update_seconds=update.seconds if update is not None else None,
            far_quake_casts=getattr(update, "far_quake_casts", 0),
            repeat_far_quake_casts=getattr(update, "repeat_far_quake_casts", 0),
            quake_penalty=getattr(update, "quake_penalty", 0.0),
            whiff_accepted_casts=getattr(update, "whiff_accepted_casts", 0),
            whiff_resolved_casts=getattr(update, "whiff_resolved_casts", 0),
            whiffs=getattr(update, "whiffs", 0),
            whiff_penalty=getattr(update, "whiff_penalty", 0.0),
            blocked_attacks=getattr(update, "blocked_attacks", 0),
            blocked_attack_penalty=getattr(update, "blocked_attack_penalty", 0.0),
            successful_guards=getattr(update, "successful_guards", 0),
            guard_choices_offered=getattr(update, "guard_choices_offered", 0),
            learnable_guard_presses=getattr(update, "learnable_guard_presses", 0),
            tracked_guards=getattr(update, "tracked_guards", 0),
            accepted_guard_poses=getattr(update, "accepted_guard_poses", 0),
            successful_dodges=getattr(update, "successful_dodges", 0),
            defense_bonus=getattr(update, "defense_bonus", 0.0),
            guard_bonus=getattr(update, "guard_bonus", 0.0),
            failed_guards=getattr(update, "failed_guards", 0),
            failed_guard_penalty=getattr(update, "failed_guard_penalty", 0.0),
            damage_taken_penalty=getattr(update, "damage_taken_penalty", 0.0),
            carry_deficit_penalty=getattr(update, "carry_deficit_penalty", 0.0),
            idle_penalty=getattr(update, "idle_penalty", 0.0),
            boosted_guards=getattr(update, "boosted_guards", 0),
            attack_boost_bonus=getattr(update, "attack_boost_bonus", 0.0),
        )
    return result


class _Teacher:
    training = False

    def __init__(self, style: str, seed: int, timing_scale: float = 1.0):
        from accel_policy import AcceleratorPolicy

        self.policy = AcceleratorPolicy(style=style, seed=seed, timing_scale=timing_scale)
        self.accepts_battle = "battle" in inspect.signature(self.policy.choose).parameters

    def abort_round(self) -> None:
        self.policy.reset()

    def pick(self, battle, observation, baseline, slot, now):
        if self.accepts_battle:
            return self.policy.choose(observation, now, battle=battle, slot=slot)
        return self.policy.choose(observation, now)


def controller_factory(
    style: str, model: Path | None, seed: int, aggression: float, gru_teacher: str | None = None,
    gru_temperature: float | None = None,
    teacher_timing_scale: float = 1.0,
    *,
    training_policy: NeuralPolicy | None = None,
    native_assist: bool = False,
):
    def create(client: PPSSPPClient) -> FighterController:
        policy = training_policy
        if style == "gru" and policy is None:
            from neural_policy import NeuralPolicy

            policy = NeuralPolicy(
                model, training=False, device="cpu", seed=seed,
                partner="tsuchimikado", aggression=aggression, evaluation_temperature=gru_temperature,
                approach_defense=gru_teacher == "zoning_approach",
            )
            if not policy.updates:
                raise ValueError("GRU trials require a trained checkpoint")
        elif style != "gru" and style != "baseline":
            policy = _Teacher(style, seed, teacher_timing_scale)
        return FighterController(
            client, slot=0, seed=seed, neural=policy, teacher_style=gru_teacher if style == "gru" else None,
            native_assist=native_assist or style in NATIVE_ASSIST_STYLES,
            teacher_timing_scale=teacher_timing_scale,
        )

    return create


def _bout_order(snapshots: list[Path], epochs: int | None, seed: int):
    if epochs is None:
        yield from ((None, snapshot) for snapshot in snapshots)
        return
    rng = Random(seed)
    for epoch in range(1, epochs + 1):
        order = snapshots.copy()
        rng.shuffle(order)
        yield from ((epoch, snapshot) for snapshot in order)


def _restore_exact_branch(client: PPSSPPClient, path: Path, start_us: int, initial: BattleState) -> GameStateReader:
    client.neutral()
    client.request("game.state.load", path=path.as_posix(), wait=True, _timeout=18)
    now, stepping = _status(client)
    reader = GameStateReader(client)
    if not stepping or now != start_us or reader.sample(native_survival=True) != initial:
        raise PPSSPPError("Diagnostic branch did not restore the same paused fight state")
    return reader


def _clone_frozen_controller(controller: FighterController) -> FighterController:
    import accel_policy
    import neural_policy
    import policy

    neural = controller.neural
    if neural is None or neural.training or neural.collect or neural.evaluation_temperature is not None or controller.learner is not None:
        raise ValueError("Policy continuation requires a deterministic frozen GRU controller")
    # The teacher uses identity to recognize immutable neutral inputs and stock moves.
    shared = (controller.client, neural._model, accel_policy._NEUTRAL, neural_policy._NEUTRAL, policy._NEUTRAL)
    memo = {id(value): value for value in shared}
    memo.update({id(move): move for move in vars(accel_policy).values() if isinstance(move, accel_policy._Move)})
    if neural.decision_observer is not None:
        memo[id(neural.decision_observer)] = None
    frozen = deepcopy(controller, memo)
    frozen.neural.diagnostic_action_override = None
    return frozen


def _replay_policy_arm(
    client: PPSSPPClient, path: Path, start_us: int, initial: BattleState, options: BoutOptions, *,
    controller: FighterController, active_from: int, original_decision: tuple, action_id: int, horizon_us: int,
    round_outcome: bool = False, initial_pulse: str | None = None, verify_guard: bool = False,
    verify_dodge: bool = False,
    guard_hold_us: int | None = None,
) -> dict:
    from neural_policy import _confirmed_guard_contact, _NATIVE_ATTACK_ACCEPT_WINDOW, _NATIVE_DODGES, _NATIVE_DODGE_FLAG

    reader = _restore_exact_branch(client, path, start_us, initial)
    branch = _clone_frozen_controller(controller)
    initial_observed = None

    def observe(sequence, legal, bias, selected, actions):
        nonlocal initial_observed
        initial_observed = sequence, legal, bias, selected, actions

    sequence, legal, bias, _, actions = original_decision
    # For a paired fixed pulse, both controllers make the original decision.
    # The defer arm withholds only its physical input until the common boundary.
    pulse_end = start_us + round(actions[action_id].duration * 1_000_000) if initial_pulse is not None else None
    guard_end = start_us + guard_hold_us if guard_hold_us is not None else None
    hold_guard = verify_guard and guard_end is not None
    aligned_clock = round_outcome or pulse_end is not None
    send = branch.send
    initial_verified = False
    confirmed_guard_contact = False
    native_dodge = False
    hold_boundary_elapsed_us = None
    pulse_end_action = None
    native_opening = set()
    now = start_us
    guest_ticks = [start_us]
    guest_vblanks = [_sample_vblank(client, reader, start_us)] if aligned_clock else None
    clock_differences = []
    last = initial
    status = "initial_action_mismatch"
    native_winner = None
    continuation_steps = 0
    observing_initial = True
    deadline = time.monotonic() + options.wall_limit
    end_us = start_us + horizon_us

    try:
        # Keep the saved decision state, but sync the controller's host input cache.
        client.neutral()
        branch.action = None
        branch.analog = (0.0, 0.0)
        branch.neural.diagnostic_action_override = action_id
        branch.neural.decision_observer = observe
        if initial_pulse == "defer":
            neutral = InputAction("neutral")
            branch.send = lambda _action: send(neutral)
        try:
            first = branch.step(initial, (start_us - active_from) / 1_000_000)
        except ValueError as exc:
            if str(exc) != "A diagnostic action must be legal in frozen Survival":
                raise
            first = None
        finally:
            branch.neural.decision_observer = None
            if initial_pulse == "defer":
                branch.send = send

        initial_verified = (
            initial_observed == (sequence, legal, bias, action_id, actions)
            and first == actions[action_id] and branch.neural.diagnostic_action_override is None
        )
        if initial_verified:
            status = "complete"
            target = min(pulse_end if pulse_end is not None else start_us + options.tick_us, end_us)
            if guard_end is not None:
                target = min(target, guard_end)
            if hold_guard:
                # Read both arms at the same times while the physical guard overrides the policy's output.
                branch.send = lambda _action: send(first)
            while True:
                if time.monotonic() >= deadline:
                    status = "wall_time_limit"
                    break
                following = _step_round_clock(client, target) if aligned_clock else _step_clock(client, target - now)
                guest_ticks.append(following)
                next_target = min(target + options.tick_us, end_us)
                if guard_end is not None:
                    if target < guard_end:
                        next_target = min(next_target, guard_end)
                    elif target == guard_end:
                        next_tick = (target - start_us) // options.tick_us + 1
                        next_target = min(start_us + next_tick * options.tick_us, end_us)
                difference = following - target
                within_tolerance = abs(difference) <= _POLICY_CLOCK_TOLERANCE_US
                one_frame_late = 0 < difference <= _PSP_FRAME_US and (target == end_us or following < next_target)
                deadline_met = abs(difference) <= _ROUND_CLOCK_TOLERANCE_US if aligned_clock else (
                    within_tolerance or one_frame_late
                )
                accepted = following > now and deadline_met
                if not within_tolerance or not accepted:
                    clock_differences.append({
                        "requested_us": target, "observed_us": following,
                        "difference_us": difference, "accepted": accepted,
                    })
                if not accepted:
                    status = "clock_diverged"
                    break
                now = following
                battle = reader.sample(native_survival=True)
                if guest_vblanks is not None:
                    guest_vblanks.append(_sample_vblank(client, reader, now))
                if target == guard_end:
                    hold_boundary_elapsed_us = now - start_us
                    if hold_guard:
                        branch.send = send
                        send(InputAction("neutral"))
                if battle is None or not battle.survival or battle.stage != initial.stage:
                    status = "stage_advanced" if battle is not None and battle.stage == initial.stage + 1 else "state_unavailable"
                    if status == "stage_advanced" and battle.survival:
                        native_winner = 0
                    break
                if tuple(f.character for f in battle.fighters) != tuple(f.character for f in initial.fighters):
                    status = "state_unavailable"
                    break
                observe_opening = (
                    target <= guard_end if hold_guard
                    else observing_initial and now - start_us <= _NATIVE_ATTACK_ACCEPT_WINDOW * 1_000_000
                )
                if observe_opening:
                    own = battle.fighters[0]
                    native_opening.add(own.action_id)
                    if verify_guard:
                        confirmed_guard_contact |= _confirmed_guard_contact(last.fighters[0], own)
                    if verify_dodge:
                        native_dodge |= own.action_id in _NATIVE_DODGES and bool(own.flags & _NATIVE_DODGE_FLAG)
                last = battle
                if target == pulse_end:
                    pulse_end_action = battle.fighters[0].action_id
                    client.neutral()
                    branch.action = None
                    branch.analog = (0.0, 0.0)
                if battle.survival_phase == 0x1C:
                    if battle.survival_winner in (0, 1):
                        native_winner = battle.survival_winner
                    if not round_outcome or native_winner is not None:
                        status = "survival_result"
                        break
                if target == end_us:
                    break
                policy_time = target if aligned_clock else now
                if hold_guard and target < guard_end and not battle.active:
                    # An inactive sample would clear the controller's buttons during the requested hold.
                    target = next_target
                    continue
                next_action = branch.step(battle, (policy_time - active_from) / 1_000_000)
                continuation_steps += 1
                if next_action is not first and next_action is not None and next_action.buttons:
                    observing_initial = False
                target = next_target
    finally:
        client.neutral()

    return {
        "status": status, "elapsed_us": now - start_us,
        "hp_end": [fighter.hp for fighter in last.fighters],
        "hp_lost": [first_fighter.hp - end.hp for first_fighter, end in zip(initial.fighters, last.fighters)],
        "overdrive_end": [fighter.overdrive_hp for fighter in last.fighters],
        "overdrive_delta": [end.overdrive_hp - first_fighter.overdrive_hp for first_fighter, end in zip(initial.fighters, last.fighters)],
        "ending_distance": last.distance, "ending_actions": [fighter.action_id for fighter in last.fighters],
        "initial_action_verified": initial_verified,
        "native_initial_actions": sorted(native_opening), "continuation_steps": continuation_steps,
        "guest_ticks_us": guest_ticks, "clock_differences": clock_differences,
        **({"guest_vblanks": guest_vblanks} if aligned_clock else {}),
        **({"pulse_end_action": pulse_end_action} if pulse_end is not None else {}),
        **({"hold_boundary_elapsed_us": hold_boundary_elapsed_us} if guard_end is not None else {}),
        **({"confirmed_guard_contact": confirmed_guard_contact} if verify_guard else {}),
        **({"native_dodge": native_dodge} if verify_dodge else {}),
        **({"native_winner": native_winner, "ending_hp_source": (
            "last_original_stage_sample" if status == "stage_advanced" else "native_result_sample"
            if status == "survival_result" else None
        )} if round_outcome else {}),
    }


def _replay_defense_arm(
    client: PPSSPPClient, path: Path, start_us: int, initial: BattleState,
    buttons: tuple[str, ...], hold_us: int, horizon_us: int, options: BoutOptions,
    on_sample: Callable[[dict], None] | None, *, verify_guard: bool = False, shared_holds: tuple[int, ...] = (),
) -> dict:
    reader = _restore_exact_branch(client, path, start_us, initial)
    now = start_us
    last = initial
    successful_contact = False
    if verify_guard:
        from neural_policy import _confirmed_guard_contact
    before_counter = None
    counter_us = None
    prior_buttons = ()
    deadline = time.monotonic() + options.wall_limit
    status = "complete"
    edges = (hold_us, *shared_holds, _BRANCH_PULSE_US, _BRANCH_GUARD_US, _BRANCH_COUNTER_US,
             _BRANCH_COUNTER_US + _BRANCH_PULSE_US, horizon_us)
    try:
        while now - start_us < horizon_us:
            if time.monotonic() >= deadline:
                status = "wall_time_limit"
                break
            elapsed = now - start_us
            desired = buttons if elapsed < hold_us else ()
            if _BRANCH_COUNTER_US <= elapsed < _BRANCH_COUNTER_US + _BRANCH_PULSE_US:
                if before_counter is None:
                    before_counter = last
                    counter_us = elapsed
                desired = _BRANCH_COUNTER
            if desired != prior_buttons:
                client.set_buttons({button: button in desired for button in (*prior_buttons, *desired)})
                prior_buttons = desired

            until_edge = min(edge for edge in edges if edge > elapsed)
            now = _step_clock(client, min(options.tick_us, until_edge - elapsed))
            battle = reader.sample(native_survival=True)
            if battle is None or not battle.survival or battle.stage != initial.stage:
                status = "stage_advanced" if battle is not None and battle.stage == initial.stage + 1 else "state_unavailable"
                break
            if verify_guard and now - start_us <= _BRANCH_COUNTER_US:
                successful_contact |= _confirmed_guard_contact(last.fighters[0], battle.fighters[0])
            last = battle
            if on_sample is not None:
                on_sample({
                    "us": now - start_us, "buttons": desired, "distance": battle.distance,
                    "fighters": _fighter_samples(battle),
                })
            if battle.survival_phase == 0x1C:
                status = "survival_result"
                break
    finally:
        client.neutral()

    result = {
        "status": status, "elapsed_us": now - start_us,
        "hp_end": [fighter.hp for fighter in last.fighters],
        "hp_lost": [first.hp - end.hp for first, end in zip(initial.fighters, last.fighters)],
        "overdrive_end": [fighter.overdrive_hp for fighter in last.fighters],
        "overdrive_delta": [end.overdrive_hp - first.overdrive_hp for first, end in zip(initial.fighters, last.fighters)],
        "hp_lost_before_counter": [
            first.hp - mid.hp for first, mid in zip(initial.fighters, before_counter.fighters)
        ] if before_counter is not None else None,
        "counter_pressed_us": counter_us,
        "enemy_hp_lost_after_counter": before_counter.fighters[1].hp - last.fighters[1].hp
        if before_counter is not None else None,
        "ending_distance": last.distance, "ending_actions": [fighter.action_id for fighter in last.fighters],
    }
    if verify_guard:
        result["confirmed_guard"] = successful_contact
    return result


def _compare_policy_decisions(
    client: PPSSPPClient, snapshot: Path, factory: Callable[[PPSSPPClient], FighterController],
    options: BoutOptions, *, scratch: Path, horizon_us: int, fork_index: int, fork_count: int,
    distance_band: tuple[float, float], enemy_action: int | None, enemy_ticks: tuple[int, int] | None,
    checkpoint_sha256: str, output, attack: bool = False, policy_continuation: bool = False, round_outcome: bool = False,
    defer_quake: bool = False, guard_hold_us: int | None = None, evasion: bool = False,
) -> None:
    from neural_policy import _ACTION_IDS, _GUARD

    decision = None
    matches = 0
    last_fork_us = None
    last_pause_us = None
    eligible_samples = new_decisions = alternatives_legal = pauses = 0
    checkpoint_version = None
    policy_start = None
    reader = GameStateReader(client)
    with snapshot.open("rb") as stream:
        source_sha256 = file_digest(stream, "sha256").hexdigest()

    def observed(sequence, legal, bias, chosen, actions):
        nonlocal decision
        decision = sequence, legal, bias, chosen, actions

    def create(connection):
        nonlocal checkpoint_version
        controller = factory(connection)
        checkpoint_version = controller.neural.checkpoint_version
        controller.neural.decision_observer = observed
        return controller

    def eligible(now, battle):
        own, enemy = battle.fighters
        return (
            battle.survival_phase == 7 and own.action_id == 2
            and battle.distance is not None and distance_band[0] <= battle.distance <= distance_band[1]
            and (not attack or (own.character == _TEAM[0] and (defer_quake or battle.distance >= _FAR_QUAKE_RAW_DISTANCE)))
            and (enemy_ticks is None or (enemy.action_ticks is not None and enemy_ticks[0] <= enemy.action_ticks <= enemy_ticks[1]))
            and (attack or 54 <= enemy.action_id < _ACTION_IDS)
            and (enemy_action is None or enemy.action_id == enemy_action)
            and (last_fork_us is None or now - last_fork_us >= 450_000)
        )

    def pause(now, battle):
        nonlocal decision, last_pause_us, pauses
        decision = None
        if not eligible(now, battle) or (last_pause_us is not None and now - last_pause_us < 100_000):
            return False
        last_pause_us = now
        pauses += 1
        return True

    def before_step(now, active_from, battle, controller):
        nonlocal policy_start
        policy_start = (_clone_frozen_controller(controller), active_from) if eligible(now, battle) else None

    def capture(now, battle, action):
        nonlocal decision, matches, last_fork_us, eligible_samples, new_decisions, alternatives_legal
        observed_decision, decision = decision, None
        if not eligible(now, battle):
            return False
        eligible_samples += 1
        if observed_decision is None:
            return False
        new_decisions += 1
        _, legal, _, chosen, actions = observed_decision
        selected = actions[chosen]
        if defer_quake:
            if not _emitted_quake(chosen, legal, actions, action):
                return False
            alternatives_legal += 1
        elif attack or evasion:
            alternatives = (_evasion_alternatives if evasion else _attack_alternatives)(chosen, legal, actions, action)
            if not alternatives:
                return False
            alternatives_legal += 1
        else:
            if not legal[_GUARD]:
                return False
            alternatives_legal += 1
            guard = actions[_GUARD]
            if (chosen == _GUARD or selected.analog_x or selected.analog_y or guard.duration <= 0
                    or selected.duration * 1_000_000 > _BRANCH_COUNTER_US):
                return False
            if round_outcome and (not legal[chosen] or action != selected or selected.buttons == guard.buttons):
                return False
        matches += 1
        last_fork_us = now
        if matches < fork_index:
            return False
        if policy_continuation and policy_start is None:
            raise PPSSPPError("Policy fork did not retain the controller state preceding the selected input")
        client.neutral()
        client.request("game.state.save", path=scratch.as_posix(), wait=True, _timeout=18)
        saved_at, paused = _status(client)
        same_battle = reader.sample(native_survival=True) == battle
        if saved_at != now or not paused or not same_battle:
            raise PPSSPPError(
                f"Policy fork did not retain its exact decision state (clock {now} to {saved_at}, "
                f"paused={paused}, same battle={same_battle})"
            )
        if defer_quake:
            record = _record_quake_defer
            continuation = {"policy_start": policy_start, "round_outcome": round_outcome}
        elif attack or evasion:
            record = _record_policy_alternatives
            continuation = {"policy_start": policy_start, "round_outcome": round_outcome,
                            "alternatives": alternatives, "evasion": evasion}
        elif round_outcome:
            record = _record_policy_guard_round
            continuation = {"policy_start": policy_start, "guard_hold_us": guard_hold_us}
        else:
            record = _record_policy_guard
            continuation = {}
        record(
            client, snapshot.name, battle, now, observed_decision, options,
            scratch=scratch, horizon_us=horizon_us, fork_index=matches, checkpoint_version=checkpoint_version,
            source_sha256=source_sha256, checkpoint_sha256=checkpoint_sha256, output=output,
            **continuation,
        )
        if matches >= fork_index + fork_count - 1:
            return True
        client.request("game.state.load", path=scratch.as_posix(), wait=True, _timeout=18)
        if _status(client) != (now, True) or reader.sample(native_survival=True) != battle:
            raise PPSSPPError("Policy prefix did not resume at the verified decision state")
        scratch.unlink()
        if selected.buttons:
            client.set_buttons(dict.fromkeys(selected.buttons, True))
        return False

    prefix = run_bout(
        client, snapshot, create, options, stop_after_input=capture,
        pause_for_decision=pause if not options.exact else None,
        before_policy_step=before_step if policy_continuation else None,
    )
    print(json.dumps({"event": "policy_branch_scan", "snapshot": snapshot.name, "fork_index": fork_index,
                      "matching_decisions": matches, "source": prefix["source"], "pauses": pauses,
                      "eligible_samples": eligible_samples, "new_decisions": new_decisions,
                      **({"branch": "defer_quake" if defer_quake else "attack", "alternatives_legal": alternatives_legal} if attack
                         else {"branch": "evasion", "alternatives_legal": alternatives_legal} if evasion
                         else {"guard_legal": alternatives_legal})}), flush=True)


def _record_policy_guard(
    client, snapshot_name, initial, start_us, decision, options, *, scratch, horizon_us,
    fork_index, checkpoint_version, source_sha256, checkpoint_sha256, output,
):
    from neural_policy import _GUARD, _MACROS

    sequence, legal, bias, chosen, actions = decision
    results = {}
    for action_id in (chosen, _GUARD):
        action = actions[action_id]
        results[action_id] = _replay_defense_arm(
            client, scratch, start_us, initial, action.buttons, round(action.duration * 1_000_000),
            horizon_us, options, None, verify_guard=action_id == _GUARD,
        )
    rejected, preferred = results[chosen], results[_GUARD]
    self_saved = rejected["hp_lost"][0] - preferred["hp_lost"][0]
    extra_dealt = preferred["hp_lost"][1] - rejected["hp_lost"][1]
    margin = self_saved + extra_dealt
    with scratch.open("rb") as stream:
        fork_sha256 = file_digest(stream, "sha256").hexdigest()
    print(json.dumps({"event": "policy_branch_result", "snapshot": snapshot_name, "fork_index": fork_index,
                      "source_sha256": source_sha256, "fork_sha256": fork_sha256, "guest_us": start_us,
                      "stage": initial.stage + 1, "enemy": initial.fighters[1].character,
                      "enemy_action": initial.fighters[1].action_id, "distance": initial.distance,
                      "selected": actions[chosen].name, "guard_seconds": actions[_GUARD].duration,
                      "self_hp_saved": self_saved, "extra_hp_dealt": extra_dealt,
                      "chosen_arm": rejected, "guard_arm": preferred}), flush=True)
    if rejected["status"] != "complete" or preferred["status"] != "complete":
        return
    guard_won = preferred["confirmed_guard"] and self_saved > 0 and margin >= 300 and extra_dealt >= -250
    guard_lost = self_saved <= 0 and margin <= -300 and extra_dealt <= 0
    if not (guard_won or guard_lost):
        return
    print(json.dumps({
        "event": "policy_branch_comparison", "checkpoint_sha256": checkpoint_sha256,
        "source_sha256": source_sha256, "fork_sha256": fork_sha256,
        "enemy": initial.fighters[1].character, "version": checkpoint_version,
        "ids": [frame.ids for frame in sequence], "features": [frame.features for frame in sequence],
        "legal": legal, "bias": bias if bias is not None else (0.0,) * len(_MACROS),
        "observed": chosen, "chosen": chosen if guard_won else _GUARD,
        "preferred": _GUARD if guard_won else chosen, "margin_hp": abs(margin),
    }, allow_nan=False), file=output, flush=True)


def _playable_branch_action(action):
    return not (action.analog_x or action.analog_y) and 0 < action.duration * 1_000_000 <= _BRANCH_COUNTER_US


def _emitted_quake(chosen, legal, actions, emitted):
    from neural_policy import _QUAKE_BUTTONS

    selected = actions[chosen]
    return (
        legal[chosen] and emitted == selected and _playable_branch_action(selected)
        and selected.name in {"accel_quake", "neural_quake"} and frozenset(selected.buttons) == _QUAKE_BUTTONS
    )


def _attack_alternatives(chosen, legal, actions, emitted):
    from neural_policy import _APPROACH, _BASELINE, _FORWARD_LIGHT, _GUST

    if not _emitted_quake(chosen, legal, actions, emitted):
        return ()
    candidates = (_APPROACH, _GUST, _FORWARD_LIGHT)
    if frozenset(actions[_BASELINE].buttons) in {frozenset(actions[index].buttons) for index in candidates}:
        candidates = (*candidates, _BASELINE)
    return tuple(index for index in candidates if legal[index] and _playable_branch_action(actions[index]))


def _evasion_alternatives(chosen, legal, actions, emitted):
    from neural_policy import _EVADE_LEFT, _EVADE_RIGHT

    selected = actions[chosen]
    if not legal[chosen] or emitted != selected or not _playable_branch_action(selected):
        return ()
    return tuple(index for index in (_EVADE_LEFT, _EVADE_RIGHT)
                 if legal[index] and frozenset(actions[index].buttons) != frozenset(selected.buttons))


def _matching_tick_prefix(first: dict, second: dict) -> bool:
    first_ticks, second_ticks = first["guest_ticks_us"], second["guest_ticks_us"]
    return min(len(first_ticks), len(second_ticks)) > 1 and all(
        abs(left - right) <= _POLICY_CLOCK_TOLERANCE_US for left, right in zip(first_ticks, second_ticks)
    )


def _matching_round_frame_prefix(first: dict, second: dict) -> bool:
    first_ticks, second_ticks = first["guest_ticks_us"], second["guest_ticks_us"]
    first_frames, second_frames = first["guest_vblanks"], second["guest_vblanks"]
    common = min(len(first_ticks), len(second_ticks))
    return (
        common > 1 and len(first_frames) == len(first_ticks) and len(second_frames) == len(second_ticks)
        and first_frames[:common] == second_frames[:common]
        and all(abs(left - right) <= _ROUND_CLOCK_TOLERANCE_US for left, right in zip(first_ticks, second_ticks))
    )


def _matching_policy_timing(first: dict, second: dict, horizon_us: int) -> bool:
    return (
        min(first["elapsed_us"], second["elapsed_us"]) >= horizon_us - _POLICY_CLOCK_TOLERANCE_US
        and max(first["elapsed_us"], second["elapsed_us"]) <= horizon_us + _PSP_FRAME_US
        and len(first["guest_ticks_us"]) == len(second["guest_ticks_us"])
        and _matching_tick_prefix(first, second)
    )


def _verified_policy_outcome(arm: dict) -> bool:
    return arm["initial_action_verified"] and (
        (arm["status"] == "stage_advanced" and arm["native_winner"] == 0)
        or (arm["status"] == "survival_result" and arm["native_winner"] in (0, 1))
    )


def _policy_outcome_evidence(arm: dict) -> dict:
    return {
        "native_winner": arm["native_winner"], "source": arm["status"], "ending_hp": arm["hp_end"][0],
        "ending_hp_source": arm["ending_hp_source"], "elapsed_us": arm["elapsed_us"],
    }


def _record_policy_guard_round(
    client, snapshot_name, initial, start_us, decision, options, *, scratch, horizon_us,
    fork_index, checkpoint_version, source_sha256, checkpoint_sha256, output, policy_start, guard_hold_us=None,
):
    from neural_policy import _GUARD, _NATIVE_GUARD_POSE, _NATIVE_GUARD_STATES

    _, _, _, chosen, actions = decision
    controller, active_from = policy_start
    arms = {}
    for label, action_id in (("chosen", chosen), ("guard", _GUARD)):
        action = actions[action_id]
        outcome = _replay_policy_arm(
            client, scratch, start_us, initial, options, controller=controller, active_from=active_from,
            original_decision=decision, action_id=action_id, horizon_us=horizon_us, round_outcome=True,
            verify_guard=action_id == _GUARD, guard_hold_us=guard_hold_us,
        )
        arms[label] = {"action_id": action_id, "action": action.name, "buttons": action.buttons, **outcome}
    original, guard = arms["chosen"], arms["guard"]
    guard_pose_verified = not _NATIVE_GUARD_STATES.isdisjoint(guard["native_initial_actions"])
    matched = _matching_round_frame_prefix(original, guard)
    outcomes_verified = _verified_policy_outcome(original) and _verified_policy_outcome(guard)
    hold_evidence = {}
    if guard_hold_us is not None:
        guard_pose_verified = _NATIVE_GUARD_POSE in guard["native_initial_actions"]
        hold_verified = all(arm["hold_boundary_elapsed_us"] is not None for arm in arms.values())
        hold_evidence = {
            "guard_hold_us": guard_hold_us, "guard_hold_verified": hold_verified and guard_pose_verified,
            "guard_contact_verified": guard["confirmed_guard_contact"],
        }
        outcomes_verified = outcomes_verified and hold_verified
    with scratch.open("rb") as stream:
        fork_sha256 = file_digest(stream, "sha256").hexdigest()
    line = json.dumps({
        "event": "guard_round_comparison", "snapshot": snapshot_name, "fork_index": fork_index,
        "source_sha256": source_sha256, "fork_sha256": fork_sha256, "checkpoint_sha256": checkpoint_sha256,
        "version": checkpoint_version, "guest_us": start_us, "stage": initial.stage + 1,
        "enemy": initial.fighters[1].character, "enemy_action": initial.fighters[1].action_id,
        "enemy_ticks": initial.fighters[1].action_ticks, "distance": initial.distance,
        "continuation": "policy_round", "horizon_us": horizon_us, "guard_pose_verified": guard_pose_verified,
        "matched_timing": matched, "outcomes_verified": outcomes_verified,
        "usable": guard_pose_verified and matched and outcomes_verified, **hold_evidence, "arms": arms,
    }, allow_nan=False)
    print(line, flush=True)
    print(line, file=output, flush=True)


def _record_quake_defer(
    client, snapshot_name, initial, start_us, decision, options, *, scratch, horizon_us,
    fork_index, checkpoint_version, source_sha256, checkpoint_sha256, output, policy_start, round_outcome=False,
):
    from neural_policy import _QUAKE_ACTION_ID

    _, _, _, chosen, actions = decision
    action = actions[chosen]
    controller, active_from = policy_start
    arms = {}
    for pulse in ("quake", "defer"):
        outcome = _replay_policy_arm(
            client, scratch, start_us, initial, options, controller=controller, active_from=active_from,
            original_decision=decision, action_id=chosen, horizon_us=horizon_us, round_outcome=round_outcome,
            initial_pulse=pulse,
        )
        lost, dealt = outcome["hp_lost"]
        arms[pulse] = {"buttons": action.buttons if pulse == "quake" else (), **outcome, "net_hp": dealt - lost}
    quake, defer = arms["quake"], arms["defer"]
    pulse_verified = (
        quake["initial_action_verified"] and defer["initial_action_verified"]
        and quake["pulse_end_action"] == _QUAKE_ACTION_ID
        and defer["pulse_end_action"] is not None and defer["pulse_end_action"] != _QUAKE_ACTION_ID
    )
    matched = _matching_round_frame_prefix(quake, defer)
    if round_outcome:
        outcomes_verified = _verified_policy_outcome(quake) and _verified_policy_outcome(defer)
    else:
        matched = matched and len(quake["guest_ticks_us"]) == len(defer["guest_ticks_us"])
        outcomes_verified = all(
            arm["status"] == "complete" and abs(arm["elapsed_us"] - horizon_us) <= _ROUND_CLOCK_TOLERANCE_US
            for arm in arms.values()
        )
    with scratch.open("rb") as stream:
        fork_sha256 = file_digest(stream, "sha256").hexdigest()
    line = json.dumps({
        "event": "quake_defer_comparison", "snapshot": snapshot_name, "fork_index": fork_index,
        "source_sha256": source_sha256, "fork_sha256": fork_sha256, "checkpoint_sha256": checkpoint_sha256,
        "version": checkpoint_version, "guest_us": start_us, "stage": initial.stage + 1,
        "enemy": initial.fighters[1].character, "enemy_action": initial.fighters[1].action_id,
        "enemy_ticks": initial.fighters[1].action_ticks, "distance": initial.distance,
        "selected": action.name, "selected_action_id": chosen, "pulse_us": round(action.duration * 1_000_000),
        "continuation": "policy_round" if round_outcome else "policy", "horizon_us": horizon_us,
        "pulse_verified": pulse_verified, "matched_timing": matched, "usable": pulse_verified and matched and outcomes_verified,
        "arms": arms,
    }, allow_nan=False)
    print(line, flush=True)
    print(line, file=output, flush=True)


def _record_policy_alternatives(
    client, snapshot_name, initial, start_us, decision, options, *, scratch, horizon_us,
    fork_index, checkpoint_version, source_sha256, checkpoint_sha256, output, alternatives, policy_start=None,
    round_outcome=False, evasion=False,
):
    from neural_policy import _EVADE_LEFT, _EVADE_RIGHT, _MACROS, _QUAKE_ACTION_ID

    sequence, legal, bias, chosen, actions = decision
    action_ids = (chosen, *alternatives)
    holds = tuple(round(actions[index].duration * 1_000_000) for index in action_ids)
    continuation = "policy_round" if round_outcome else "policy" if policy_start is not None else "fixed_gust"
    arms = {}
    for action_id, hold_us in zip(action_ids, holds):
        action = actions[action_id]
        native_opening = set()

        def observe(sample):
            if sample["us"] <= _BRANCH_COUNTER_US:
                native_opening.add(sample["fighters"][0]["action_id"])

        if policy_start is None:
            outcome = _replay_defense_arm(
                client, scratch, start_us, initial, action.buttons, hold_us, horizon_us, options, observe,
                shared_holds=holds,
            )
        else:
            controller, active_from = policy_start
            outcome = _replay_policy_arm(
                client, scratch, start_us, initial, options, controller=controller, active_from=active_from,
                original_decision=decision, action_id=action_id, horizon_us=horizon_us, round_outcome=round_outcome,
                verify_dodge=evasion and action_id in (_EVADE_LEFT, _EVADE_RIGHT),
            )
        lost, dealt = outcome["hp_lost"]
        arms[action_id] = {
            "action_id": action_id, "action": action.name, "buttons": action.buttons, "hold_us": hold_us,
            "native_initial_actions": sorted(native_opening), **outcome, "net_hp": dealt - lost,
        }
    observed = arms[chosen]
    branch = "evasion" if evasion else "attack"
    with scratch.open("rb") as stream:
        fork_sha256 = file_digest(stream, "sha256").hexdigest()
    print(json.dumps({
        "event": "policy_branch_result", "branch": branch, "snapshot": snapshot_name, "fork_index": fork_index,
        "source_sha256": source_sha256, "fork_sha256": fork_sha256, "guest_us": start_us,
        "stage": initial.stage + 1, "enemy": initial.fighters[1].character,
        "enemy_action": initial.fighters[1].action_id, "distance": initial.distance,
        "selected": observed["action"], "horizon_us": horizon_us, "continuation": continuation,
        "common_counter_buttons": _BRANCH_COUNTER if policy_start is None else None,
        "common_counter_us": _BRANCH_COUNTER_US if policy_start is None else None, "arms": list(arms.values()),
    }, allow_nan=False), flush=True)
    if not evasion and _QUAKE_ACTION_ID not in observed["native_initial_actions"]:
        return
    if round_outcome:
        if not _verified_policy_outcome(observed):
            return
        comparable = (
            arms[index] for index in alternatives
            if _verified_policy_outcome(arms[index]) and _matching_round_frame_prefix(arms[index], observed)
            and (not evasion or arms[index]["native_dodge"])
        )
        alternative = max(comparable, key=lambda arm: (arm["native_winner"] == 0, arm["hp_end"][0]), default=None)
        if alternative is None:
            return
        observed_won = observed["native_winner"] == 0
        alternative_won = alternative["native_winner"] == 0
        margin = alternative["hp_end"][0] - observed["hp_end"][0]
        if not (observed_won or alternative_won) or (observed_won and alternative_won and abs(margin) < 500):
            return
        alternative_better = alternative_won if observed_won != alternative_won else margin > 0
        evidence = {
            "observed_won": observed_won, "alternative_won": alternative_won,
            "observed_result": _policy_outcome_evidence(observed), "alternative_result": _policy_outcome_evidence(alternative),
            **({"alternative_native_dodge": True} if evasion else {}),
        }
    else:
        if observed["status"] != "complete":
            return
        comparable = (
            arms[index] for index in alternatives if arms[index]["status"] == "complete"
            and (policy_start is None or _matching_policy_timing(arms[index], observed, horizon_us))
        )
        alternative = max(comparable, key=lambda arm: arm["net_hp"], default=None)
        if alternative is None:
            return
        margin = alternative["net_hp"] - observed["net_hp"]
        if abs(margin) < 300 or max(alternative["net_hp"], observed["net_hp"]) < 0:
            return
        alternative_better = margin > 0
        evidence = {"effective_horizon_us": observed["elapsed_us"]} if policy_start is not None else {}
    preferred = alternative["action_id"] if alternative_better else chosen
    rejected = chosen if alternative_better else alternative["action_id"]
    print(json.dumps({
        "event": "policy_branch_comparison", "branch": branch, "continuation": continuation,
        "checkpoint_sha256": checkpoint_sha256,
        "source_sha256": source_sha256, "fork_sha256": fork_sha256,
        "enemy": initial.fighters[1].character, "version": checkpoint_version,
        "ids": [frame.ids for frame in sequence], "features": [frame.features for frame in sequence],
        "legal": legal, "bias": bias if bias is not None else (0.0,) * len(_MACROS),
        "observed": chosen, "chosen": rejected, "preferred": preferred, "margin_hp": abs(margin),
        **evidence,
    }, allow_nan=False), file=output, flush=True)


def _compare_defense_branches(
    client: PPSSPPClient, snapshot: Path, factory: Callable[[PPSSPPClient], FighterController],
    options: BoutOptions, *, scratch: Path, horizon_us: int, fork_index: int,
    distance_band: tuple[float, float], trace, enemy_action: int | None = None,
    enemy_ticks: tuple[int, int] = (0, 24),
) -> None:
    previous = None
    was_eligible = False
    windows = 0
    rejected_windows = 0
    captured = None
    reader = GameStateReader(client) if not options.exact else None
    trigger = {"distance_band": distance_band, "trigger": "approach"}
    if enemy_action is not None:
        trigger.update(trigger="enemy_animation", enemy_action=enemy_action, enemy_ticks=enemy_ticks)

    def matches_fight(battle: BattleState | None) -> bool:
        if battle is None or not battle.active or not battle.survival or battle.survival_phase != 7:
            return False
        own, enemy = battle.fighters
        distance = battle.distance
        if own.action_id != 2 or distance is None or not distance_band[0] <= distance <= distance_band[1]:
            return False
        return enemy_action is None or (
            enemy.action_id == enemy_action and enemy.action_ticks is not None
            and enemy_ticks[0] <= enemy.action_ticks <= enemy_ticks[1]
        )

    def stop_at_trigger(now: int, battle: BattleState) -> bool:
        nonlocal previous, was_eligible, windows, rejected_windows, captured
        own, enemy = battle.fighters
        before = previous
        previous = now, enemy.position, enemy.action_ticks
        distance = battle.distance
        closing_speed = 0.0
        if before is not None and before[1] is not None and distance is not None and 0 < now - before[0] <= 220_000:
            prior_distance = hypot(own.position[0] - before[1][0], own.position[1] - before[1][1])
            closing_speed = (prior_distance - distance) * 1_000_000 / (now - before[0])
        eligible = matches_fight(battle) and (enemy_action is not None or (
            distance is not None and closing_speed >= 0.85
            and distance - 0.65 <= closing_speed * 0.42
        ))
        restarted = (
            enemy_action is not None and before is not None and before[2] is not None
            and enemy.action_ticks is not None and enemy.action_ticks < before[2]
        )
        new_window = eligible and (not was_eligible or restarted)
        was_eligible = eligible
        if not new_window:
            return False
        if windows < fork_index - 1:
            windows += 1
            return False
        armed_at, armed = now, battle
        if reader is not None:
            armed_at = _request_cpu_transition(client, stepping=True)
            armed = reader.sample(native_survival=True)
            if (
                armed is None or not matches_fight(armed) or armed.stage != battle.stage
                or armed.fighters[0].hp < own.hp
                or (enemy_action is not None and armed.fighters[1].action_ticks < enemy.action_ticks)
            ):
                rejected_windows += 1
                _request_cpu_transition(client, stepping=False)
                return False
        windows += 1
        client.neutral()
        client.request("game.state.save", path=scratch.as_posix(), wait=True, _timeout=18)
        if _status(client) != (armed_at, True) or not scratch.is_file() or scratch.stat().st_size == 0:
            raise PPSSPPError("Diagnostic fork was not saved at the paused decision point")
        captured = armed_at, armed, now, distance, closing_speed, enemy.action_ticks
        return True

    def write_prefix_sample(sample):
        print(json.dumps({"event": "defense_prefix_sample", "snapshot": snapshot.name, **sample}), file=trace, flush=True)

    prefix = run_bout(
        client, snapshot, factory, options, stop_before_input=stop_at_trigger,
        on_sample=write_prefix_sample if trace is not None else None,
    )
    if captured is None:
        print(json.dumps({
            "event": "defense_fork_missing", "snapshot": snapshot.name, "fork_index": fork_index,
            **trigger, "matching_windows": windows, "prefix_source": prefix["source"],
            "pause_rejections": rejected_windows, "prefix_game_seconds": prefix["game_seconds"],
            "prefix_wall_seconds": prefix["wall_seconds"], "prefix_samples": prefix["samples"],
            "prefix_observed_phases": prefix["observed_phases"],
        }), flush=True)
        return
    start_us, initial, detected_at, detected_distance, closing_speed, detected_ticks = captured
    with scratch.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    common = {"snapshot": snapshot.name, "fork_index": fork_index, "fork_sha256": digest}
    print(json.dumps({
        "event": "defense_fork", **common, "guest_us": start_us, "stage": initial.stage + 1,
        "enemy": initial.fighters[1].character, "distance": initial.distance,
        **trigger, "detected_distance": detected_distance, "detected_enemy_ticks": detected_ticks,
        "pause_delay_us": start_us - detected_at, "pause_rejections": rejected_windows,
        "closing_speed": closing_speed, "fighters": _fighter_samples(initial), "horizon_us": horizon_us,
        "common_counter_buttons": _BRANCH_COUNTER, "common_counter_us": _BRANCH_COUNTER_US,
    }), flush=True)
    for arm, buttons, hold_us in _BRANCH_ARMS:
        def write_sample(sample):
            print(json.dumps({"event": "defense_branch_sample", **common, "arm": arm, **sample}), file=trace)

        outcome = _replay_defense_arm(
            client, scratch, start_us, initial, buttons, hold_us, horizon_us,
            options, write_sample if trace is not None else None,
        )
        print(json.dumps({
            "event": "defense_branch", **common, "arm": arm, "initial_buttons": buttons,
            "initial_hold_us": hold_us, **outcome,
        }), flush=True)


def _connect(port: int, process: subprocess.Popen) -> PPSSPPClient:
    deadline = time.monotonic() + 24.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise PPSSPPError(f"Benchmark emulator exited with status {process.returncode}")
        try:
            client = PPSSPPClient(port, timeout=1.5)
        except PPSSPPError:
            time.sleep(0.15)
            continue
        try:
            if client.version()["pid"] != process.pid:
                raise RuntimeError("Benchmark debugger port belongs to another process")
            if client.status()["game"] is not None:
                return client
        except PPSSPPError:
            # The debugger can accept a socket before the game answers requests.
            pass
        except BaseException:
            client.close()
            raise
        client.close()
        time.sleep(0.15)
    raise PPSSPPError("Benchmark emulator debugger did not start")


def _save_next_opening(client: PPSSPPClient, stage: int, directory: Path, label: str, scratch: Path) -> dict:
    _request_cpu_transition(client, stepping=False)
    reader = GameStateReader(client)
    deadline = time.monotonic() + 15.0

    def has_opener(battle):
        return (
            battle is not None and battle.stage == stage and battle.survival_phase in (4, 5, 6, 7)
            and battle.fighters[1].hp == battle.fighters[1].max_hp
        )

    while time.monotonic() < deadline:
        battle = reader.sample(native_survival=True)
        if has_opener(battle):
            _request_cpu_transition(client, stepping=True)
            armed = reader.sample(native_survival=True)
            if not has_opener(armed):
                _request_cpu_transition(client, stepping=False)
                continue
            if (armed.fighters[0].character, reader.support_character(0)) != _TEAM:
                raise ValueError("Unexpected team in naturally advanced Survival stage")
            enemy = armed.fighters[1].character
            assist = reader.support_character(1)
            path = directory / f"{label}-next{stage + 1:02d}-enemy{enemy:02d}-assist{assist or 0:02d}.ppst"
            temporary = scratch / path.name
            try:
                # Stage the save beside the isolated emulator before publishing it.
                client.request("game.state.save", path=temporary.as_posix(), wait=True, _timeout=18)
            except PPSSPPError:
                _request_cpu_transition(client, stepping=False)
                client.request("game.state.save", path=temporary.as_posix(), wait=True, _timeout=18)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise OSError(f"PPSSPP did not write {temporary}")
            with temporary.open("rb") as source, path.open("xb") as target:
                try:
                    shutil.copyfileobj(source, target)
                except OSError:
                    target.close()
                    path.unlink(missing_ok=True)
                    raise
            return {"next_snapshot": str(path), "stage": stage + 1, "enemy": enemy, "phase": armed.survival_phase}
        time.sleep(0.015)
    return {"next_snapshot": None, "stage": stage + 1, "reason": "opener unavailable"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path, nargs="+")
    parser.add_argument("--policy", action="append", choices=_POLICIES)
    parser.add_argument("--model", type=Path, default=PROJECT_DIR / "data" / "survival-gru.pt")
    parser.add_argument("--train-output", type=Path, help="Run local PPO and write a new checkpoint here")
    parser.add_argument("--epochs", type=int, help="Number of shuffled passes over the training openers (default 1)")
    parser.add_argument("--train-temperature", type=float, help="Sampling temperature for local PPO (default 0.9)")
    parser.add_argument("--idle-positioning", action="store_true", default=None,
                        help="Train a checkpoint with optional neural positioning choices while the teacher is idle")
    parser.add_argument("--carry-health-weight", type=float, help="Local PPO weight for HP remaining after a native win")
    parser.add_argument("--carry-deficit-weight", type=float,
                        help="Local PPO penalty weight for confirmed HP lost below estimated full recovery")
    parser.add_argument("--quake-repeat-penalty", type=float, help="Local PPO penalty for consecutive far quake casts")
    parser.add_argument("--whiff-penalty", type=float, help="Local PPO penalty for a confirmed completed gust/quake whiff")
    parser.add_argument("--blocked-attack-penalty", type=float, help="Local PPO penalty for a confirmed opponent block")
    parser.add_argument("--defense-bonus", type=float, help="Local PPO bonus for verified guards and dodges")
    parser.add_argument("--guard-bonus", type=float, help="Override the local PPO bonus for verified guards")
    parser.add_argument("--failed-guard-penalty", type=float, help="Local PPO penalty for a guard pose interrupted by a hit")
    parser.add_argument("--damage-taken-penalty", type=float, help="Extra fraction of the base local PPO incoming hit cost")
    parser.add_argument("--guard-exploration-bias", type=float,
                        help="Local PPO guard sampling bias in existing defensive windows")
    parser.add_argument("--tempo-reward", action="store_true", help="Reward active tempo and attack after a verified guard")
    branch_mode = parser.add_mutually_exclusive_group()
    branch_mode.add_argument("--branch-defense", action="store_true", help="Compare defense inputs from a paused fight state")
    branch_mode.add_argument("--branch-attack", action="store_true", help="Compare a selected far quake against legal alternate inputs")
    branch_mode.add_argument("--branch-evasion", action="store_true",
                             help="Compare legal sidesteps with the frozen policy's chosen input through the end of the round")
    parser.add_argument("--branch-decisions", type=Path,
                        help="Write verified action preferences from actual frozen GRU decisions")
    parser.add_argument("--branch-fork-count", type=int, default=1,
                        help="Number of policy decisions to compare per verified opener")
    parser.add_argument("--branch-live-prefix", action="store_true", help="Find the fork in continuous play before exact branch replay")
    parser.add_argument("--branch-policy-continuation", action="store_true",
                        help="After the first attack choice, replay each arm with the same frozen GRU policy")
    parser.add_argument("--branch-defer-quake", action="store_true",
                        help="Compare an emitted quake against neutral input for the same pulse before frozen continuation")
    parser.add_argument("--branch-round-outcome", action="store_true",
                        help="Compare policy continuations through the original fight's native result")
    parser.add_argument("--branch-guard-hold-ms", type=int,
                        help="Hold the counterfactual guard for this many guest milliseconds in a defense round comparison")
    parser.add_argument("--branch-fork-index", type=int, help="Select the Nth matching window in each opener (default 1)")
    parser.add_argument("--branch-distance", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Precommit the raw fight distance band (defense 0.65–3.1, attack 1.65–3.1 by default)")
    parser.add_argument("--branch-enemy-action", type=int, help="Fork on this observed enemy animation instead of closing speed")
    parser.add_argument("--branch-enemy-ticks", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Inclusive elapsed animation tick band (default 0–24 with --branch-enemy-action)")
    parser.add_argument("--branch-ms", type=int, help="Guest-time limit per branch (default 1600, or 100000 for round outcomes)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--aggression", type=float, default=0.0)
    parser.add_argument("--gru-teacher", choices=TEACHER_STYLES, action="append",
                        help="Stock-input GRU baseline. Repeat to compare frozen baselines.")
    parser.add_argument("--gru-temperature", type=float, help="Sample frozen GRU actions with the supplied seed")
    parser.add_argument("--native-assist", action="store_true",
                        help="Expose native support cooldown without changing the baseline style")
    parser.add_argument("--teacher-timing-scale", action="append", type=float,
                        help="Compare stock-input pulse and recovery times for these scales")
    parser.add_argument("--speed", action="append", type=int,
                        help="Emulation percentage (repeat for matched comparisons; default 150; 0 unthrottled)")
    parser.add_argument("--tick-ms", type=int, default=60)
    parser.add_argument("--game-limit", type=float, default=150)
    parser.add_argument("--wall-limit", type=float, default=340)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--port", type=int, default=49920)
    parser.add_argument("--exe", type=Path, help="Use an isolated compatible PPSSPP build for this benchmark")
    parser.add_argument("--trace", type=Path, help="Write active fight samples to a new JSONL file")
    parser.add_argument("--save-next", type=Path, help="Save a naturally advanced next opener in this directory")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--follow-next", action="store_true",
                       help="Play one more native stage on the same live route after a verified win")
    route.add_argument("--follow-stages", type=int, metavar="N",
                       help="Play up to N consecutive native fights, including the restored opener (1–30)")
    parser.add_argument("--save-route-openers", type=Path, metavar="DIRECTORY",
                        help="Save verified setup snapshots for the successor fights played on a native route")
    args = parser.parse_args()
    training_output = args.train_output.resolve() if args.train_output else None
    branching = args.branch_defense or args.branch_attack or args.branch_evasion
    if args.follow_stages is not None and not 1 <= args.follow_stages <= 30:
        parser.error("--follow-stages must be between 1 and 30")
    track_route = args.follow_next or args.follow_stages is not None
    route_fights = 2 if args.follow_next else (args.follow_stages or 1)
    route_directory = args.save_route_openers.resolve() if args.save_route_openers else None
    if route_directory is not None and route_fights < 2:
        parser.error("--save-route-openers requires --follow-next or --follow-stages of at least 2")
    if route_directory is not None and route_directory.exists() and not route_directory.is_dir():
        parser.error("--save-route-openers must be a directory")
    if track_route and (training_output is not None or branching or args.save_next is not None):
        option = "--follow-next" if args.follow_next else "--follow-stages"
        parser.error(f"{option} requires a frozen benchmark without forks or --save-next")
    epochs = args.epochs if args.epochs is not None else 1
    train_temperature = args.train_temperature if args.train_temperature is not None else 0.9
    quake_penalty = args.quake_repeat_penalty if args.quake_repeat_penalty is not None else 0.0
    reward_options = {
        name: getattr(args, name) for name in (
            "whiff_penalty", "blocked_attack_penalty", "defense_bonus", "guard_bonus", "failed_guard_penalty",
            "damage_taken_penalty", "carry_health_weight", "carry_deficit_weight", "guard_exploration_bias",
        )
        if getattr(args, name) is not None
    }
    if args.tempo_reward:
        reward_options["tempo_reward"] = True
    branch_index = args.branch_fork_index if args.branch_fork_index is not None else 1
    branch_ms = args.branch_ms if args.branch_ms is not None else 100_000 if args.branch_round_outcome else 1600
    max_branch_ms = 180_000 if args.branch_round_outcome else 5000
    branch_min = _FAR_QUAKE_RAW_DISTANCE if args.branch_attack and not args.branch_defer_quake else 0.65
    branch_distance = tuple(args.branch_distance) if args.branch_distance is not None else (branch_min, 3.1)
    enemy_ticks = tuple(args.branch_enemy_ticks) if args.branch_enemy_ticks is not None else (0, 24)
    speeds = args.speed or [100 if training_output is not None or branching else 150]
    if not 20 <= args.tick_ms <= 250 or any(not 0 <= speed <= 1000 for speed in speeds):
        parser.error("--tick-ms must be 20–250 and --speed must be 0–1000")
    if len(speeds) > 1 and args.exact:
        parser.error("Speed comparisons require continuously running emulation")
    if not 0 < args.game_limit <= 600 or not 0 < args.wall_limit <= 1800:
        parser.error("--game-limit and --wall-limit must be positive and bounded")
    default_style = "gru" if training_output is not None or args.branch_attack or args.branch_policy_continuation else (
        "zoning_assist" if branching else "baseline"
    )
    styles = args.policy or [default_style]
    gru_teachers = args.gru_teacher or (["zoning_assist"] if training_output is not None else [None])
    if args.branch_policy_continuation and (
        not (args.branch_attack or ((args.branch_defense or args.branch_evasion) and args.branch_round_outcome))
        or args.branch_decisions is None or styles != ["gru"]
        or args.gru_temperature is not None or training_output is not None
    ):
        parser.error("--branch-policy-continuation requires --branch-attack or a defensive branch with --branch-round-outcome, "
                     "plus --branch-decisions and one frozen GRU without --gru-temperature")
    if args.branch_round_outcome and not args.branch_policy_continuation:
        parser.error("--branch-round-outcome requires --branch-policy-continuation")
    if args.branch_evasion and not args.branch_round_outcome:
        parser.error("--branch-evasion requires --branch-policy-continuation and --branch-round-outcome")
    guard_hold_us = None
    if args.branch_guard_hold_ms is not None:
        if not (args.branch_defense and args.branch_policy_continuation and args.branch_round_outcome):
            parser.error("--branch-guard-hold-ms requires --branch-defense, --branch-policy-continuation and --branch-round-outcome")
        if not 0 < args.branch_guard_hold_ms < branch_ms:
            parser.error("--branch-guard-hold-ms must be positive and shorter than the branch horizon")
        guard_hold_us = args.branch_guard_hold_ms * 1000
    if args.branch_defer_quake and not (args.branch_attack and args.branch_policy_continuation):
        parser.error("--branch-defer-quake requires --branch-attack and --branch-policy-continuation")
    if training_output is not None:
        if training_output.exists():
            parser.error("--train-output must be a new file separate from --model")
        if epochs < 1 or not 0.25 <= train_temperature <= 3.0 or not 0.0 <= quake_penalty <= 1.0:
            parser.error("Training requires positive epochs, temperature from 0.25 to 3.0 and quake penalty from 0 to 1")
        if any(not isfinite(value) or value < 0 for value in reward_options.values()):
            parser.error("Training reward amounts must be finite and nonnegative")
        if args.carry_health_weight is not None and args.carry_health_weight > 1.0:
            parser.error("--carry-health-weight must be between 0 and 1")
        if (styles != ["gru"] or len(gru_teachers) != 1 or len(speeds) != 1
                or args.gru_temperature is not None or args.teacher_timing_scale or args.save_next):
            parser.error("Training requires one GRU arm, one teacher and one speed without frozen comparison options")
    elif reward_options or any(value is not None for value in (
        args.epochs, args.train_temperature, args.quake_repeat_penalty, args.idle_positioning,
    )):
        parser.error("Curriculum and training reward options require --train-output")
    if branching:
        if training_output is not None or len(styles) != 1 or len(gru_teachers) != 1 or len(speeds) != 1:
            parser.error("Branching requires a single frozen prefix policy and speed")
        if args.teacher_timing_scale or args.save_next:
            parser.error("Do not combine branching with timing comparisons or --save-next")
        if args.exact and args.branch_live_prefix:
            parser.error("Choose an exact or continuous diagnostic prefix")
        if args.branch_attack and args.branch_decisions is None:
            parser.error("--branch-attack requires --branch-decisions")
        if args.branch_decisions is not None and (styles != ["gru"] or args.trace):
            parser.error("--branch-decisions requires one GRU prefix without --trace")
        if not 1 <= args.branch_fork_count <= 10 or (args.branch_fork_count != 1 and args.branch_decisions is None):
            parser.error("--branch-fork-count from 1 to 10 requires --branch-decisions")
        if (branch_index < 1 or not 750 <= branch_ms <= max_branch_ms
                or not 0 < branch_distance[0] < branch_distance[1] or not isfinite(branch_distance[1])):
            parser.error(f"Branch index must be positive, horizon 750–{max_branch_ms} ms and distance endpoints finite and increasing")
        if args.branch_attack and not args.branch_defer_quake and branch_distance[1] < _FAR_QUAKE_RAW_DISTANCE:
            parser.error("Attack branching requires a distance band reaching 1.65 or farther")
        if args.branch_enemy_action is None and args.branch_enemy_ticks is not None and args.branch_decisions is None:
            parser.error("--branch-enemy-ticks requires --branch-enemy-action")
        if not 0 <= enemy_ticks[0] <= enemy_ticks[1] or (
            args.branch_enemy_action is not None and not 0 <= args.branch_enemy_action < 256
        ):
            parser.error("Enemy animation must be 0–255 and the tick band nonnegative and ordered")
    elif args.branch_live_prefix or args.branch_fork_count != 1 or any(value is not None for value in (
        args.branch_decisions,
        args.branch_fork_index, args.branch_ms, args.branch_distance, args.branch_enemy_action, args.branch_enemy_ticks,
    )):
        parser.error("Branch settings require a branch mode")
    policy_arms = [
        (style, teacher)
        for style in styles
        for teacher in (gru_teachers if style == "gru" else [None])
    ]
    scales = args.teacher_timing_scale or [1.0]
    if args.teacher_timing_scale and (
        any(not 0.55 <= scale <= 2.0 for scale in scales)
        or any(style not in TEACHER_STYLES and teacher not in TEACHER_STYLES for style, teacher in policy_arms)
    ):
        parser.error("Timing scales from 0.55 to 2.0 require stock-input teacher policies")
    snapshots = [path.resolve(strict=True) for path in args.snapshots]
    if training_output is not None:
        from encounter_bank import inspect_saved_opening

        identities = set()
        for snapshot in snapshots:
            opening = inspect_saved_opening(snapshot)
            if opening is None:
                parser.error(f"Training snapshot is not a verified Survival opener: {snapshot}")
            identities.add(opening[:3])
        if len(identities) < 2 or len(identities) != len(snapshots):
            parser.error("Training requires at least two distinct stage, opponent and assist combinations")
    next_directory = args.save_next.resolve(strict=True) if args.save_next else None
    if next_directory is not None and not next_directory.is_dir():
        parser.error("--save-next must be a directory")
    options = BoutOptions(args.exact or (branching and not args.branch_live_prefix),
                          args.tick_ms * 1000, args.game_limit, args.wall_limit)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))

    runtime = PROJECT_DIR / ".runtime"
    with tempfile.TemporaryDirectory(prefix="survival-bench-", dir=runtime) as temporary:
        root = Path(temporary)
        exe = root / "IndexPSP-SurvivalBench.exe"
        shutil.copy2(args.exe or runtime / "IndexPSP-Loopback.exe", exe)
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(root / "assets"), str((runtime / "assets").resolve(strict=True))],
            check=True, capture_output=True,
        )
        copied_model = None
        if "gru" in styles:
            copied_model = root / "checkpoint.pt"
            shutil.copy2(args.model, copied_model)
            import torch

            torch.set_num_threads(1)
        load = host_load()
        print(json.dumps({"host_load_percent": load}), flush=True)
        if max(load.values()) >= _HOST_LIMIT:
            raise SystemExit("Benchmark deferred: sampled host load is at least 75%")
        training_policy = None
        if training_output is not None:
            from neural_policy import NeuralPolicy

            training_output.parent.mkdir(parents=True, exist_ok=True)
            with copied_model.open("rb") as source, training_output.open("xb") as target:
                shutil.copyfileobj(source, target)
            training_policy = NeuralPolicy(
                training_output, training=True, device="cpu", seed=args.seed,
                temperature=train_temperature, aggression=args.aggression, partner="tsuchimikado",
                approach_defense=gru_teachers[0] == "zoning_approach",
                **({"idle_positioning": True} if args.idle_positioning else {}),
                **({"quake_repeat_penalty": quake_penalty} if quake_penalty else {}),
                **reward_options,
            )
            if not training_policy.updates:
                raise ValueError("Curriculum training requires a trained starting checkpoint")
            starting_generation = training_policy.updates
            print(json.dumps({
                "mode": "curriculum", "epochs": epochs, "openers": len(snapshots),
                "checkpoint": str(training_output), "starting_generation": starting_generation,
                "training_temperature": train_temperature, "quake_repeat_penalty": quake_penalty,
                **reward_options,
                "guard_bonus": training_policy.guard_bonus,
                "failed_guard_penalty": training_policy.failed_guard_penalty,
                "damage_taken_penalty": training_policy.damage_taken_penalty,
                "guard_exploration_bias": training_policy.guard_exploration_bias,
                "carry_health_weight": training_policy.carry_health_weight,
                "carry_deficit_weight": training_policy.carry_deficit_weight,
                "idle_positioning": args.idle_positioning or getattr(training_policy, "idle_positioning", False),
            }), flush=True)
        process = launch(
            exe, PACKAGE_DIR / "game.iso", root / "profile",
            nickname="SurvivalBench", debugger_port=args.port, network=False,
        )
        try:
            with ExitStack() as resources:
                client = resources.enter_context(_connect(args.port, process))
                trace = resources.enter_context(args.trace.open("x", encoding="utf-8")) if args.trace else None
                if branching:
                    percent = speeds[0]
                    speed = {"fastForward": True} if percent == 0 else {"fastForward": False, "percent": percent}
                    client.request("game.speed.set", **speed)
                    style, teacher = policy_arms[0]
                    factory = controller_factory(
                        style, copied_model, args.seed, args.aggression, teacher, args.gru_temperature,
                        native_assist=args.native_assist,
                    )
                    print(json.dumps({
                        "event": "quake_defer_diagnostic" if args.branch_defer_quake else
                        "attack_diagnostic" if args.branch_attack else
                        "evasion_round_diagnostic" if args.branch_evasion else
                        "guard_round_diagnostic" if args.branch_round_outcome else "defense_diagnostic",
                        "prefix_policy": style, "gru_teacher": teacher,
                        "prefix_seed": args.seed, "prefix_mode": "exact" if options.exact else "continuous",
                        "prefix_speed_percent": percent, "tick_us": options.tick_us, "pid": process.pid,
                        "native_assist": args.native_assist,
                        **({"guard_hold_us": guard_hold_us} if guard_hold_us is not None else {}),
                        **({"continuation": "policy_round" if args.branch_round_outcome else "policy"}
                           if args.branch_policy_continuation else {}),
                    }), flush=True)
                    branch_output = None
                    if args.branch_decisions is not None:
                        from encounter_bank import inspect_saved_opening

                        if any(inspect_saved_opening(snapshot) is None for snapshot in snapshots):
                            raise ValueError("Policy branches require verified native Survival openers")
                        branch_output = resources.enter_context(args.branch_decisions.open("x", encoding="utf-8"))
                        with copied_model.open("rb") as stream:
                            checkpoint_sha256 = file_digest(stream, "sha256").hexdigest()
                    for index, snapshot in enumerate(snapshots, 1):
                        if branch_output is not None:
                            use_ticks = not args.branch_attack or args.branch_enemy_action is not None or args.branch_enemy_ticks is not None
                            _compare_policy_decisions(
                                client, snapshot, factory, options, scratch=root / f"policy-fork-{index}.ppst",
                                horizon_us=branch_ms * 1000, fork_index=branch_index, fork_count=args.branch_fork_count,
                                distance_band=branch_distance,
                                enemy_action=args.branch_enemy_action, enemy_ticks=enemy_ticks if use_ticks else None,
                                checkpoint_sha256=checkpoint_sha256, output=branch_output, attack=args.branch_attack,
                                policy_continuation=args.branch_policy_continuation, round_outcome=args.branch_round_outcome,
                                defer_quake=args.branch_defer_quake, guard_hold_us=guard_hold_us, evasion=args.branch_evasion,
                            )
                            continue
                        _compare_defense_branches(
                            client, snapshot, factory, options, scratch=root / f"defense-fork-{index}.ppst",
                            horizon_us=branch_ms * 1000, fork_index=branch_index, distance_band=branch_distance,
                            trace=trace, enemy_action=args.branch_enemy_action, enemy_ticks=enemy_ticks,
                        )
                    return
                for epoch, snapshot in _bout_order(snapshots, epochs if training_policy is not None else None, args.seed):
                    for (style, teacher), scale, percent in product(policy_arms, scales, speeds):
                        arm = {"policy": style, "teacher_timing_scale": scale, "speed_percent": percent}
                        if args.native_assist:
                            arm["native_assist"] = True
                        if epoch is not None:
                            arm["epoch"] = epoch
                        if teacher is not None:
                            arm["gru_teacher"] = teacher
                        if len(speeds) > 1 and (percent == 0 or percent > 100):
                            load = host_load()
                            print(json.dumps({"speed_preflight": snapshot.name, **arm, "host_load_percent": load}),
                                  flush=True)
                            if max(load.values()) >= _HOST_LIMIT:
                                print(json.dumps({"snapshot": snapshot.name, **arm, "outcome": "skipped",
                                                  "source": "host_load_guard"}), flush=True)
                                continue
                        speed = {"fastForward": True} if percent == 0 else {"fastForward": False, "percent": percent}
                        rate = client.request("game.speed.set", **speed)
                        arm["limit_fps"] = rate.get("limitFps")
                        factory = controller_factory(
                            style, copied_model, args.seed, args.aggression, teacher, args.gru_temperature, scale,
                            training_policy=training_policy, native_assist=args.native_assist,
                        )
                        route_controller = factory(client) if track_route else None
                        print(json.dumps({"starting": snapshot.name, **arm, "pid": process.pid}), flush=True)
                        def write_sample(sample):
                            print(json.dumps({"snapshot": snapshot.name, **arm, **sample}), file=trace)

                        def write_route_opener(reader, battle):
                            capture = _capture_native_opener(reader, battle, route_directory, args.port, process.pid)
                            print(json.dumps({"snapshot": snapshot.name, **arm, **capture}), flush=True)

                        result = run_bout(
                            client, snapshot, factory, options, on_sample=write_sample if trace else None,
                            train=training_policy is not None, track_route=track_route, controller=route_controller,
                        )
                        print(json.dumps({**arm, **result}), flush=True)
                        previous = result
                        for _ in range(1, route_fights):
                            if (previous["source"] != "stage_advanced" or not previous["native_fight_observed"]
                                    or previous["stage"] >= 30):
                                break
                            if route_controller.neural is not None:
                                route_controller.neural.abort_round()
                            try:
                                next_result = run_bout(
                                    client, snapshot, factory, options, continue_stage=previous["stage"], track_route=True,
                                    on_native_opener=write_route_opener if route_directory is not None else None,
                                    on_sample=write_sample if trace else None, controller=route_controller,
                                )
                            except PPSSPPError as exc:
                                next_result = {"snapshot": snapshot.name, "stage": previous["stage"] + 1,
                                               "route_entry": "native_advance", "outcome": "incomplete",
                                               "source": "next_stage_unverified", "detail": str(exc)}
                            print(json.dumps({**arm, **next_result}), flush=True)
                            previous = next_result
                        if next_directory is not None and result["source"] == "stage_advanced":
                            label = f"{snapshot.stem}-{style}"
                            if style == "gru" and len(gru_teachers) > 1:
                                label += f"-{teacher}"
                            if args.teacher_timing_scale:
                                label += f"-{scale:g}x"
                            if len(speeds) > 1:
                                label += f"-{percent}pct"
                            next_opener = _save_next_opening(
                                client, result["stage"], next_directory, label, root,
                            )
                            print(json.dumps({**arm, **next_opener}), flush=True)
                if training_policy is not None:
                    print(json.dumps({
                        "curriculum_complete": True, "checkpoint": str(training_output), "epochs": epochs,
                        "starting_generation": starting_generation, "final_generation": training_policy.updates,
                        "updates": training_policy.updates - starting_generation,
                    }), flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=8)


if __name__ == "__main__":
    main()
