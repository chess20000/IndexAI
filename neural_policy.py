"""Recurrent residual fighting policy trained only in local Survival."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import tempfile
import time

import torch
from torch import nn
from torch.nn import functional as functional

from combat_timing import CombatTiming
from game_state import BattleState, Fighter
from policy import ATTACK_BUTTONS, InputAction, Observation, normalize_character


_VERSION = 3
_TIMING_OBSERVATION_VERSION = 4
_LEGACY_MACROS = 9
_ACTION_IDS = 256
_ACTION_EMBEDDING = 8
_ACTION_FEATURES = 4 * _ACTION_EMBEDDING
_HISTORY = 6
_MAX_STEPS = 256
_MIN_STEPS = 12
_MIN_INTERVAL = 0.10
_EPOCHS = 3
_BATCH_SIZE = 48
_GAMMA = 0.985
_GAE_LAMBDA = 0.93
_RETURN_STEP_SECONDS = 0.25
_CARRY_HP_FLOOR = 0.53  # Native wins usually restore the other 47% before the next fight.
_CLIP = 0.20
_SUPPORT_COOLDOWN = 4.5
_COMBO_GAP = 0.72
_MIN_HIT_GAP = 0.06
_OFFENSE_WINDOW = 0.52
_NATIVE_DAMAGE_LOCKOUT = 0.10
_FOLLOWUP_GAP = 0.035
_FOLLOWUP_WINDOW = 0.20
_IDLE_POSITIONING_WAIT = 0.10
_IDLE_POSITIONING_GAP = 0.50
_QUAKE_ACTION_ID = 70
_FAR_QUAKE_DISTANCE = 0.60  # Same normalized range as the far quake macro.
_FAR_QUAKE_CHAIN_GAP = 3.0
_NATIVE_ATTACK_ACCEPT_WINDOW = 0.45
_ACCELERATOR_ALTERNATE_ATTACKS = frozenset(range(54, 70)) | {77}
_QUAKE_BUTTONS = frozenset({"down", "triangle"})
_NATIVE_ATTACK_STATES = _ACCELERATOR_ALTERNATE_ATTACKS | {_QUAKE_ACTION_ID}
_GUST_BUTTONS = frozenset({"up", "triangle"})
# Each entry gives the confirmed Accelerator state, a conservative exit tick,
# and the extra observation time for an effect that can outlive the animation.
_WHIFF_MOVES = {_GUST_BUTTONS: (68, 48, 0.16), _QUAKE_BUTTONS: (70, 58, 0.11)}
_BLOODFLOW_BUTTONS = frozenset({"triangle"})
_BLOODFLOW_ACTION_ID = 66
_WHIFF_SAMPLE_GAP = 0.165
_WHIFF_UNTRACKED_ATTACK_WINDOW = 1.45
_WHIFF_ASSIST_WINDOW = 2.5
_WHIFF_HIT_REACTIONS = frozenset({18, 20, 22, 23})
_WHIFF_RECOVERY_STATES = frozenset({2, 3, 4, 5, 8, 11, 13, 14})
# Validated gust and quake effects have not connected in their first few native
# ticks. HP/guard changes in an overlap are still treated as ambiguous.
_WHIFF_OVERLAP_STARTUP_TICKS = 8
_NATIVE_GUARD_POSE = 11
_NATIVE_GUARD_CONTACT = frozenset({13, 14})
_NATIVE_GUARD_STATES = _NATIVE_GUARD_CONTACT | {_NATIVE_GUARD_POSE}
_NATIVE_DODGES = frozenset({5, 8})
_NATIVE_DODGE_FLAG = 0x20000
_GUARD_BUTTONS = frozenset({"cross"})
_DODGE_BUTTONS = frozenset({frozenset({"left", "cross"}), frozenset({"right", "cross"})})
# Start no later than the observed pre-contact phase. To credit an evade,
# observe the same Touma attack advance across its measured contact interval.
_DODGE_THREATS = {(1, 59): (14, 1.10), (1, 61): (15, 1.30)}

_MACROS = (
    InputAction("baseline"),
    InputAction("neural_approach", ("up",), duration=0.16),
    InputAction("neural_retreat", ("down",), duration=0.14),
    InputAction("neural_guard", ("cross",), duration=0.11),
    InputAction("neural_evade_left", ("left", "cross"), duration=0.085),
    InputAction("neural_evade_right", ("right", "cross"), duration=0.085),
    InputAction("neural_light", ("square",), duration=0.075),
    InputAction("neural_heavy", ("triangle",), duration=0.075),
    InputAction("neural_forward_light", ("up", "square"), duration=0.075),
    # https://w.atwiki.jp/toaruindexpsp/pages/20.html
    InputAction("neural_gust", ("up", "triangle"), duration=0.085),
    InputAction("neural_quake", ("down", "triangle"), duration=0.085),
    # https://w.atwiki.jp/toaruindexpsp/pages/25.html
    InputAction("neural_support_l", ("ltrigger",), duration=0.075),
    InputAction("neural_support_r", ("rtrigger",), duration=0.075),
)
(
    _BASELINE, _APPROACH, _RETREAT, _GUARD, _EVADE_LEFT, _EVADE_RIGHT,
    _LIGHT, _HEAVY, _FORWARD_LIGHT, _GUST, _QUAKE, _SUPPORT_L, _SUPPORT_R,
) = range(len(_MACROS))
_PRIOR = (2.4,) + (0.0,) * (_LEGACY_MACROS - 1) + (-0.35, -0.65, -0.95, -0.95)
_EXPANDED_PARAMETERS = ("previous_macro.weight", "actor.weight", "actor.bias")
_PASSTHROUGH = frozenset({
    "neutral", "wait", "ukemi", "support",
    "accel_ukemi", "accel_flight_turn", "accel_throw", "accel_debris",
})
_NEUTRAL = InputAction("neutral")
_BUTTONS = (
    "up", "down", "left", "right", "square", "triangle", "circle", "cross", "ltrigger", "rtrigger",
)
_FEATURE_COUNT = 19 + len(_BUTTONS)
_TIMING_FEATURES = 4
_ASSIST_BUTTONS = frozenset({"ltrigger", "rtrigger"})
_FOLLOWUP_MACROS = frozenset({_BASELINE, _LIGHT, _HEAVY, _FORWARD_LIGHT, _QUAKE, _SUPPORT_L, _SUPPORT_R})
_AGGRESSIVE_FOLLOWUP_MACROS = _FOLLOWUP_MACROS | {_GUST}
_FOLLOWUP_LOCKED = frozenset({"hitstun", "stunned", "down", "knockdown", "knocked_down"})
_OFFENSE_BIAS = (0.0, 0.45, -0.80, 0.0, 0.0, 0.0, 1.6, 0.8, 2.1, 3.0, 2.6, 2.1, 2.0)
_DEFENSIVE_MACROS = frozenset({_GUARD, _EVADE_LEFT, _EVADE_RIGHT})
_GUARD_EXPLORATION_BIAS = 0.75


@dataclass(frozen=True, slots=True)
class NeuralUpdate:
    samples: int
    loss: float | None
    seconds: float
    updates: int
    combo_max: int = 0
    combo_bonus: float = 0.0
    carry_bonus: float = 0.0
    far_quake_casts: int = 0
    repeat_far_quake_casts: int = 0
    quake_penalty: float = 0.0
    whiff_accepted_casts: int = 0
    whiff_resolved_casts: int = 0
    whiffs: int = 0
    whiff_penalty: float = 0.0
    blocked_attacks: int = 0
    blocked_attack_penalty: float = 0.0
    successful_guards: int = 0
    successful_dodges: int = 0
    defense_bonus: float = 0.0
    idle_penalty: float = 0.0
    boosted_guards: int = 0
    attack_boost_bonus: float = 0.0
    terminal_speed_bonus: float = 0.0
    guard_bonus: float = 0.0
    failed_guards: int = 0
    failed_guard_penalty: float = 0.0
    damage_taken_penalty: float = 0.0
    guard_choices_offered: int = 0
    learnable_guard_presses: int = 0
    tracked_guards: int = 0
    accepted_guard_poses: int = 0
    carry_deficit_penalty: float = 0.0


@dataclass(frozen=True, slots=True)
class _Frame:
    ids: tuple[int, int, int, int, int, int, int]
    features: tuple[float, ...]


_Health = tuple[tuple[float, float], tuple[float, float]]


@dataclass(slots=True)
class _Step:
    sequence: tuple[_Frame, ...]
    legal: tuple[bool, ...]
    action: int
    log_prob: float
    value: float
    reward: float = 0.0
    bias: tuple[float, ...] | None = None
    at: float = 0.0
    quake_penalty: float = 0.0
    whiff_penalty: float = 0.0
    blocked_attack_penalty: float = 0.0
    defense_bonus: float = 0.0
    idle_penalty: float = 0.0
    attack_boost_bonus: float = 0.0
    guard_bonus: float = 0.0
    failed_guard_penalty: float = 0.0
    damage_taken_penalty: float = 0.0
    carry_deficit_penalty: float = 0.0


class _QuakeTrainingReward:
    """Deduct reward for successive confirmed long-range quake casts."""

    def __init__(self, penalty: float):
        self.penalty = penalty
        self.far_casts = 0
        self.repeat_casts = 0
        self.total_penalty = 0.0
        self._last_far_at = -math.inf
        self._previous_action: int | None = None
        self._previous_ticks: int | None = None
        self._previous_cooldown: int | None = None
        self._pending_quake: tuple[float, _Step | None] | None = None
        self._alternate_input_at = -math.inf
        self._assist_input_at = -math.inf

    def note_input(self, action: InputAction, previous: InputAction | None, step: _Step | None, now: float) -> None:
        buttons = frozenset(action.buttons)
        if previous is not None and buttons == frozenset(previous.buttons):
            return
        if buttons == _QUAKE_BUTTONS:
            self._pending_quake = now, step
        elif not _ASSIST_BUTTONS.isdisjoint(buttons):
            self._assist_input_at = now
        elif not ATTACK_BUTTONS.isdisjoint(buttons) or action.name in {"accel_throw", "accel_debris"}:
            self._alternate_input_at = now

    def observe(self, fighter: Fighter, distance: float | None, now: float) -> None:
        action, ticks, cooldown = fighter.action_id, fighter.action_ticks, fighter.assist_cooldown
        entered = self._previous_action is not None and (
            action != self._previous_action or (
                ticks is not None and self._previous_ticks is not None and ticks < self._previous_ticks
            )
        )
        assist_started = (
            self._previous_cooldown is not None and cooldown is not None and self._previous_cooldown <= 0 < cooldown
            and self._last_far_at < self._assist_input_at
            and now - self._assist_input_at <= _NATIVE_ATTACK_ACCEPT_WINDOW
        )
        self._previous_action, self._previous_ticks, self._previous_cooldown = action, ticks, cooldown

        if assist_started or (
            entered and action in _ACCELERATOR_ALTERNATE_ATTACKS
            and self._last_far_at < self._alternate_input_at
            and now - self._alternate_input_at <= _NATIVE_ATTACK_ACCEPT_WINDOW
        ):
            self._last_far_at = -math.inf
            self._alternate_input_at = self._assist_input_at = -math.inf

        if entered and action == _QUAKE_ACTION_ID:
            pending, self._pending_quake = self._pending_quake, None
            if distance is None or not _FAR_QUAKE_DISTANCE <= distance <= 1.0:
                self._last_far_at = -math.inf
                return
            self.far_casts += 1
            repeated = now - self._last_far_at <= _FAR_QUAKE_CHAIN_GAP
            self._last_far_at = now
            if repeated:
                self.repeat_casts += 1
                if pending is not None:
                    issued_at, step = pending
                    if step is not None and now - issued_at <= _NATIVE_ATTACK_ACCEPT_WINDOW:
                        step.quake_penalty += self.penalty
                        self.total_penalty += self.penalty


@dataclass(slots=True)
class _WhiffAttempt:
    state: int
    min_exit_tick: int
    watch_seconds: float
    issued_at: float
    step: _Step
    accepted: bool = False
    contact: bool = False
    damage: bool = False
    blocked: bool = False
    recovered_at: float | None = None
    block_only: bool = False


def _confirmed_guard_contact(before: Fighter, after: Fighter) -> bool:
    return (
        before.action_id in _NATIVE_GUARD_STATES
        and after.action_id in _NATIVE_GUARD_CONTACT
        and after.action_ticks is not None and 0 <= after.action_ticks <= 6
        and (before.action_id != after.action_id
             or before.action_ticks is not None and after.action_ticks < before.action_ticks)
        and before.hp == after.hp and after.hp > 0
        and before.combo_received is not None and before.combo_received == after.combo_received
        and after.overdrive_hp - before.overdrive_hp == 25
    )


class _WhiffTrainingReward:
    """Charge only clean, completed Accelerator gust and quake attempts."""

    def __init__(self, penalty: float, blocked_penalty: float):
        self.penalty = penalty
        self.blocked_penalty = blocked_penalty
        self.accepted = 0
        self.resolved = 0
        self.whiffs = 0
        self.blocked_attacks = 0
        self._attempt: _WhiffAttempt | None = None
        self._following: _WhiffAttempt | None = None
        self._previous: tuple[Fighter, Fighter, float] | None = None
        self._obscured_until = -math.inf

    def _discard(self, now: float, watch: float) -> None:
        self._attempt = None
        self._following = None
        self._obscured_until = max(self._obscured_until, now + watch)

    def note_input(self, action: InputAction, previous: InputAction | None, step: _Step | None, now: float) -> None:
        buttons = frozenset(action.buttons)
        if previous is not None and buttons == frozenset(previous.buttons):
            return
        if not _ASSIST_BUTTONS.isdisjoint(buttons):
            self._discard(now, _WHIFF_ASSIST_WINDOW)
            return
        if ATTACK_BUTTONS.isdisjoint(buttons) and action.name not in {"accel_throw", "accel_debris"}:
            return
        move = _WHIFF_MOVES.get(buttons)
        block_only = bool(self.blocked_penalty and buttons == _BLOODFLOW_BUTTONS
                          and action.name in {"accel_bloodflow", "neural_heavy"})
        if block_only:
            move = _BLOODFLOW_ACTION_ID, 0, 0.0
        if self._previous is None:
            return
        own, enemy, _ = self._previous
        prior_recovered = self._attempt is not None and self._attempt.recovered_at is not None
        if (move is None or step is None or (self._attempt is not None and not prior_recovered)
                or self._following is not None or now < self._obscured_until
                or own.action_id != 2 or own.assist_cooldown is None or enemy.hp <= 0):
            self._discard(now, _WHIFF_UNTRACKED_ATTACK_WINDOW)
            return
        candidate = _WhiffAttempt(*move, now, step, block_only=block_only)
        if prior_recovered:
            self._following = candidate
        else:
            self._attempt = candidate

    def observe(self, own: Fighter, enemy: Fighter, observation: Observation, now: float) -> None:
        previous = self._previous
        self._previous = own, enemy, now
        if previous is None:
            return
        before, enemy_before, observed_at = previous

        attempt = self._attempt
        if attempt is None:
            if own.action_id in _ACCELERATOR_ALTERNATE_ATTACKS or own.action_id == _QUAKE_ACTION_ID:
                self._obscured_until = max(self._obscured_until, now + 0.24)
            return
        if (not 0 <= now - observed_at <= _WHIFF_SAMPLE_GAP or own.assist_cooldown is None
                or own.hp < before.hp or own.hit_confirmed_since(before) or own.action_id in _WHIFF_HIT_REACTIONS):
            self._discard(now, attempt.watch_seconds)
            return

        if not attempt.accepted:
            if now - attempt.issued_at > _NATIVE_ATTACK_ACCEPT_WINDOW:
                self._attempt = None
                return
            if own.action_id == 2:
                if enemy.hp < enemy_before.hp:
                    self._discard(now, attempt.watch_seconds)
                return
            if (own.action_id != attempt.state or own.action_ticks is None or not 0 <= own.action_ticks <= 16
                    or before.action_id != 2):
                self._discard(now, _WHIFF_UNTRACKED_ATTACK_WINDOW)
                return
            attempt.accepted = True
            self.accepted += not attempt.block_only

        damage = enemy.hp < enemy_before.hp or observation.hit_confirmed
        contact_guard = _confirmed_guard_contact(enemy_before, enemy)
        guard_pose = observation.opponent_guarding or enemy.action_id in _NATIVE_GUARD_STATES
        if attempt.block_only:
            attempt.damage |= damage
            if own.action_id == attempt.state and contact_guard and not attempt.damage:
                self.blocked_attacks += 1
                attempt.step.blocked_attack_penalty += self.blocked_penalty
                self._discard(now, _WHIFF_UNTRACKED_ATTACK_WINDOW)
            elif own.action_id != attempt.state:
                self._discard(now, _WHIFF_UNTRACKED_ATTACK_WINDOW)
            return
        following = self._following
        if attempt.recovered_at is not None:
            if own.action_id not in _WHIFF_RECOVERY_STATES:
                if (following is None or own.action_id != following.state or own.action_ticks is None
                        or not 0 <= own.action_ticks <= _WHIFF_OVERLAP_STARTUP_TICKS):
                    self._discard(now, attempt.watch_seconds)
                    return
                if not following.accepted:
                    following.accepted = True
                    self.accepted += not following.block_only
                if damage or contact_guard:
                    # The end of one cast and the beginning of another are
                    # both in the observation window. Neither gets a label.
                    self._discard(now, attempt.watch_seconds)
                    return
            elif following is not None and following.accepted:
                self._discard(now, attempt.watch_seconds)
                return
        attempt.damage |= damage
        attempt.blocked |= contact_guard
        attempt.contact |= damage or contact_guard or guard_pose
        if attempt.recovered_at is not None:
            if now - attempt.recovered_at >= attempt.watch_seconds:
                self.resolved += 1
                if attempt.blocked and not attempt.damage:
                    self.blocked_attacks += 1
                    attempt.step.blocked_attack_penalty += self.blocked_penalty
                elif not attempt.contact:
                    self.whiffs += 1
                    attempt.step.whiff_penalty += self.penalty
                self._attempt, self._following = following, None
        elif own.action_id != attempt.state:
            if (own.action_id != 2 or before.action_id != attempt.state or before.action_ticks is None
                    or before.action_ticks < attempt.min_exit_tick):
                self._discard(now, attempt.watch_seconds)
                return
            idle_ticks = max(0, own.action_ticks or 0)
            attempt.recovered_at = max(observed_at, now - idle_ticks / 60.0)
        elif (own.action_ticks is None or before.action_id == attempt.state
                and before.action_ticks is not None and own.action_ticks < before.action_ticks):
            self._discard(now, attempt.watch_seconds)


@dataclass(slots=True)
class _DefenseAttempt:
    issued_at: float
    step: _Step
    guard: bool
    threat: int = 0
    contact_tick: int = 0
    own_position: tuple[float, float, float] | None = None
    enemy_position: tuple[float, float, float] | None = None
    accepted: bool = False
    crossed_at: float | None = None
    moved_sideways: bool = False


class _DefenseTrainingReward:
    """Reward verified blocks and evasions of a measured close-range threat."""

    def __init__(self, bonus: float, *, guard_bonus: float | None = None, failed_guard_penalty: float = 0.0):
        self.bonus = bonus
        self.guard_bonus = bonus if guard_bonus is None else guard_bonus
        self.failed_guard_penalty = failed_guard_penalty
        self.guards = 0
        self.dodges = 0
        self.failed_guards = 0
        self.boosted_guards = 0
        self.guard_choices_offered = 0
        self.learnable_guard_presses = 0
        self.tracked_guards = 0
        self.accepted_guard_poses = 0
        self._attempt: _DefenseAttempt | None = None
        self._previous: tuple[Fighter, Fighter, float] | None = None
        self._threat = 0
        self._last_attack_at = -math.inf
        self._last_assist_at = -math.inf
        self._last_credited = 0

    def note_input(self, action: InputAction, previous: InputAction | None, step: _Step | None,
                   distance: float | None, now: float) -> None:
        buttons = frozenset(action.buttons)
        if previous is not None and buttons == frozenset(previous.buttons):
            return
        if not ATTACK_BUTTONS.isdisjoint(buttons) or not _ASSIST_BUTTONS.isdisjoint(buttons):
            self._attempt = None
            return
        guard = buttons == _GUARD_BUTTONS and action.name not in {"ukemi", "accel_ukemi"}
        if (not guard and buttons not in _DODGE_BUTTONS) or self._previous is None:
            return
        self._attempt = None
        own, enemy, _ = self._previous
        if guard and step is not None:
            self.learnable_guard_presses += 1
        if step is None or own.action_id != 2:
            return
        if guard:
            if own.hp > 0 or (self.failed_guard_penalty and own.overdrive_hp > 0):
                self._attempt = _DefenseAttempt(now, step, guard=True)
                self.tracked_guards += 1
            return
        if own.hp <= 0:
            return
        window = _DODGE_THREATS.get((enemy.character, enemy.action_id))
        if (window is None or distance is None or distance <= 0 or distance > window[1]
                or enemy.action_ticks is None or not 0 <= enemy.action_ticks < window[0] - 2
                or own.position is None or enemy.position is None or self._threat == self._last_credited
                or now - self._last_assist_at <= _WHIFF_ASSIST_WINDOW):
            return
        self._attempt = _DefenseAttempt(
            now, step, guard=False, threat=self._threat, contact_tick=window[0],
            own_position=own.position, enemy_position=enemy.position,
        )

    def observe(self, own: Fighter, enemy: Fighter, now: float,
                guard_multiplier: Callable[[], float] | None = None) -> None:
        previous = self._previous
        self._previous = own, enemy, now
        before, enemy_before, observed_at = previous if previous is not None else (own, enemy, now)
        enemy_entered = (
            previous is None or enemy.action_id != enemy_before.action_id or (
                enemy.action_ticks is not None and enemy_before.action_ticks is not None
                and enemy.action_ticks < enemy_before.action_ticks
            )
        )
        if enemy_entered and 54 <= enemy.action_id < _ACTION_IDS:
            self._threat += 1
            self._last_attack_at = now
        if (enemy_before.assist_cooldown is not None and enemy.assist_cooldown is not None
                and enemy_before.assist_cooldown <= 0 < enemy.assist_cooldown):
            self._last_assist_at = now
        attempt = self._attempt
        if attempt is None:
            return
        if (not 0 <= now - observed_at <= _WHIFF_SAMPLE_GAP or now - attempt.issued_at > 1.0
                or now - self._last_assist_at <= _WHIFF_ASSIST_WINDOW):
            self._attempt = None
            return
        damaged = own.hit_confirmed_since(before)
        hitstun = own.action_id in _WHIFF_HIT_REACTIONS
        if damaged or hitstun:
            if (self.failed_guard_penalty and attempt.guard and attempt.accepted
                    and before.action_id == _NATIVE_GUARD_POSE and damaged and hitstun):
                attempt.step.failed_guard_penalty += self.failed_guard_penalty
                self.failed_guards += 1
            self._attempt = None
            return
        if attempt.guard:
            if (not attempt.accepted and own.action_id == _NATIVE_GUARD_POSE
                    and now - attempt.issued_at <= _NATIVE_ATTACK_ACCEPT_WINDOW):
                attempt.accepted = True
                self.accepted_guard_poses += 1
            if (attempt.accepted and _confirmed_guard_contact(before, own) and self._threat != self._last_credited
                    and now - self._last_attack_at <= 1.5):
                multiplier = guard_multiplier() if guard_multiplier is not None else 1.0
                amount = self.guard_bonus * multiplier
                attempt.step.defense_bonus += amount
                attempt.step.guard_bonus += amount
                self.guards += 1
                self.boosted_guards += multiplier > 1.0
                self._last_credited = self._threat
                self._attempt = None
            elif attempt.accepted and own.action_id not in _NATIVE_GUARD_STATES:
                self._attempt = None
            return

        threat = _DODGE_THREATS.get((enemy.character, enemy.action_id))
        if not attempt.accepted and own.action_id in _NATIVE_DODGES and own.flags & _NATIVE_DODGE_FLAG:
            if (now - attempt.issued_at > _NATIVE_ATTACK_ACCEPT_WINDOW or threat is None or enemy.action_ticks is None
                    or enemy.action_ticks >= attempt.contact_tick or self._threat != attempt.threat):
                self._attempt = None
                return
            attempt.accepted = True
        if not attempt.accepted:
            return
        if own.position is not None:
            x0, y0, _ = attempt.own_position
            ex, ey, _ = attempt.enemy_position
            dx, dy = ex - x0, ey - y0
            vx, vy = own.position[0] - x0, own.position[1] - y0
            attempt.moved_sideways |= abs(vx * dy - vy * dx) >= 0.12 * math.hypot(dx, dy)
        if attempt.crossed_at is None:
            if self._threat != attempt.threat or threat is None or enemy.action_ticks is None:
                self._attempt = None
            elif enemy.action_ticks >= attempt.contact_tick:
                if attempt.moved_sideways:
                    attempt.crossed_at = now
                else:
                    self._attempt = None
        elif now - attempt.crossed_at >= 0.14:
            if self._last_credited != attempt.threat:
                attempt.step.defense_bonus += self.bonus
                self.dodges += 1
                self._last_credited = attempt.threat
            self._attempt = None


class _ActorCritic(nn.Module):
    def __init__(self, feature_count: int = _FEATURE_COUNT):
        super().__init__()
        self.fighter_id = nn.Embedding(19, 6)
        self.previous_macro = nn.Embedding(len(_MACROS), 4)
        width = feature_count + 2 * 6 + 4 + _ACTION_FEATURES
        self.gru = nn.GRU(width, 48, batch_first=True)
        self.actor = nn.Linear(48, len(_MACROS))
        self.critic = nn.Linear(48, 1)
        # Keep the new parameter after the v1/v2 parameters for Adam migration.
        self.fighter_action = nn.Embedding(_ACTION_IDS + 1, _ACTION_EMBEDDING, padding_idx=_ACTION_IDS)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        self.register_buffer("prior", torch.tensor(_PRIOR, dtype=torch.float32))

    def forward(self, ids, features):
        fighters = self.fighter_id(ids[:, :, :2]).flatten(2)
        previous = self.previous_macro(ids[:, :, 2])
        actions = self.fighter_action(ids[:, :, 3:]).flatten(2)
        sequence = torch.cat(
            (features[..., :_FEATURE_COUNT], fighters, previous, actions, features[..., _FEATURE_COUNT:]), dim=-1,
        )
        output, _ = self.gru(sequence)
        hidden = output[:, -1]
        logits = self.actor(hidden).float().clamp(-20.0, 20.0) + self.prior
        return logits, self.critic(hidden).squeeze(-1).float()


def _fighter_health(fighter: Fighter) -> tuple[float, float]:
    maximum = max(1, fighter.max_hp)
    return (
        max(0.0, min(1.0, fighter.hp / maximum)),
        max(0.0, min(1.0, fighter.overdrive_hp / maximum)),
    )


def _health(battle: BattleState, slot: int) -> _Health:
    return _fighter_health(battle.fighters[slot]), _fighter_health(battle.fighters[1 - slot])


def _damage(before: tuple[float, float], after: tuple[float, float]) -> float:
    hp, drive = before
    next_hp, next_drive = after
    if hp == 0 and next_hp == 0:
        return max(0.0, drive - next_drive)
    return max(0.0, hp - next_hp)


def _confirmed_training_damage(before: Fighter | None, after: Fighter) -> bool:
    # Skip guard chip and require a native hit cue for ordinary Overdrive drain.
    return before is not None and after.action_id not in _NATIVE_GUARD_CONTACT and after.hit_confirmed_since(before)


def _carry_deficit_damage(before: tuple[float, float], after: tuple[float, float]) -> float:
    return max(0.0, min(_CARRY_HP_FLOOR, before[0]) - after[0])


def _bounded_reward(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _category(number: int, count: int) -> int:
    return number if 0 <= number < count else count


def _movement(previous: tuple[float, ...] | None, current: tuple[float, ...] | None) -> float:
    if previous is None or current is None:
        return 0.0
    travelled = math.hypot(current[0] - previous[0], current[1] - previous[1])
    return min(1.0, travelled) if math.isfinite(travelled) else 0.0


def _legal_actions(
    observation: Observation, baseline: InputAction, *,
    fixed_team: bool, assist_retry_ready: bool, aggression: float = 0.0,
) -> tuple[bool, ...]:
    legal = [True] + [False] * (len(_MACROS) - 1)
    distance = observation.distance
    if distance is None or not 0.0 <= distance <= 1.0 or not observation.confidence >= 0.65:
        return tuple(legal)

    threat = observation.incoming_threat != "none"
    if threat:
        if observation.incoming_threat != "unblockable":
            legal[_GUARD] = True
        legal[_EVADE_LEFT] = observation.lateral_direction <= 0
        legal[_EVADE_RIGHT] = observation.lateral_direction >= 0
    else:
        if not observation.hit_confirmed and not observation.opponent_recovering:
            legal[_APPROACH] = distance > 0.30
            legal[_RETREAT] = distance < 0.52
            legal[_GUARD] = distance < 0.27
        if not observation.opponent_guarding:
            legal[_LIGHT] = distance < 0.21
            legal[_HEAVY] = distance < 0.28
            legal[_FORWARD_LIGHT] = 0.16 < distance < 0.40
            if fixed_team:
                legal[_FORWARD_LIGHT] = 0.16 < distance < 0.40 + 0.18 * aggression
                legal[_GUST] = 0.28 - 0.04 * aggression < distance < 0.72 + 0.06 * aggression
                legal[_QUAKE] = distance < 0.27 + 0.07 * aggression and (
                    observation.opponent_approaching
                    or observation.opponent_recovering
                    or observation.hit_confirmed
                )
                # Accelerator's quake can reach outside the generic melee range.
                legal[_QUAKE] |= distance >= _FAR_QUAKE_DISTANCE and not observation.opponent_approaching
                if assist_retry_ready and not (observation.support_on_cooldown or observation.support_locked):
                    assist_opening = observation.support_ready or observation.hit_confirmed or (
                        observation.opponent_approaching and distance < 0.19
                    )
                    legal[_SUPPORT_L] = assist_opening and distance < 0.23
                    legal[_SUPPORT_R] = assist_opening and distance < 0.34

    if not threat and observation.opponent_approaching and distance < 0.40:
        legal[_GUARD] = True
        legal[_EVADE_LEFT] = observation.lateral_direction <= 0
        legal[_EVADE_RIGHT] = observation.lateral_direction >= 0

    baseline_buttons = set(baseline.buttons)
    for index in range(1, len(_MACROS)):
        if set(_MACROS[index].buttons) == baseline_buttons:
            legal[index] = False
    return tuple(legal)


def _validate_temperature(temperature: float, label: str) -> float:
    if not 0.25 <= temperature <= 3.0:
        raise ValueError(f"{label} must be between 0.25 and 3.0")
    return float(temperature)


def _validate_carry_weight(weight: float) -> float:
    if type(weight) not in (int, float) or not 0.0 <= weight <= 1.0:
        raise ValueError("The Survival health bonus must be between 0 and 1")
    return float(weight)


class NeuralPolicy:
    """Train a GRU actor-critic on bounded Survival rollouts."""

    def __init__(
        self,
        path: str | Path | None,
        *,
        training: bool,
        device: str = "cpu",
        seed: int | None = None,
        temperature: float = 1.0,
        aggression: float = 0.0,
        evaluation_temperature: float | None = None,
        collect: bool | None = None,
        partner: str | None = None,
        rollout_dir: str | Path | None = None,
        extend_observation: bool = False,
        carry_health_weight: float | None = None,
        approach_defense: bool = False,
        quake_repeat_penalty: float = 0.0,
        whiff_penalty: float = 0.0,
        blocked_attack_penalty: float = 0.0,
        defense_bonus: float = 0.0,
        guard_bonus: float | None = None,
        failed_guard_penalty: float = 0.0,
        damage_taken_penalty: float = 0.0,
        carry_deficit_weight: float = 0.0,
        tempo_reward: bool = False,
        guard_exploration_bias: float = _GUARD_EXPLORATION_BIAS,
        idle_positioning: bool | None = None,
    ):
        self.path = Path(path) if path is not None else None
        self.training = training
        self.rollout_dir = Path(rollout_dir) if rollout_dir is not None else None
        if self.rollout_dir is not None and (not training or self.path is None or not self.path.is_file()):
            raise ValueError("A rollout collector requires training mode and an existing model")
        self._collect = training if collect is None else bool(collect)
        if self._collect and not self.training:
            raise ValueError("An inference policy cannot collect training rollouts")
        if idle_positioning is not None and type(idle_positioning) is not bool:
            raise ValueError("Idle positioning must be a boolean")
        if type(quake_repeat_penalty) not in (int, float) or not 0.0 <= quake_repeat_penalty <= 1.0:
            raise ValueError("The repeated long-range quake penalty must be between 0 and 1")
        if quake_repeat_penalty and (not self.training or self.rollout_dir is not None):
            raise ValueError("The repeated long-range quake penalty requires local training")
        self.quake_repeat_penalty = float(quake_repeat_penalty)
        if guard_bonus is None:
            guard_bonus = defense_bonus
        for amount, label in (
            (whiff_penalty, "Whiff penalty"), (blocked_attack_penalty, "Blocked-attack penalty"),
            (defense_bonus, "Defense bonus"), (guard_bonus, "Guard bonus"),
            (failed_guard_penalty, "Failed-guard penalty"), (damage_taken_penalty, "Damage-taken penalty"),
            (carry_deficit_weight, "Carry-deficit weight"),
        ):
            if type(amount) not in (int, float) or not math.isfinite(amount) or amount < 0:
                raise ValueError(f"{label} must be finite and nonnegative")
            if amount and (not self.training or self.rollout_dir is not None):
                raise ValueError(f"{label} requires local training")
        self.whiff_penalty = float(whiff_penalty)
        self.blocked_attack_penalty = float(blocked_attack_penalty)
        self.defense_bonus = float(defense_bonus)
        self.guard_bonus = float(guard_bonus)
        self.failed_guard_penalty = float(failed_guard_penalty)
        self.damage_taken_penalty = float(damage_taken_penalty)
        self.carry_deficit_weight = float(carry_deficit_weight)
        if not math.isfinite(guard_exploration_bias) or guard_exploration_bias < 0:
            raise ValueError("Guard exploration bias must be finite and nonnegative")
        self.guard_exploration_bias = guard_exploration_bias
        if tempo_reward and (not self.training or self.rollout_dir is not None):
            raise ValueError("Tempo reward requires local training")
        self.tempo_reward = bool(tempo_reward)
        self._temperature = _validate_temperature(temperature, "Training temperature")
        if not 0.0 <= aggression <= 1.0:
            raise ValueError("Aggression must be between 0 and 1")
        self.aggression = aggression
        self.approach_defense = approach_defense
        self.decision_observer = None
        self.diagnostic_action_override = None
        self.decision_adapter_switches = 0
        self.evaluation_temperature = evaluation_temperature
        self.partner = normalize_character(partner) if partner is not None else None
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested, but this PyTorch build has no available CUDA device")
        self._rng = torch.Generator(device="cpu")
        if seed is None:
            self._rng.seed()
        else:
            self._rng.manual_seed(seed)
        self._evaluation_rng = torch.Generator(device="cpu")
        self._evaluation_rng.manual_seed(self._rng.initial_seed() ^ 0xA1D3)
        self._checkpoint_stamp = self._file_stamp(self.path)
        saved = self._read(self.path) if self._checkpoint_stamp is not None and self.path is not None else None
        self.decision_adapter = self._read_decision_adapter(saved[0]) if saved is not None else None
        recorded_positioning = saved[0].get("idle_positioning", False) if saved is not None else False
        if not self.training and idle_positioning is not None and idle_positioning != recorded_positioning:
            raise ValueError("Frozen inference must use the checkpoint's idle positioning setting")
        self.idle_positioning = recorded_positioning if idle_positioning is None else idle_positioning
        if self.idle_positioning and (self.rollout_dir is not None or (self.training and not self._collect)):
            raise ValueError("Idle positioning requires local training and cannot use shared rollouts")
        checkpoint_weight = saved[0].get("carry_health_weight", 0.0) if saved is not None else 0.0
        self.carry_health_weight = _validate_carry_weight(
            checkpoint_weight if carry_health_weight is None else carry_health_weight,
        )
        extended = extend_observation or (saved is not None and saved[0]["version"] == _TIMING_OBSERVATION_VERSION)
        self.checkpoint_version = _TIMING_OBSERVATION_VERSION if extended else _VERSION
        self.feature_count = _FEATURE_COUNT + (_TIMING_FEATURES if extended else 0)
        # Weight initialization should not change other users of PyTorch's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self._rng.initial_seed())
            self._model = _ActorCritic(self.feature_count).to(self.device)
        self._optimizer = (
            torch.optim.Adam(self._model.parameters(), lr=0.0007)
            if self.training and self.rollout_dir is None else None
        )
        self.updates = 0
        self.samples_seen = 0
        if saved is not None:
            self._load_initial(saved)
        self._model.train(self._collect)
        self.abort_round()

    @property
    def temperature(self) -> float:
        return self._temperature

    def set_training_temperature(self, temperature: float) -> None:
        if not self.training or self.rollout_dir is not None or self._battle_key is not None:
            raise ValueError("Change local training temperature between rounds")
        self._temperature = _validate_temperature(temperature, "Training temperature")

    @property
    def evaluation_temperature(self) -> float | None:
        return self._evaluation_temperature

    @evaluation_temperature.setter
    def evaluation_temperature(self, temperature: float | None) -> None:
        self._evaluation_temperature = (
            None if temperature is None else _validate_temperature(temperature, "Evaluation temperature")
        )

    @property
    def collect(self) -> bool:
        return self._collect

    @collect.setter
    def collect(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and not self.training:
            raise ValueError("An inference policy cannot collect training rollouts")
        if enabled != self._collect:
            self._collect = enabled
            self._model.train(enabled)
            self.abort_round()

    def abort_round(self) -> None:
        self._history: deque[_Frame] = deque(maxlen=_HISTORY)
        self._rollout: deque[_Step] = deque(maxlen=_MAX_STEPS)
        self._baseline: InputAction | None = None
        self._selected: InputAction | None = None
        self._selected_until = 0.0
        self._last_decision = -math.inf
        self._previous_macro = _BASELINE
        self._current_action_ids = [_ACTION_IDS, _ACTION_IDS]
        self._previous_action_ids = [_ACTION_IDS, _ACTION_IDS]
        self._previous_positions = (None, None)
        self._previous_distance: float | None = None
        self._previous_raw_distance: float | None = None
        self._previous_frame_at = -math.inf
        self._opponent_action_ticks: int | None = None
        self._opponent_action_started_at = -math.inf
        self._reaction_at = -math.inf
        self._approach_sample: tuple[float, tuple[float, ...]] | None = None
        self._approach_speed = 0.0
        self._approach_choice_at = -math.inf
        self._defense_until = -math.inf
        self._idle_positioning_at = -math.inf
        self._idle_motion_active = False
        self.idle_positioning_actions: dict[str, int] = {}
        self.pursuit_choices: dict[str, int] = {}
        self._last_health: _Health | None = None
        self._battle_key: tuple[int, int, int, int, int] | None = None
        self._last_output: InputAction | None = None
        self._last_output_at = -math.inf
        self._last_offense_at = -math.inf
        self._last_assist_at = -math.inf
        self._hit_confirmed_at = -math.inf
        self._followup_consumed_at = -math.inf
        self._last_combo_hit = -math.inf
        self._last_self_damage_at = -math.inf
        self._native_combo_credited = 0
        self._combo_hits = 0
        self.combo_max = 0
        self.combo_bonus = 0.0
        self._quake_reward = (
            _QuakeTrainingReward(self.quake_repeat_penalty) if self._collect and self.quake_repeat_penalty else None
        )
        self._whiff_reward = (
            _WhiffTrainingReward(self.whiff_penalty, self.blocked_attack_penalty)
            if self._collect and (self.whiff_penalty or self.blocked_attack_penalty) else None
        )
        self._defense_reward = (
            _DefenseTrainingReward(
                self.defense_bonus, guard_bonus=self.guard_bonus, failed_guard_penalty=self.failed_guard_penalty,
            )
            if self._collect and (self.defense_bonus or self.guard_bonus or self.failed_guard_penalty or self.tempo_reward)
            else None
        )
        self._last_damage_fighter: Fighter | None = None
        self._tempo = CombatTiming() if self._collect and self.tempo_reward else None
        self._tempo_previous: tuple[Fighter, float] | None = None
        self._tempo_offense_at = -math.inf
        self._tempo_assist_at = -math.inf

    @staticmethod
    def _key(battle: BattleState, slot: int) -> tuple[int, int, int, int, int]:
        return (
            battle.mode, battle.stage, slot,
            battle.fighters[slot].character, battle.fighters[1 - slot].character,
        )

    def pick(
        self,
        battle: BattleState,
        observation: Observation,
        baseline: InputAction,
        slot: int,
        now: float,
    ) -> InputAction:
        if (
            not battle.active or observation.phase != "battle"
            or (self.training and not battle.survival)
            or (not self._collect and self.updates == 0)
        ):
            if self._tempo is not None:
                self._tempo.advance(now, active=False, idle=False)
            return baseline
        if slot not in (0, 1):
            raise ValueError("Expected a zero-based PSP player slot")
        key = self._key(battle, slot)
        if self._battle_key is not None and key != self._battle_key:
            self.abort_round()
        self._battle_key = key
        own, enemy = battle.fighters[slot], battle.fighters[1 - slot]
        tempo = self._tempo if own.character == 5 else None
        if tempo is not None:
            self._observe_tempo(own, now)
        quake_reward = self._quake_reward if battle.fighters[slot].character == 5 else None
        if quake_reward is not None:
            quake_reward.observe(own, observation.distance, now)
        whiff_reward = self._whiff_reward if battle.fighters[slot].character == 5 else None
        if whiff_reward is not None:
            whiff_reward.observe(own, enemy, observation, now)
        defense_reward = self._defense_reward if battle.fighters[slot].character == 5 else None
        if defense_reward is not None:
            defense_reward.observe(own, enemy, now, tempo.confirm_guard if tempo is not None else None)
        for index, fighter in enumerate((battle.fighters[slot], battle.fighters[1 - slot])):
            action_id = _category(fighter.action_id, _ACTION_IDS)
            changed = action_id != self._current_action_ids[index]
            if index == 1 and self.checkpoint_version == _TIMING_OBSERVATION_VERSION:
                ticks = fighter.action_ticks
                restarted = ticks is not None and self._opponent_action_ticks is not None and (
                    ticks < self._opponent_action_ticks
                )
                if changed or restarted:
                    self._opponent_action_started_at = now
                self._opponent_action_ticks = ticks
            if changed:
                self._previous_action_ids[index] = self._current_action_ids[index]
                self._current_action_ids[index] = action_id
        health = _health(battle, slot)
        native_combo = getattr(battle.fighters[1 - slot], "combo_received", None)
        taken_hit_confirmed = False
        if self._collect and (self.damage_taken_penalty or self.carry_deficit_weight):
            taken_hit_confirmed = _confirmed_training_damage(self._last_damage_fighter, own)
            self._last_damage_fighter = own
        self._accumulate_damage(health, now, native_combo, taken_hit_confirmed=taken_hit_confirmed)
        if observation.hit_confirmed and (observation.opponent_recovering or now - self._last_offense_at <= _OFFENSE_WINDOW):
            self._hit_confirmed_at = now
        previous_step = self._rollout[-1] if self._rollout else None
        action = self._choose(battle, observation, baseline, slot, now, health)
        if action is not self._last_output:
            step = self._rollout[-1] if self._rollout else None
            origin = step if step is not previous_step else None
            if quake_reward is not None:
                quake_reward.note_input(action, self._last_output, origin, now)
            if whiff_reward is not None:
                whiff_reward.note_input(action, self._last_output, origin, now)
            if defense_reward is not None:
                defense_reward.note_input(action, self._last_output, origin, battle.distance, now)
            if tempo is not None and (self._last_output is None or set(action.buttons) != set(self._last_output.buttons)):
                if not ATTACK_BUTTONS.isdisjoint(action.buttons) or action.name in {"accel_throw", "accel_debris"}:
                    self._tempo_offense_at = now
                if not _ASSIST_BUTTONS.isdisjoint(action.buttons):
                    self._tempo_assist_at = now
            self._last_output_at = now
            if not ATTACK_BUTTONS.isdisjoint(action.buttons):
                self._last_offense_at = now
            if not _ASSIST_BUTTONS.isdisjoint(action.buttons):
                self._last_assist_at = now
        self._last_output = action
        return action

    def _observe_tempo(self, own: Fighter, now: float) -> None:
        tempo = self._tempo
        previous = self._tempo_previous
        self._tempo_previous = own, now
        if previous is not None and now - previous[1] > 0.30:
            tempo.advance(now, active=False, idle=False)
        idle = own.action_id not in _NATIVE_ATTACK_STATES and own.action_id not in _WHIFF_HIT_REACTIONS
        cost = tempo.advance(now, active=True, idle=idle)
        if self._rollout:
            self._rollout[-1].idle_penalty += cost
        if previous is None:
            return
        before, _ = previous
        assist_started = (
            before.assist_cooldown is not None and own.assist_cooldown is not None
            and before.assist_cooldown <= 0 < own.assist_cooldown
            and now - self._tempo_assist_at <= _NATIVE_ATTACK_ACCEPT_WINDOW
        )
        if assist_started:
            tempo.note_attack()
            self._tempo_assist_at = -math.inf
        if own.action_id not in _NATIVE_ATTACK_STATES:
            return
        entered = own.action_id != before.action_id or (
            own.action_ticks is not None and before.action_ticks is not None and own.action_ticks < before.action_ticks
        )
        if entered and now - self._tempo_offense_at <= _NATIVE_ATTACK_ACCEPT_WINDOW:
            tempo.note_attack()
            self._tempo_offense_at = -math.inf

    def _choose(
        self, battle: BattleState, observation: Observation, baseline: InputAction,
        slot: int, now: float, health: _Health,
    ) -> InputAction:
        fixed_team = self.partner == "tsuchimikado" and battle.fighters[slot].character == 5
        own = battle.fighters[slot]
        aggression = self.aggression if fixed_team else 0.0
        movement_window = self.approach_defense and fixed_team and self._closing_soon(battle, slot, now)
        if now < self._defense_until:
            if not observation.self_hit_confirmed:
                return self._selected
            self._defense_until = -math.inf
        pursuit = (
            fixed_team and observation.opponent_recovering and own.action_id == 2
            and observation.distance is not None and 0.28 <= observation.distance <= 1.0
        )
        neutral_gap = (
            baseline.name == "neutral"
            and self._last_output is not None and self._last_output.name == "neutral"
            and now - self._last_output_at >= _FOLLOWUP_GAP
        )
        pursuit_slot = pursuit and baseline is not self._baseline and baseline.name not in _PASSTHROUGH
        followup = (
            (neutral_gap or pursuit_slot)
            and self._hit_confirmed_at > self._followup_consumed_at
            and now - self._hit_confirmed_at <= (0.55 if pursuit else _FOLLOWUP_WINDOW + 0.07 * aggression)
            and (pursuit or now - self._last_offense_at <= _OFFENSE_WINDOW)
            and observation.incoming_threat == "none"
            and observation.self_action not in _FOLLOWUP_LOCKED
            and (pursuit or observation.distance is not None and observation.distance < 0.42 + 0.08 * aggression)
        )
        opponent = battle.fighters[1 - slot]
        raw_distance = battle.distance if self.checkpoint_version == _TIMING_OBSERVATION_VERSION else None
        startup_window = (
            fixed_team and not followup and raw_distance is not None and raw_distance <= 3.1
            and observation.confidence >= 0.65
            and battle.fighters[slot].action_id == 2
            and 54 <= opponent.action_id < _ACTION_IDS
            and opponent.action_ticks is not None and 0 <= opponent.action_ticks <= 13
            and self._opponent_action_started_at > self._reaction_at
        )
        react = (
            startup_window and baseline.name == "neutral"
            and self._last_output is not None and self._last_output.name == "neutral"
            and now - self._last_output_at >= _FOLLOWUP_GAP
        )
        movement_choice = (
            movement_window and not followup and observation.confidence >= 0.65
            and observation.incoming_threat == "none" and battle.fighters[slot].action_id == 2
            and now - self._approach_choice_at >= 0.30
            and (baseline.name == "neutral" or (
                baseline is not self._baseline and baseline.name not in _PASSTHROUGH and bool(baseline.buttons)
            ))
        )
        react = react or (movement_choice and baseline.name == "neutral")
        idle_positioning_safe = (
            self.idle_positioning and fixed_team and battle.survival and battle.survival_phase == 7
            and baseline.name == "neutral" and not baseline.buttons and not (baseline.analog_x or baseline.analog_y)
            and not (followup or startup_window or movement_choice)
            and observation.confidence >= 0.65 and observation.incoming_threat == "none"
            and not observation.self_hit_confirmed and own.action_id not in _WHIFF_HIT_REACTIONS
            and observation.self_action not in _FOLLOWUP_LOCKED
        )
        if self._idle_motion_active:
            if idle_positioning_safe and now < self._selected_until:
                return self._selected
            self._idle_motion_active = False
            self._selected = None
            if idle_positioning_safe:
                # Send one neutral tick after the chosen pulse before another decision.
                self._baseline = self._selected = baseline
                return baseline
        idle_distance = battle.distance if idle_positioning_safe and own.action_id == 2 else None
        idle_positioning_choice = (
            idle_distance is not None and 0.9 <= idle_distance <= 10.0
            and own.position is not None and own.position[2] <= 0.25
            and self._last_output is not None and self._last_output.name == "neutral"
            and now - self._last_output_at >= _IDLE_POSITIONING_WAIT
            and now - self._idle_positioning_at >= _IDLE_POSITIONING_GAP
        )
        neutral_choice = followup or react or idle_positioning_choice
        if baseline is self._baseline and self._selected is not None:
            if not neutral_choice or self._selected is not baseline:
                if self._selected is baseline or now < self._selected_until:
                    return self._selected
                self._selected = baseline if baseline.name == "neutral" else _NEUTRAL
                self._selected_until = math.inf
                return self._selected
        self._baseline = self._selected = baseline
        if not neutral_choice and (baseline.name in _PASSTHROUGH or not baseline.buttons or baseline.duration < 0.05):
            return baseline
        if now - self._last_decision < _MIN_INTERVAL:
            return baseline

        if followup:
            observation = replace(observation, hit_confirmed=True)
        elif movement_choice:
            observation = replace(observation, opponent_approaching=True)
        support_retry = 1.1 if observation.support_ready else _SUPPORT_COOLDOWN
        legal = _legal_actions(
            observation, baseline,
            fixed_team=fixed_team, aggression=aggression,
            assist_retry_ready=now - self._last_assist_at >= support_retry,
        )
        if followup:
            self._followup_consumed_at = self._hit_confirmed_at
            followup_macros = _AGGRESSIVE_FOLLOWUP_MACROS if aggression else _FOLLOWUP_MACROS
            legal = tuple(allowed and index in followup_macros for index, allowed in enumerate(legal))
            if pursuit:
                legal = tuple(allowed or index == _APPROACH for index, allowed in enumerate(legal))
        elif startup_window or movement_choice:
            # Offer defense when a new attack can still be avoided. Keep the standard
            # attack choices if the baseline is already proposing an active move.
            if startup_window:
                self._reaction_at = self._opponent_action_started_at
            defensive = {_BASELINE, _EVADE_LEFT, _EVADE_RIGHT}
            if observation.incoming_threat != "unblockable":
                defensive.add(_GUARD)
            proposed = set(baseline.buttons)
            legal = tuple(
                index == _BASELINE or (index in defensive and set(_MACROS[index].buttons) != proposed)
                or (not react and allowed)
                for index, allowed in enumerate(legal)
            )
        elif idle_positioning_choice:
            # The same ground inputs are approach, retreat and Accelerator flight from native idle.
            enabled_motion = {
                _BASELINE: True,
                _APPROACH: idle_distance >= 1.35,
                _RETREAT: idle_distance <= 3.0,
                _FORWARD_LIGHT: 1.35 <= idle_distance <= 4.5,
            }
            legal = tuple(enabled_motion.get(index, False) for index in range(len(_MACROS)))
        guard_training = self._defense_reward is not None and fixed_team and self.guard_bonus > self.defense_bonus
        guard_ready = own.action_id == 2 and (own.hp > 0 or (self.failed_guard_penalty > 0 and own.overdrive_hp > 0))
        if guard_training and legal[_GUARD] and not guard_ready:
            # The reward tracker can only attribute a new guard from native idle.
            legal = tuple(allowed and index != _GUARD for index, allowed in enumerate(legal))
        if not any(legal[1:]):
            return baseline
        if self._defense_reward is not None and fixed_team and legal[_GUARD]:
            self._defense_reward.guard_choices_offered += 1
        frame = self._frame(battle, observation, baseline, slot, health, now)
        self._history.append(frame)
        sequence = (self._history[0],) * (_HISTORY - len(self._history)) + tuple(self._history)
        ids, features = self._batch((sequence,))
        mask = torch.tensor([legal], dtype=torch.bool, device=self.device)
        bias = None
        if aggression and observation.incoming_threat == "none":
            baseline_is_attack = not ATTACK_BUTTONS.isdisjoint(baseline.buttons)
            baseline_bias = 0.65 if baseline_is_attack else 0.0
            # A confirmed hit is a chance to press the advantage before the opponent recovers.
            followup_bias = 0.60 if followup else 0.0
            bias = (baseline_bias * aggression,) + tuple(
                (value + followup_bias) * aggression for value in _OFFENSE_BIAS[1:]
            )
        if movement_choice:
            self._approach_choice_at = now
            if self._collect:
                current_bias = bias or (0.0,) * len(_MACROS)
                bias = tuple(value + 1.6 * (i in _DEFENSIVE_MACROS) for i, value in enumerate(current_bias))
        if (
            guard_training and legal[_GUARD] and not followup and observation.incoming_threat != "unblockable"
            and (startup_window or (
                observation.incoming_threat == "attack" and observation.distance is not None and observation.distance < 0.40
            ))
        ):
            current_bias = bias or (0.0,) * len(_MACROS)
            bias = tuple(value + self.guard_exploration_bias * (i == _GUARD) for i, value in enumerate(current_bias))
        with torch.inference_mode():
            logits, value = self._model(ids, features)
            if bias is not None:
                logits = logits + logits.new_tensor(bias)
            if self._collect and followup and pursuit:
                # Give the alternatives at least 35% of the sampling probability in
                # this new decision window. Store the offset with its rollout.
                alternatives = logits[0, 1:].masked_fill(~mask[0, 1:], -torch.inf)
                ceiling = self._temperature * (torch.logsumexp(alternatives / self._temperature, 0)
                                               + math.log(0.65 / 0.35))
                offset = min(0.0, float(ceiling - logits[0, _BASELINE]))
                offsets = list(bias or (0.0,) * len(_MACROS))
                offsets[_BASELINE] += offset
                bias = tuple(offsets)
                logits[0, _BASELINE] += offset
            if self._collect:
                log_probs = self._masked_log_probs(logits, mask, self._temperature)
                output = torch.cat((log_probs[0], value)).cpu()
                action = int(torch.multinomial(output[:-1].exp(), 1, generator=self._rng).item())
                self._rollout.append(
                    _Step(sequence, legal, action, float(output[action]), float(output[-1]), bias=bias, at=now)
                )
            elif self.evaluation_temperature is not None:
                log_probs = self._masked_log_probs(logits, mask, self.evaluation_temperature)
                weights = log_probs[0].exp().cpu()
                action = int(torch.multinomial(weights, 1, generator=self._evaluation_rng).item())
            else:
                action = int(logits.masked_fill(~mask, -1e9).argmax(dim=-1).item())
        if self.diagnostic_action_override is not None:
            forced = self.diagnostic_action_override
            self.diagnostic_action_override = None
            if (self.training or not battle.survival or type(forced) is not int
                    or not 0 <= forced < len(legal) or not legal[forced]):
                raise ValueError("A diagnostic action must be legal in frozen Survival")
            action = forced
        elif self.decision_adapter is not None and battle.survival:
            adjusted = self.decision_adapter.choose(sequence, legal, action, baseline.buttons)
            if adjusted != action:
                self.decision_adapter_switches += 1
                action = adjusted
        self._previous_macro = action
        self._last_decision = now
        if followup and pursuit:
            name = _MACROS[action].name
            self.pursuit_choices[name] = self.pursuit_choices.get(name, 0) + 1
        if idle_positioning_choice:
            self._idle_positioning_at = now
            name = _MACROS[action].name
            self.idle_positioning_actions[name] = self.idle_positioning_actions.get(name, 0) + 1

        if action != _BASELINE:
            macro = _MACROS[action]
            duration = macro.duration if neutral_choice else min(baseline.duration, macro.duration)
            if movement_choice and action in _DEFENSIVE_MACROS:
                duration = macro.duration
                self._defense_until = now + duration
            self._selected = InputAction(
                macro.name, macro.buttons, duration=duration,
            )
            self._selected_until = now + self._selected.duration
            self._idle_motion_active = idle_positioning_choice
        if self.decision_observer is not None:
            actions = tuple(
                baseline if index == _BASELINE else replace(macro, duration=(
                    macro.duration if neutral_choice or (movement_choice and index in _DEFENSIVE_MACROS)
                    else min(baseline.duration, macro.duration)
                ))
                for index, macro in enumerate(_MACROS)
            )
            self.decision_observer(sequence, legal, bias, action, actions)
        return self._selected

    def _closing_soon(self, battle: BattleState, slot: int, now: float) -> bool:
        own = battle.fighters[slot].position
        opponent = battle.fighters[1 - slot].position
        if own is None or opponent is None:
            self._approach_sample = None
            self._approach_speed = 0.0
            return False
        distance = math.hypot(own[0] - opponent[0], own[1] - opponent[1])
        if self._approach_sample is None or not 0 <= now - self._approach_sample[0] <= 0.22:
            self._approach_sample = now, opponent
            self._approach_speed = 0.0
        else:
            at, previous = self._approach_sample
            if now - at >= 0.065:
                previous_distance = math.hypot(own[0] - previous[0], own[1] - previous[1])
                self._approach_speed = (previous_distance - distance) / (now - at)
                self._approach_sample = now, opponent
        return 0.65 < distance <= 3.1 and self._approach_speed >= 0.85 and (
            distance - 0.65 <= self._approach_speed * 0.42
        )

    def _accumulate_damage(
        self, health: _Health, now: float, combo_received: int | None = None, *, taken_hit_confirmed: bool = False,
    ) -> None:
        previous = self._last_health
        self._last_health = health
        if previous is None:
            return
        taken = _damage(previous[0], health[0])
        dealt = _damage(previous[1], health[1])
        if taken > 0:
            self._last_self_damage_at = now
        if taken > 0 or now - self._last_combo_hit > _COMBO_GAP:
            self._combo_hits = 0
            self._last_combo_hit = -math.inf
        multiplier = 1
        ordinary_hit = dealt > 0 and health[1][0] > 0
        if type(combo_received) is int and 0 <= combo_received <= 1024:
            self._combo_hits = 0
            self._last_combo_hit = -math.inf
            if combo_received < self._native_combo_credited:
                self._native_combo_credited = 0
            if ordinary_hit and combo_received > self._native_combo_credited:
                self._native_combo_credited = combo_received
                self.combo_max = max(self.combo_max, combo_received)
                if now - self._last_self_damage_at >= _NATIVE_DAMAGE_LOCKOUT:
                    multiplier = 1 << min(combo_received - 1, 2)
        # When the native counter is unavailable, only count distinct observed HP drops.
        elif (
            taken == 0 and ordinary_hit
            and now - self._last_offense_at <= _OFFENSE_WINDOW
            and now - self._last_combo_hit >= _MIN_HIT_GAP
        ):
            self._combo_hits += 1
            self._last_combo_hit = now
            self.combo_max = max(self.combo_max, self._combo_hits)
            multiplier = 1 << min(self._combo_hits - 1, 2)
        self.combo_bonus += dealt * (multiplier - 1)
        if self._rollout:
            step = self._rollout[-1]
            step.reward += 3.0 * (dealt * multiplier - taken)
            if taken_hit_confirmed:
                step.damage_taken_penalty += 3.0 * taken * self.damage_taken_penalty
                step.carry_deficit_penalty += self.carry_deficit_weight * _carry_deficit_damage(previous[0], health[0])
            if self._tempo is not None:
                step.attack_boost_bonus += 3.0 * dealt * multiplier * (self._tempo.attack_multiplier - 1.0)

    def _frame(
        self, battle: BattleState, observation: Observation, baseline: InputAction,
        slot: int, health: _Health, now: float = 0.0,
    ) -> _Frame:
        first, second = battle.fighters[slot], battle.fighters[1 - slot]
        first_position, second_position = self._previous_positions
        distance = observation.distance
        known_distance = distance is not None and 0.0 <= distance <= 1.0
        delta = (
            distance - self._previous_distance
            if known_distance and self._previous_distance is not None else 0.0
        )
        self._previous_positions = first.position, second.position
        self._previous_distance = distance if known_distance else None
        ids = (
            _category(first.character, 18), _category(second.character, 18), self._previous_macro,
            *self._current_action_ids, *self._previous_action_ids,
        )
        features = (
            health[0][0], health[1][0], health[0][1], health[1][1],
            distance if known_distance else 0.0, float(known_distance),
            _movement(first_position, first.position), _movement(second_position, second.position),
            delta, float(observation.opponent_recovering), float(observation.opponent_guarding),
            float(observation.hit_confirmed), float(observation.support_ready),
            float(observation.powered_up), float(observation.opponent_approaching),
            float(observation.incoming_threat != "none"),
            float(observation.incoming_threat == "unblockable"),
            min(1.0, observation.confidence), float(max(-1, min(1, observation.lateral_direction))),
            *(float(button in baseline.buttons) for button in _BUTTONS),
        )
        if self.checkpoint_version == _TIMING_OBSERVATION_VERSION:
            raw = battle.distance
            if raw is not None and not math.isfinite(raw):
                raw = None
            span = now - self._previous_frame_at
            closure = 0.0
            if raw is not None and self._previous_raw_distance is not None and 0 < span <= 0.75:
                closure = max(-1.0, min(1.0, (self._previous_raw_distance - raw) / (10.0 * span)))
            self._previous_raw_distance, self._previous_frame_at = raw, now
            features += (
                math.log1p(min(raw, 30.0)) / math.log1p(30.0) if raw is not None else 0.0,
                closure,
                *(max(0, min(fighter.action_ticks or 0, 90)) / 90.0 for fighter in (first, second)),
            )
        return _Frame(ids, features)

    def _batch(self, sequences):
        ids = torch.tensor(
            [[frame.ids for frame in sequence] for sequence in sequences],
            dtype=torch.long, device=self.device,
        )
        features = torch.tensor(
            [[frame.features for frame in sequence] for sequence in sequences],
            dtype=torch.float32, device=self.device,
        )
        return ids, features

    @staticmethod
    def _masked_log_probs(logits, legal, temperature):
        return functional.log_softmax((logits / temperature).masked_fill(~legal, -1e9), dim=-1)

    def finish_round(
        self, won: bool | None, final_battle: BattleState | None = None, *, terminal_speed_bonus: float = 0.0,
    ) -> NeuralUpdate | None:
        """Train and checkpoint after a confirmed Survival round."""
        if type(terminal_speed_bonus) not in (int, float) or not 0.0 <= terminal_speed_bonus <= 0.4:
            raise ValueError("Terminal speed bonus must be between 0 and 0.4")
        if terminal_speed_bonus and (won is not True or not self._collect or self.rollout_dir is not None):
            raise ValueError("Terminal speed bonus requires an independently trained win")
        rollout = tuple(self._rollout)
        previous_health = self._last_health
        final_health = previous_health
        final_hit_confirmed = False
        if final_battle is not None and self._battle_key is not None:
            slot = self._battle_key[2]
            if self._key(final_battle, slot) == self._battle_key:
                final_health = _health(final_battle, slot)
                final_hit_confirmed = _confirmed_training_damage(self._last_damage_fighter, final_battle.fighters[slot])
        combo_max, combo_bonus = self.combo_max, self.combo_bonus
        quake_reward = self._quake_reward
        whiff_reward = self._whiff_reward
        defense_reward = self._defense_reward
        tempo = self._tempo
        self.abort_round()
        if (
            not self._collect or won is None
            or len(rollout) < _MIN_STEPS or previous_health is None or final_health is None
        ):
            return None

        started = time.perf_counter()
        for step in rollout[:-1]:
            step.reward = (_bounded_reward(step.reward) - step.quake_penalty - step.whiff_penalty
                           - step.blocked_attack_penalty - step.idle_penalty - step.failed_guard_penalty
                           - step.damage_taken_penalty - step.carry_deficit_penalty
                           + step.defense_bonus + step.attack_boost_bonus)
        last = rollout[-1]
        dealt = _damage(previous_health[1], final_health[1])
        taken = _damage(previous_health[0], final_health[0])
        if final_hit_confirmed:
            last.damage_taken_penalty += 3.0 * taken * self.damage_taken_penalty
            last.carry_deficit_penalty += self.carry_deficit_weight * _carry_deficit_damage(previous_health[0], final_health[0])
        last.reward = (_bounded_reward(last.reward + 3.0 * (dealt - taken)) + (1.0 if won else -1.0)
                       - last.quake_penalty - last.whiff_penalty - last.blocked_attack_penalty - last.idle_penalty
                       - last.failed_guard_penalty - last.damage_taken_penalty - last.carry_deficit_penalty
                       + last.defense_bonus + last.attack_boost_bonus)
        carry_bonus = self.carry_health_weight * final_health[0][0] if won else 0.0
        last.reward += carry_bonus + terminal_speed_bonus
        if self.rollout_dir is not None:
            self._publish_rollout(self._rollout_batch(rollout), won)
            return NeuralUpdate(
                len(rollout), None, time.perf_counter() - started, self.updates, combo_max, combo_bonus, carry_bonus,
            )
        update = self._learn_batches(
            (self._rollout_batch(rollout),), started=started, combo_max=combo_max, combo_bonus=combo_bonus,
            carry_bonus=carry_bonus,
        )
        if quake_reward is not None:
            update = replace(
                update, far_quake_casts=quake_reward.far_casts, repeat_far_quake_casts=quake_reward.repeat_casts,
                quake_penalty=quake_reward.total_penalty,
            )
        if whiff_reward is not None:
            update = replace(
                update, whiff_accepted_casts=whiff_reward.accepted, whiff_resolved_casts=whiff_reward.resolved,
                whiffs=whiff_reward.whiffs, whiff_penalty=sum(step.whiff_penalty for step in rollout),
                blocked_attacks=whiff_reward.blocked_attacks,
                blocked_attack_penalty=sum(step.blocked_attack_penalty for step in rollout),
            )
        if defense_reward is not None:
            update = replace(
                update, successful_guards=defense_reward.guards, successful_dodges=defense_reward.dodges,
                defense_bonus=sum(step.defense_bonus for step in rollout), boosted_guards=defense_reward.boosted_guards,
                guard_bonus=sum(step.guard_bonus for step in rollout), failed_guards=defense_reward.failed_guards,
                failed_guard_penalty=sum(step.failed_guard_penalty for step in rollout),
                guard_choices_offered=defense_reward.guard_choices_offered,
                learnable_guard_presses=defense_reward.learnable_guard_presses,
                tracked_guards=defense_reward.tracked_guards,
                accepted_guard_poses=defense_reward.accepted_guard_poses,
            )
        if self.damage_taken_penalty:
            update = replace(update, damage_taken_penalty=sum(step.damage_taken_penalty for step in rollout))
        if self.carry_deficit_weight:
            update = replace(update, carry_deficit_penalty=sum(step.carry_deficit_penalty for step in rollout))
        if tempo is not None:
            update = replace(update, idle_penalty=sum(step.idle_penalty for step in rollout),
                             attack_boost_bonus=sum(step.attack_boost_bonus for step in rollout))
        if terminal_speed_bonus:
            update = replace(update, terminal_speed_bonus=terminal_speed_bonus)
        return update

    def _publish_rollout(self, batch: dict[str, torch.Tensor], won: bool) -> None:
        assert self.rollout_dir is not None
        self.rollout_dir.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.rollout_dir, prefix=f"generation-{self.updates}-", suffix=".tmp", delete=False,
            ) as output:
                temporary = Path(output.name)
                torch.save({
                    "version": self.checkpoint_version,
                    "generation": self.updates,
                    "temperature": self._temperature,
                    "carry_health_weight": self.carry_health_weight,
                    "won": won,
                    "batch": {key: tensor.cpu() for key, tensor in batch.items()},
                }, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, temporary.with_suffix(".pt"))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _learn_batches(
        self, batches: tuple[dict[str, torch.Tensor], ...], *, started: float,
        combo_max: int = 0, combo_bonus: float = 0.0, carry_bonus: float = 0.0,
    ) -> NeuralUpdate:
        assert self._optimizer is not None
        model_before = deepcopy(self._model.state_dict())
        optimizer_before = deepcopy(self._optimizer.state_dict())
        updates = self.updates + 1
        size = sum(len(batch["actions"]) for batch in batches)
        samples = self.samples_seen + size
        try:
            loss = self._update_batches(batches)
            if self.path is not None:
                self._save(Path(self.path), updates, samples)
        except (RuntimeError, OSError, ValueError):
            self._model.load_state_dict(model_before)
            self._optimizer.load_state_dict(optimizer_before)
            raise
        self.updates, self.samples_seen = updates, samples
        return NeuralUpdate(
            size, loss, time.perf_counter() - started, updates, combo_max, combo_bonus, carry_bonus,
        )

    def _rollout_batch(self, rollout: tuple[_Step, ...]) -> dict[str, torch.Tensor]:
        ids, features = self._batch(tuple(step.sequence for step in rollout))
        mask = torch.tensor([step.legal for step in rollout], dtype=torch.bool, device=self.device)
        actions = torch.tensor([step.action for step in rollout], device=self.device)
        previous_log_probs = torch.tensor([step.log_prob for step in rollout], device=self.device)
        neutral_bias = (0.0,) * len(_MACROS)
        biases = torch.tensor([step.bias or neutral_bias for step in rollout], device=self.device)
        values = torch.tensor([step.value for step in rollout], device=self.device)
        advantages = [0.0] * len(rollout)
        running_advantage = 0.0
        next_value = 0.0
        next_at = rollout[-1].at
        for index in range(len(rollout) - 1, -1, -1):
            step = rollout[index]
            span = max(_MIN_INTERVAL, next_at - step.at) / _RETURN_STEP_SECONDS
            delta = step.reward + _GAMMA ** span * next_value - step.value
            running_advantage = delta + (_GAMMA * _GAE_LAMBDA) ** span * running_advantage
            advantages[index] = running_advantage
            next_value = step.value
            next_at = step.at
        advantage = torch.tensor(advantages, device=self.device)
        target = advantage + values
        return {
            "ids": ids, "features": features, "mask": mask, "actions": actions,
            "old_log_probs": previous_log_probs, "biases": biases, "advantage": advantage, "target": target,
        }

    def _update(self, rollout: tuple[_Step, ...]) -> float:
        return self._update_batches((self._rollout_batch(rollout),))

    def _update_batches(self, batches: tuple[dict[str, torch.Tensor], ...]) -> float:
        assert self._optimizer is not None
        merged = {key: torch.cat([batch[key].to(self.device) for batch in batches]) for key in batches[0]}
        ids, features, mask = (merged[key] for key in ("ids", "features", "mask"))
        actions, previous_log_probs, biases = (merged[key] for key in ("actions", "old_log_probs", "biases"))
        advantage, target = merged["advantage"], merged["target"]
        length = len(actions)
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
        losses = []
        for _ in range(_EPOCHS):
            order = torch.randperm(length, generator=self._rng).to(self.device)
            for indices in order.split(_BATCH_SIZE):
                logits, estimated = self._model(ids[indices], features[indices])
                legal = mask[indices]
                logits = logits + biases[indices]
                prior_logits = self._model.prior + biases[indices]
                log_probs = self._masked_log_probs(logits, legal, self._temperature)
                prior = self._masked_log_probs(prior_logits, legal, self._temperature)
                selected = log_probs.gather(1, actions[indices, None]).squeeze(1)
                ratio = (selected - previous_log_probs[indices]).exp()
                gain = advantage[indices]
                actor_loss = -torch.minimum(ratio * gain, ratio.clamp(1.0 - _CLIP, 1.0 + _CLIP) * gain).mean()
                value_loss = functional.smooth_l1_loss(estimated, target[indices])
                probabilities = log_probs.exp()
                entropy = -(probabilities * log_probs).sum(dim=-1).mean()
                divergence = (probabilities * (log_probs - prior)).sum(dim=-1).mean()
                loss = actor_loss + 0.5 * value_loss - 0.007 * entropy + 0.02 * divergence
                if not torch.isfinite(loss).item():
                    raise ValueError("Non-finite PPO loss")
                self._optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 0.6)
                self._optimizer.step()
                losses.append(float(loss.detach().item()))
        return sum(losses) / len(losses)

    def save_checkpoint(self, path: str | Path | None = None) -> Path:
        """Write a trained snapshot to another path without redirecting future updates."""
        target = self.path if path is None else path
        if target is None or self._optimizer is None or self.updates == 0:
            raise ValueError("A destination and a trained optimizer are required to save a neural checkpoint")
        destination = Path(target)
        self._save(destination, self.updates, self.samples_seen)
        return destination

    def _save(self, path: Path, updates: int, samples: int) -> None:
        assert self._optimizer is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False,
            ) as output:
                temporary = Path(output.name)
                torch.save({
                    "version": self.checkpoint_version,
                    "updates": updates,
                    "samples": samples,
                    "carry_health_weight": self.carry_health_weight,
                    "idle_positioning": self.idle_positioning,
                    "model": self._model.state_dict(),
                    "optimizer": self._optimizer.state_dict(),
                }, output)
                output.flush()
                os.fsync(output.fileno())
            for attempt in range(3):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.025 * (attempt + 1))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _file_stamp(path: Path | None) -> tuple[int, int, int] | None:
        if path is None:
            return None
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def reload_if_changed(self) -> bool:
        """Load an updated checkpoint at an inference session boundary."""
        if (self.training and self.rollout_dir is None) or self.path is None:
            return False
        stamp = self._file_stamp(self.path)
        if stamp is None or stamp == self._checkpoint_stamp:
            return False
        data, updates, samples = self._read(self.path)
        decision_adapter = self._read_decision_adapter(data)
        idle_positioning = data.get("idle_positioning", False)
        if self.training and idle_positioning:
            raise ValueError("Idle positioning requires local training and cannot use shared rollouts")
        version = max(_VERSION, data["version"])
        feature_count = _FEATURE_COUNT + (_TIMING_FEATURES if version == _TIMING_OBSERVATION_VERSION else 0)
        if version != self.checkpoint_version:
            if self.training:
                raise ValueError("The shared learner changed its checkpoint schema")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self._rng.initial_seed())
                replacement = _ActorCritic(feature_count).to(self.device)
        else:
            replacement = deepcopy(self._model)
        try:
            replacement.load_state_dict(self._weights(data, replacement))
        except (RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Cannot load neural checkpoint {self.path}: {exc}") from exc
        if stamp != self._file_stamp(self.path):
            raise ValueError(f"Neural checkpoint changed during reload: {self.path}")
        replacement.train(self._collect)
        self._model = replacement
        self.decision_adapter = decision_adapter
        self.checkpoint_version, self.feature_count = version, feature_count
        self.updates, self.samples_seen = updates, samples
        self.carry_health_weight = data.get("carry_health_weight", 0.0)
        self.idle_positioning = idle_positioning
        self._checkpoint_stamp = stamp
        self.abort_round()
        return True

    def weights_digest(self) -> str:
        """Fingerprint the weights in memory, even after the source file is replaced."""
        digest = hashlib.sha256()
        for name, tensor in sorted(self._model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(repr((tuple(tensor.shape), str(tensor.dtype))).encode("ascii"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        if self.decision_adapter is not None:
            digest.update(b"decision_adapter")
            digest.update(json.dumps(self.decision_adapter.payload, sort_keys=True, allow_nan=False).encode("ascii"))
        return digest.hexdigest()

    def _read_decision_adapter(self, data: dict):
        if "decision_adapter" not in data:
            return None
        if self.training or data["version"] != _TIMING_OBSERVATION_VERSION:
            raise ValueError("Decision adapters require a frozen timing-observation checkpoint")
        from decision_adapter import DecisionAdapter

        return DecisionAdapter.from_payload(data["decision_adapter"])

    def _load_initial(self, saved: tuple[dict, int, int]) -> None:
        data, updates, samples = saved
        try:
            self._model.load_state_dict(self._weights(data, self._model))
            if self._optimizer is not None:
                optimizer_state = data["optimizer"]
                if data["version"] < self.checkpoint_version:
                    optimizer_state = self._expand_optimizer(optimizer_state, data["version"])
                self._optimizer.load_state_dict(optimizer_state)
        except (RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Cannot load neural checkpoint {self.path}: {exc}") from exc
        self.updates, self.samples_seen = updates, samples

    @staticmethod
    def _weights(data: dict, model: _ActorCritic) -> dict:
        state = data["model"]
        version = data["version"]
        target = model.state_dict()
        expanded = dict(state)
        if version == 1:
            for name in ("prior", *_EXPANDED_PARAMETERS):
                previous = state[name]
                shape = target[name].shape
                if previous.shape != (_LEGACY_MACROS, *shape[1:]):
                    raise ValueError(f"Invalid legacy shape for {name}")
                rows = shape[0] - _LEGACY_MACROS
                if name == "prior":
                    new_rows = previous.new_tensor(_PRIOR[_LEGACY_MACROS:])
                elif name == "previous_macro.weight":
                    new_rows = previous[[_HEAVY, _HEAVY, _BASELINE, _BASELINE]]
                else:
                    new_rows = previous.new_zeros((rows, *shape[1:]))
                expanded[name] = torch.cat((previous, new_rows))
        name = "gru.weight_ih_l0"
        columns = NeuralPolicy._missing_input_columns(version, model)
        if columns:
            expanded[name] = NeuralPolicy._pad_input_columns(state[name], target[name].shape, columns)
        if version < _VERSION:
            expanded["fighter_action.weight"] = target["fighter_action.weight"]
        return expanded

    @staticmethod
    def _missing_input_columns(version: int, model: _ActorCritic) -> int:
        classic_width = _FEATURE_COUNT + 2 * 6 + 4 + _ACTION_FEATURES
        timing = model.gru.input_size - classic_width if version < _TIMING_OBSERVATION_VERSION else 0
        return timing + (_ACTION_FEATURES if version < _VERSION else 0)

    @staticmethod
    def _pad_input_columns(value: torch.Tensor, shape: torch.Size, columns: int) -> torch.Tensor:
        if not isinstance(value, torch.Tensor) or value.shape != (shape[0], shape[1] - columns):
            raise ValueError("Invalid legacy GRU input shape")
        return functional.pad(value, (0, columns))

    def _expand_optimizer(self, saved: dict, version: int) -> dict:
        expanded = deepcopy(saved)
        (group,) = expanded["param_groups"]
        parameter_ids = group["params"]
        parameters = tuple(self._model.named_parameters())
        needs_action_embedding = version < _VERSION
        if len(parameter_ids) != len(parameters) - int(needs_action_embedding):
            raise ValueError("Legacy optimizer parameter count does not match the model")
        if needs_action_embedding and parameters[-1][0] != "fighter_action.weight":
            raise ValueError("Legacy optimizer parameter order does not match the model")
        columns = self._missing_input_columns(version, self._model)
        for (name, parameter), identifier in zip(parameters, parameter_ids):
            moments = expanded["state"].get(identifier)
            add_rows = version == 1 and name in _EXPANDED_PARAMETERS
            add_columns = columns > 0 and name == "gru.weight_ih_l0"
            if moments is None or not (add_rows or add_columns):
                continue
            shape = parameter.shape
            for moment in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if moment not in moments and moment == "max_exp_avg_sq":
                    continue
                value = moments[moment]
                if add_columns:
                    moments[moment] = self._pad_input_columns(value, shape, columns)
                    continue
                if not isinstance(value, torch.Tensor) or value.shape != (_LEGACY_MACROS, *shape[1:]):
                    raise ValueError(f"Invalid legacy optimizer state for {name}/{moment}")
                extra = value.new_zeros((shape[0] - _LEGACY_MACROS, *shape[1:]))
                moments[moment] = torch.cat((value, extra))
        if needs_action_embedding:
            parameter_ids.append(max(parameter_ids) + 1)
        return expanded

    @staticmethod
    def _read(path: Path) -> tuple[dict, int, int]:
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            if (
                not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] not in (1, 2, _VERSION, _TIMING_OBSERVATION_VERSION)
            ):
                raise ValueError("unsupported checkpoint version")
            updates, samples = data["updates"], data["samples"]
            _validate_carry_weight(data.get("carry_health_weight", 0.0))
            if type(data.get("idle_positioning", False)) is not bool:
                raise ValueError("Idle positioning must be a boolean")
            if type(updates) is not int or updates < 1 or type(samples) is not int or samples < updates * _MIN_STEPS:
                raise ValueError("invalid checkpoint totals")
            model_state = data["model"]
            if not isinstance(model_state, dict) or not all(
                isinstance(value, torch.Tensor) and torch.isfinite(value).all().item()
                for value in model_state.values()
            ):
                raise ValueError("invalid model weights")
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f"Cannot load neural checkpoint {path}: {exc}") from exc
        return data, updates, samples
