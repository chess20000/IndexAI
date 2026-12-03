"""Stock PSP-input teacher for Accelerator with Tsuchimikado support."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import TYPE_CHECKING

from policy import InputAction, Observation

if TYPE_CHECKING:
    from game_state import BattleState


TEACHER_STYLES = (
    "adaptive", "zoning", "pressure", "zoning_safe", "zoning_antirush", "zoning_matchup",
    "zoning_endgame", "zoning_chain", "zoning_assist", "zoning_approach",
)
NATIVE_ASSIST_STYLES = frozenset({"zoning_assist", "zoning_approach"})
_SAFE_ZONING_STYLES = frozenset({"zoning_safe", "zoning_antirush"})
_ENDGAME_STYLES = frozenset({"zoning_endgame", "zoning_chain"}) | NATIVE_ASSIST_STYLES
_MATCHUP_STYLES = _ENDGAME_STYLES | {"zoning_matchup"}
_FPS = 60.0
_NEUTRAL = InputAction("neutral")
_HITSTUN = frozenset({"knockdown", "knocked_down", "down", "hitstun", "stunned"})
_OBSERVED_HITSTUN = frozenset({18, 20, 22, 23})
_QUAKE_ACTION_ID = 70
_BLOODFLOW_LOCK_ID = 66
_THROW_EARLIEST_TICK = 24
_THROW_LATEST_TICK = 38
_TOUMA = 1
_ACQUA = 13
_PROJECTILE_COUNTERS = frozenset({5, 14})
# Raw XY reach of observed Acqua strike states and the charge states preceding them.
_ACQUA_REACH = {57: 4.8, 66: 4.2, 73: 9.0, 74: 8.5, 75: 4.3}


@dataclass(frozen=True, slots=True)
class _Move:
    name: str
    buttons: tuple[str, ...]
    hold: int
    recover: int


# Commands are documented in the PSP move table. Counts below tune input
# pulses and the decision cadence. They are not a claimed frame-data table.
# https://w.atwiki.jp/toaruindexpsp/pages/20.html
_GUST = _Move("accel_gust", ("up", "triangle"), 4, 15)
_QUAKE = _Move("accel_quake", ("down", "triangle"), 4, 26)
_FLY = _Move("accel_flight", ("up", "square"), 4, 7)
_FLY_UP_LEFT = _Move("accel_flight_up_left", ("up", "left", "square"), 4, 7)
_FLY_UP_RIGHT = _Move("accel_flight_up_right", ("up", "right", "square"), 4, 7)
_FLY_TURN = _Move("accel_flight_turn", ("up",), 4, 8)
_FLY_ESCAPE = _Move("accel_flight_escape", ("down", "square"), 4, 15)
_DIVE = _Move("accel_dive", ("square",), 4, 17)
_STOMP = _Move("accel_stomp", ("square",), 4, 12)
_DEBRIS = _Move("accel_debris", ("down",), 4, 15)
_BLOODFLOW = _Move("accel_bloodflow", ("triangle",), 4, 15)
_THROW = _Move("accel_throw", ("up",), 5, 19)
_OVERDRIVE = _Move("accel_plasma", ("circle",), 15, 28)
_GUARD = _Move("accel_guard", ("cross",), 5, 8)
_UKEMI = _Move("accel_ukemi", ("cross",), 4, 9)
_BACKSTEP = _Move("accel_backstep", ("down", "cross"), 4, 14)

# Tsuchimikado's L is the ducking follow-up and R is Black Style.
# https://w.atwiki.jp/toaruindexpsp/pages/25.html
_SUPPORT_L = _Move("tsuchimikado_l", ("ltrigger",), 4, 10)
_SUPPORT_R = _Move("tsuchimikado_r", ("rtrigger",), 4, 10)
_FLIGHT = frozenset({_FLY, _FLY_UP_LEFT, _FLY_UP_RIGHT, _FLY_TURN})
_OFFENSIVE = frozenset({
    _GUST, _QUAKE, _DIVE, _STOMP, _DEBRIS, _BLOODFLOW, _THROW, _OVERDRIVE,
}) | _FLIGHT
_HIT_SOURCES = _OFFENSIVE | {_SUPPORT_L, _SUPPORT_R}


class AcceleratorPolicy:
    """Choose complete PSP button states using emulated seconds for timing."""

    character = "accelerator"

    def __init__(
        self, *, style: str = "adaptive", timing_scale: float = 1.0, seed: int | None = None,
    ) -> None:
        if style not in TEACHER_STYLES:
            raise ValueError(f"Unknown Accelerator style: {style!r}")
        if not 0.55 <= timing_scale <= 2.0:
            raise ValueError("Timing scale must be between 0.55 and 2.0")
        self.style = style
        self.timing_scale = timing_scale
        self._random = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self._fight_style = "zoning_safe" if self.style in _MATCHUP_STYLES else self.style
        self._active = _NEUTRAL
        self._active_until = -math.inf
        self._ready_at = -math.inf
        self._last_tick = -math.inf
        self._move: _Move | None = None
        self._move_at = -math.inf
        self._previous_hp: float | None = None
        self._previous_enemy_hp: float | None = None
        self._last_damage_at = -math.inf
        self._last_hit_at = -math.inf
        self._first_tick: float | None = None
        self._last_support_at = -math.inf
        self._last_plasma_at = -math.inf
        self._last_mobility_at = -math.inf
        self._flight_turns = 0
        self._escape_side = -1
        self._failed_close = 0
        self._close_pressure = 0
        self._last_defense_at = -math.inf
        self._last_tech_at = -math.inf
        self._self_action_id: int | None = None
        self._enemy_action_id: int | None = None
        self._self_action_ticks: int | None = None
        self._enemy_action_ticks: int | None = None
        self._enemy_action_at = -math.inf
        self._action_on_issue: int | None = None
        self._accepted_move = False
        self._issue_distance: float | None = None
        self._native_round = None
        self._enemy_combo: int | None = None
        self._raw_distance: float | None = None
        self._enemy_character: int | None = None
        self._last_matched_threat = -math.inf
        self._quake_without_hit = 0
        self._last_alternate_at = -math.inf
        self._approach_sample: tuple[float, tuple[float, float, float]] | None = None
        self._approach_speed = 0.0
        self._self_in_overdrive = False
        self._enemy_in_overdrive = False
        self._native_enemy_hp: int | None = None
        self._native_lock_confirmed = False
        self._native_throw_sent = False

    def choose(
        self, observation: Observation, now: float | None = None, *,
        battle: BattleState | None = None, slot: int = 0,
    ) -> InputAction:
        """Return the current pulse, explicitly releasing before the next move."""
        now = time.monotonic() if now is None else now
        if observation.phase != "battle":
            self.reset()
            return _NEUTRAL
        if now < self._last_tick:
            self.reset()
        if battle is not None:
            if slot not in (0, 1):
                raise ValueError("Expected a zero-based PSP player slot")
            own, opponent = battle.fighters[slot], battle.fighters[1 - slot]
            identity = (battle.mode, battle.stage, slot, own.character, opponent.character)
            if self._native_round is not None and identity != self._native_round:
                self.reset()
            self._native_round = identity
            if self.style in _MATCHUP_STYLES:
                # Close pressure won the matched late Touma fixture. Preserve the
                # safe zoning policy for the remaining fixtures.
                self._fight_style = (
                    "pressure" if battle.survival and battle.stage >= 7 and opponent.character == _TOUMA
                    else "zoning_safe"
                )
        self._last_tick = now
        if self._first_tick is None:
            self._first_tick = now
        self._observe_health(observation, now)
        if battle is not None:
            self._observe_actions(battle, slot, now)
        if self._active is not _NEUTRAL:
            if now < self._active_until:
                return self._active
            self._active = _NEUTRAL
            # A late poll may have missed the planned gap. Always send a
            # neutral state before another pulse can hold the same buttons.
            self._ready_at = max(self._ready_at, now + 2 / _FPS)
            return _NEUTRAL
        if now < self._ready_at:
            return _NEUTRAL

        move = self._decide(observation, now)
        if move is None:
            return _NEUTRAL
        hold = self.timing_scale * move.hold / _FPS
        self._active = InputAction(move.name, move.buttons, duration=hold)
        self._active_until = now + hold
        self._ready_at = self._active_until + self.timing_scale * move.recover / _FPS
        self._move = move
        self._move_at = now
        self._issue_distance = observation.distance
        self._action_on_issue = self._self_action_id
        self._accepted_move = False
        return self._active

    def _observe_health(self, observation: Observation, now: float) -> None:
        own = observation.self_hp
        if observation.self_hit_confirmed or (
            own is not None and self._previous_hp is not None and own < self._previous_hp
        ):
            self._last_damage_at = now
            self._flight_turns = 0
            self._failed_close = min(5, self._failed_close + 1)
        self._previous_hp = own
        enemy = observation.opponent_hp
        enemy_lost_hp = (
            enemy is not None and self._previous_enemy_hp is not None
            and enemy < self._previous_enemy_hp
        )
        if (observation.hit_confirmed or enemy_lost_hp) and self._move in _HIT_SOURCES:
            self._last_hit_at = now
            self._quake_without_hit = 0
            if self._move in _FLIGHT or self._move in (_DIVE, _STOMP, _BLOODFLOW):
                self._failed_close = max(0, self._failed_close - 1)
        self._previous_enemy_hp = enemy

    def _observe_actions(self, battle: BattleState, slot: int, now: float) -> None:
        own, enemy = battle.fighters[slot], battle.fighters[1 - slot]
        if self.style in _ENDGAME_STYLES:
            self._self_in_overdrive = own.hp == 0 and own.overdrive_hp > 0
            self._enemy_in_overdrive = enemy.hp == 0 and enemy.overdrive_hp > 0
        if self._fight_style in _SAFE_ZONING_STYLES:
            self._raw_distance = battle.distance
            self._enemy_character = enemy.character
            if self._fight_style == "zoning_antirush" and enemy.character == _TOUMA:
                self._observe_approach(own.position, enemy.position, now)
        action = own.action_id if type(own.action_id) is int and 0 < own.action_id < 256 else None
        own_ticks = own.action_ticks
        restarted = (
            action == self._self_action_id and own_ticks is not None
            and self._self_action_ticks is not None and own_ticks < self._self_action_ticks
        )
        if self.style == "zoning_chain":
            if action != _BLOODFLOW_LOCK_ID or self._self_action_id != action or restarted:
                self._native_lock_confirmed = False
                self._native_throw_sent = False
            lost_hp = self._native_enemy_hp is not None and enemy.hp < self._native_enemy_hp
            new_hit = (
                enemy.combo_received is not None and enemy.combo_received > 0
                and enemy.combo_received != self._enemy_combo
            )
            if (
                action == _BLOODFLOW_LOCK_ID and own_ticks is not None
                and 0 <= own_ticks <= _THROW_LATEST_TICK and (lost_hp or new_hit)
            ):
                self._native_lock_confirmed = True
            self._native_enemy_hp = enemy.hp
        if (
            self._move in _OFFENSIVE and self._action_on_issue is not None
            and action is not None and action > 2 and (action != self._action_on_issue or restarted)
            and action not in _OBSERVED_HITSTUN and now - self._move_at < 0.45
            and self._last_damage_at < self._move_at
        ):
            if not self._accepted_move and self._move is _QUAKE and action == _QUAKE_ACTION_ID:
                self._quake_without_hit += 1
            self._accepted_move = True
        self._self_action_id = action
        self._self_action_ticks = own_ticks
        opponent_action = enemy.action_id if type(enemy.action_id) is int and 0 < enemy.action_id < 256 else None
        enemy_ticks = enemy.action_ticks
        if opponent_action != self._enemy_action_id or (
            enemy_ticks is not None and self._enemy_action_ticks is not None
            and enemy_ticks < self._enemy_action_ticks
        ):
            self._enemy_action_id = opponent_action
            self._enemy_action_at = now
        self._enemy_action_ticks = enemy_ticks
        combo = enemy.combo_received
        if combo is not None and combo > (self._enemy_combo or 0) and self._move in _HIT_SOURCES:
            self._last_hit_at = now
            self._quake_without_hit = 0
        self._enemy_combo = combo

    def _observe_approach(
        self, own: tuple[float, float, float] | None, enemy: tuple[float, float, float] | None, now: float,
    ) -> None:
        previous = self._approach_sample
        distance = self._raw_distance
        if own is None or enemy is None or distance is None or distance < 0.1:
            self._approach_sample = None
            self._approach_speed = 0.0
            return
        if previous is not None and now - previous[0] < 0.045:
            return
        self._approach_sample = now, enemy
        if previous is None or now - previous[0] > 0.24:
            self._approach_speed = 0.0
            return
        elapsed = now - previous[0]
        displacement = sum((enemy[axis] - previous[1][axis]) * (own[axis] - enemy[axis]) for axis in (0, 1))
        self._approach_speed = max(0.0, displacement / (elapsed * distance))

    def _decide(self, observation: Observation, now: float) -> _Move | None:
        distance = observation.distance
        age = now - self._move_at
        hit = self._last_hit_at >= self._move_at and now - self._last_hit_at <= 0.32
        just_hurt = now - self._last_damage_at < 0.28

        hitstun = observation.self_action in _HITSTUN or (
            self._self_action_id in _OBSERVED_HITSTUN and now - self._last_damage_at < 1.05
        )
        if hitstun:
            self._flight_turns = 0
            if now - self._last_tech_at >= 0.32 and now - self._last_damage_at >= 0.07:
                self._last_tech_at = now
                return _UKEMI
            return None
        if distance is None or not 0.0 <= distance <= 1.0 or not observation.confidence >= 0.40:
            self._flight_turns = 0
            return _GUST if self._move is _QUAKE else _QUAKE

        if (
            self.style == "zoning_chain" and self._self_action_id == _BLOODFLOW_LOCK_ID
            and self._self_action_ticks is not None and 0 <= self._self_action_ticks <= _THROW_LATEST_TICK
            and distance <= 0.58 and not just_hurt
        ):
            # The captured lock dealt its first damage at tick 21. An earlier
            # direction did nothing, and the tick-27 pulse completed the throw.
            if self._self_action_ticks < _THROW_EARLIEST_TICK or self._native_throw_sent:
                return None
            if self._native_lock_confirmed:
                self._native_throw_sent = True
                return _THROW

        if self._move is _BLOODFLOW and hit and distance < 0.43 and age < 0.55:
            return _THROW
        if self._move in (_STOMP, _DIVE) and hit and distance < 0.36 and age < 0.55:
            return _DEBRIS
        if self._move in _FLIGHT and age < 0.66 and not just_hurt and not observation.opponent_guarding:
            if distance < 0.24:
                return _BLOODFLOW if hit else _DIVE
            closing = self._issue_distance is not None and self._issue_distance - distance > 0.055
            if self._flight_turns < 2 and (self._accepted_move or closing or hit):
                self._flight_turns += 1
                return _FLY_TURN
            if distance < 0.39:
                return _BLOODFLOW
        self._flight_turns = 0

        pressure = observation.opponent_approaching or just_hurt
        threat = observation.incoming_threat
        since_defense = now - self._last_defense_at
        mobility = now - self._last_mobility_at >= 0.55
        if threat == "unblockable" and since_defense >= 0.30:
            self._last_defense_at = now
            return self._side_step(observation)
        if threat == "projectile" and distance > 0.32 and since_defense >= 0.40:
            self._last_defense_at = now
            return self._side_step(observation)

        foe_just_acted = (
            self._enemy_action_id is not None and self._enemy_action_id >= 64
            and now - self._enemy_action_at <= 0.14
        )
        if distance < 0.31 and pressure and foe_just_acted and not hit and since_defense > 0.54:
            self._last_defense_at = now
            return self._side_step(observation)

        if not just_hurt and threat == "none" and hit and not observation.opponent_guarding:
            if self._move in (_GUST, _QUAKE, _DEBRIS) and distance < 0.28:
                return _BLOODFLOW
            if self._move is _GUST and distance < 0.66 and mobility:
                self._last_mobility_at = now
                return _FLY

        # Verified quake casts stayed in state 70 for up to 1.20 guest seconds
        # after entry. Exit as soon as the actor returns to a usable state.
        quake_busy = self._move is _QUAKE and self._self_action_id == _QUAKE_ACTION_ID
        busy_limit = 1.45 if self._move is _BLOODFLOW or quake_busy else 0.92
        if (
            self._move in _OFFENSIVE and self._move not in _FLIGHT and self._accepted_move
            and self._self_action_id not in (None, 2) and age < busy_limit and not just_hurt
        ):
            return None

        if self._fight_style in _SAFE_ZONING_STYLES:
            alternate = self._zoning_alternate(observation, now, hit)
            if alternate is not None:
                return alternate
        if (
            self._fight_style == "zoning_antirush" and self._enemy_character == _TOUMA
            and self._move is None and self._first_tick is not None and now - self._first_tick < 0.075
            and self._raw_distance is not None and self._raw_distance <= 2.75
        ):
            return None

        native_endgame = self.style in _ENDGAME_STYLES and self._native_round is not None
        own_ready = self._self_action_id == 2
        if native_endgame:
            # Zero regular HP can coexist with a live, steady OD reserve.
            if (
                self._self_in_overdrive and not own_ready
                and self._self_action_ticks is not None and self._self_action_ticks < 42
            ):
                return None
            if (
                self._enemy_in_overdrive and own_ready and not pressure and threat == "none"
                and not observation.opponent_guarding and not observation.support_ready and not hit
            ):
                if distance < 0.30:
                    return _STOMP
                if distance < 0.58:
                    return _GUST

        plasma_ready = not native_endgame or (self._self_in_overdrive and own_ready and threat == "none")
        if observation.powered_up and plasma_ready and distance > 0.36 and now - self._last_plasma_at >= 4.0:
            self._last_plasma_at = now
            return _OVERDRIVE

        support_gap = 1.1 if observation.support_ready else 3.8
        if (
            not observation.support_on_cooldown and not observation.support_locked
            and now - self._last_support_at >= support_gap and distance < 0.37
            and (observation.support_ready or hit or (distance < 0.18 and pressure))
        ):
            self._last_support_at = now
            return _SUPPORT_R if distance < 0.23 else _SUPPORT_L

        own = observation.self_hp
        enemy = observation.opponent_hp
        low_hp = own is not None and own < 0.37
        lead = own is not None and enemy is not None and own - enemy > 0.12
        elapsed = now - self._first_tick if self._first_tick is not None else 0.0
        early = elapsed < 1.15
        zoning = (self._fight_style == "zoning" or self._fight_style in _SAFE_ZONING_STYLES) or (
            self._fight_style == "adaptive" and (early or low_hp or self._failed_close >= 3 or lead)
        )
        if distance < 0.28:
            self._close_pressure += 1
            if zoning and pressure and mobility:
                self._last_mobility_at = now
                if just_hurt or self._close_pressure % 3 == 1:
                    return _BACKSTEP
                return _FLY_ESCAPE
            if distance < 0.18 and just_hurt and since_defense > 0.44:
                self._last_defense_at = now
                return _GUARD
            if observation.opponent_guarding and self._move in (_STOMP, _BLOODFLOW):
                return self._side_step(observation)
            if hit and self._move in (_GUST, _QUAKE, _DEBRIS, _SUPPORT_L, _SUPPORT_R):
                return _BLOODFLOW
            return _STOMP if self._move is not _STOMP or distance < 0.18 else _GUST
        self._close_pressure = 0

        stalled = elapsed > 3.3 and now - self._last_hit_at > 3.0
        if mobility and not early and not zoning and (
            self._fight_style == "pressure" or stalled or (self._failed_close < 2 and distance < 0.52)
        ):
            self._last_mobility_at = now
            return _FLY
        if zoning and distance < 0.38 and pressure and mobility:
            self._last_mobility_at = now
            return _BACKSTEP
        if stalled and distance > 0.37 and not low_hp and mobility and threat == "none":
            self._last_mobility_at = now
            return _FLY
        if distance >= 0.62:
            return _QUAKE
        return _QUAKE if self._move is _GUST and distance > 0.42 and not pressure else _GUST

    def _zoning_alternate(self, observation: Observation, now: float, hit: bool) -> _Move | None:
        distance = self._raw_distance
        if distance is None or hit:
            return None
        if (
            self._fight_style == "zoning_antirush" and self._enemy_character == _TOUMA
            and 0.75 <= distance <= 3.40 and self._approach_speed >= 0.95
            and (distance - 0.80) / self._approach_speed <= 0.55
            and now - self._last_defense_at >= 0.68
        ):
            # A sideways step changes the line of a closing straight rush.
            self._last_defense_at = now
            return self._side_step(observation)
        reach = _ACQUA_REACH.get(self._enemy_action_id) if self._enemy_character == _ACQUA else None
        if (
            reach is not None and distance <= reach
            and now - self._enemy_action_at <= 0.60 and self._last_matched_threat != self._enemy_action_at
            and now - self._last_defense_at >= 0.48
        ):
            self._last_defense_at = now
            self._last_matched_threat = self._enemy_action_at
            return self._side_step(observation)
        if (
            self._enemy_character not in _PROJECTILE_COUNTERS or self._quake_without_hit < 3
            or now - self._last_hit_at < 2.5 or now - self._last_alternate_at < 2.5
            or observation.incoming_threat != "none"
        ):
            return None
        self._last_alternate_at = now
        self._quake_without_hit = 0
        if distance < 0.95:
            return _STOMP
        if observation.self_hp is not None and observation.self_hp < 0.30:
            self._last_defense_at = now
            return self._side_step(observation)
        self._last_mobility_at = now
        return _FLY_UP_RIGHT if self._lateral(observation) > 0 else _FLY_UP_LEFT

    def _lateral(self, observation: Observation) -> int:
        direction = observation.lateral_direction
        if not direction:
            self._escape_side = (
                self._random.choice((-1, 1)) if self._fight_style == "pressure" else -self._escape_side
            )
            direction = self._escape_side
        return direction

    def _side_step(self, observation: Observation) -> _Move:
        side = "right" if self._lateral(observation) > 0 else "left"
        return _Move("accel_sidestep", (side, "cross"), 4, 13)
