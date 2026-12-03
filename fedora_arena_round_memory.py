"""Accumulate causal opponent tendencies within one native round."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite

import torch

from fedora_guard_telemetry import confirmed_guard_contact
from game_state import BattleState, Fighter


_SECOND_US = 1_000_000
_ROUND_US = 90 * _SECOND_US
_RECENT_US = 5 * _SECOND_US
_MAX_OBSERVATION_GAP_US = 500_000
_EXACT_ACTIONS = 128
_ACTION_BINS = _EXACT_ACTIONS + 1
_DISTANCE_BINS = 4  # Near, medium, far, unknown.
_MOVEMENT_BINS = 3  # Approaching, steady, retreating.
_OUTCOME_COUNT = 5  # Own hit taken, opponent hit taken, own block, opponent block, opponent assist.
_WINDOW_WIDTH = 2 + _DISTANCE_BINS + _MOVEMENT_BINS + _OUTCOME_COUNT * _DISTANCE_BINS + _ACTION_BINS
ROUND_MEMORY_WIDTH = 2 + 2 * _WINDOW_WIDTH


@dataclass(frozen=True, slots=True)
class _Sample:
    us: int
    distance: int
    action: int | None
    movement: int | None
    outcomes: tuple[int, ...]


class _Window:
    def __init__(self, horizon_us: int):
        self.horizon_us = horizon_us
        self.max_samples = 60 * horizon_us // _SECOND_US + 1
        self.samples: deque[_Sample] = deque()
        self.distances = [0] * _DISTANCE_BINS
        self.movements = [0] * _MOVEMENT_BINS
        self.outcomes = [0] * (_OUTCOME_COUNT * _DISTANCE_BINS)
        self.actions = [0] * _ACTION_BINS

    def add(self, sample: _Sample) -> None:
        earliest = sample.us - self.horizon_us
        while self.samples and (self.samples[0].us < earliest or len(self.samples) >= self.max_samples):
            self._count(self.samples.popleft(), -1)
        self.samples.append(sample)
        self._count(sample, 1)

    def _count(self, sample: _Sample, change: int) -> None:
        self.distances[sample.distance] += change
        if sample.movement is not None:
            self.movements[sample.movement] += change
        for outcome in sample.outcomes:
            self.outcomes[outcome * _DISTANCE_BINS + sample.distance] += change
        if sample.action is not None:
            self.actions[sample.action] += change

    def features(self) -> list[float]:
        sample_count = len(self.samples)
        action_count = sum(self.actions)
        observed = max(1, sample_count)
        movement_count = max(1, sum(self.movements))
        return [
            min(1.0, sample_count / 100),
            action_count / observed,
            *(count / observed for count in self.distances),
            *(count / movement_count for count in self.movements),
            *(count / max(1, self.distances[index % _DISTANCE_BINS])
              for index, count in enumerate(self.outcomes)),
            *(count / max(1, action_count) for count in self.actions),
        ]


def _distance_bucket(distance: float | None) -> int:
    if distance is None or not isfinite(distance):
        return 3
    if distance <= 1.3:
        return 0
    return 1 if distance <= 3.0 else 2


def _action_started(before: Fighter, after: Fighter) -> bool:
    return after.action_id != before.action_id or (
        before.action_ticks is not None and after.action_ticks is not None
        and after.action_ticks < before.action_ticks
    )


def _opponent_movement(before_own: Fighter, before_enemy: Fighter, enemy: Fighter, elapsed_us: int) -> int | None:
    origin, previous, current = before_own.position, before_enemy.position, enemy.position
    if origin is None or previous is None or current is None:
        return None
    dx, dy = origin[0] - previous[0], origin[1] - previous[1]
    distance = hypot(dx, dy)
    if distance == 0 or not isfinite(distance):
        return None
    radial = ((current[0] - previous[0]) * dx + (current[1] - previous[1]) * dy) / distance
    if not isfinite(radial):
        return None
    threshold = 0.2 * elapsed_us / _SECOND_US
    if radial > threshold:
        return 0
    return 2 if radial < -threshold else 1


class ArenaRoundMemory:
    """Emit elapsed time, age of the last onset, then 90 s and 5 s profiles.

    Each profile contains sample coverage, onset rate, range and opponent
    movement distributions, outcome rates by range, and onset ID frequencies.
    Keep one instance per seat per native round.
    """

    def __init__(self):
        self._reset(None)

    def _reset(self, identity: tuple[int, ...] | None) -> None:
        self._identity = identity
        self._first_us: int | None = None
        self._last_us: int | None = None
        self._last_action_us: int | None = None
        self._previous: tuple[Fighter, Fighter] | None = None
        self._round = _Window(_ROUND_US)
        self._recent = _Window(_RECENT_US)

    def _features(self) -> torch.Tensor:
        if self._first_us is None or self._last_us is None:
            return torch.zeros(ROUND_MEMORY_WIDTH, dtype=torch.float32, device="cpu")
        elapsed = min(1.0, (self._last_us - self._first_us) / _ROUND_US)
        last_action_age = (1.0 if self._last_action_us is None
                           else min(1.0, (self._last_us - self._last_action_us) / _RECENT_US))
        return torch.tensor(
            [elapsed, last_action_age, *self._round.features(), *self._recent.features()],
            dtype=torch.float32, device="cpu",
        )

    def observe(self, battle: BattleState | None, slot: int, guest_us: int | None) -> torch.Tensor:
        """Update from the latest native sample and return a fresh CPU vector."""
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("Round memory requires a valid fighter slot")
        if battle is None:
            self._previous = None
            return self._features()
        if not battle.active:
            if self._identity is not None:
                self._reset(None)
            return self._features()
        own, enemy = battle.fighters[slot], battle.fighters[1 - slot]
        identity = (slot, battle.mode, battle.stage, own.character, enemy.character)
        if identity != self._identity:
            self._reset(identity)
        if type(guest_us) is not int or guest_us < 0:
            self._previous = None
            return self._features()
        if self._last_us is not None and guest_us < self._last_us:
            self._reset(identity)
        if guest_us == self._last_us:
            return self._features()
        if self._first_us is None:
            self._first_us = guest_us

        action = movement = None
        outcomes = ()
        if self._previous is not None and self._last_us is not None:
            elapsed_us = guest_us - self._last_us
            if elapsed_us <= _MAX_OBSERVATION_GAP_US:
                before_own, before_enemy = self._previous
                if _action_started(before_enemy, enemy):
                    action = enemy.action_id if 0 <= enemy.action_id < _EXACT_ACTIONS else _EXACT_ACTIONS
                    self._last_action_us = guest_us
                movement = _opponent_movement(before_own, before_enemy, enemy, elapsed_us)
                outcomes = tuple(index for index, occurred in enumerate((
                    own.hit_confirmed_since(before_own),
                    enemy.hit_confirmed_since(before_enemy),
                    confirmed_guard_contact(before_own, own),
                    confirmed_guard_contact(before_enemy, enemy),
                    before_enemy.assist_cooldown is not None and enemy.assist_cooldown is not None
                    and before_enemy.assist_cooldown <= 0 < enemy.assist_cooldown,
                )) if occurred)

        sample = _Sample(guest_us, _distance_bucket(battle.distance), action, movement, outcomes)
        self._round.add(sample)
        self._recent.add(sample)
        self._last_us = guest_us
        self._previous = own, enemy
        return self._features()
