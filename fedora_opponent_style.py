"""Retrieve causal opponent-style evidence from completed match episodes."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import torch

from fedora_arena_round_memory import _distance_bucket, _opponent_movement
from fedora_guard_telemetry import confirmed_guard_contact
from fedora_selfplay_policy import ARENA_CONTROL_ACTIONS
from game_state import BattleState, Fighter


STYLE_SCHEMA = "indexai-opponent-style-v1"
STYLE_INDEX_ENV = "INDEXAI_STYLE_INDEX"
_ACTION_BINS = 128
_TRANSITION_BINS = 64
_DISTANCE_BINS = 4
_MOTION_BINS = 4
_STAT_COUNT = 8
STYLE_FINGERPRINT_WIDTH = _ACTION_BINS + _TRANSITION_BINS + _DISTANCE_BINS + _MOTION_BINS + _STAT_COUNT
_CONTROL_COUNT = len(ARENA_CONTROL_ACTIONS)
STYLE_WIDTH = 3 + 2 * _CONTROL_COUNT

_LOOKBACK_US = 5_000_000
_LOOKUP_INTERVAL_US = 500_000
_MAX_TRANSITION_GAP_US = 500_000
_MIN_SPAN_US = 1_500_000
_MIN_FINGERPRINT_SAMPLES = 10
_MAX_TRACE_SAMPLES = 361
_MAX_FILE_BYTES = 40 * 1024 * 1024
_MAX_FILE_EPISODES = 24_000
_MAX_CHARACTER_EPISODES = 512
_MAX_SOURCE_EPISODES = 12
_MAX_NEIGHBORS = 20
_MIN_INDEPENDENT_SOURCES = 3
_MIN_ACTION_SOURCES = 2
_MIN_SIMILARITY = 0.66
_NEIGHBOR_SCORE_BAND = 0.10
_ACTION = slice(0, _ACTION_BINS)
_TRANSITION = slice(_ACTION.stop, _ACTION.stop + _TRANSITION_BINS)
_RANGE = slice(_TRANSITION.stop, _TRANSITION.stop + _DISTANCE_BINS)
_MOTION = slice(_RANGE.stop, _RANGE.stop + _MOTION_BINS)
_STATS = slice(_MOTION.stop, STYLE_FINGERPRINT_WIDTH)


@dataclass(frozen=True, slots=True)
class StyleQuery:
    opponent: int
    opponent_support: int | None
    own: int
    own_support: int | None
    fingerprint: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Point:
    us: int
    action: int
    prior_action: int | None
    distance: int
    motion: int
    assist: bool
    hits_taken: bool
    hits_dealt: bool
    block: bool
    range_fraction: float | None


def _support(value) -> int | None:
    return value if type(value) is int and 0 <= value <= 16 else None


class StyleTrace:
    """One seat's five-second native history, shared by collection and inference."""

    def __init__(self):
        self.epoch = 0
        self._points: deque[_Point] = deque(maxlen=_MAX_TRACE_SAMPLES)
        self._roles: tuple[int, int | None, int, int | None] | None = None
        self._scope: tuple[int, int, int] | None = None
        self._fighters: tuple[Fighter, Fighter] | None = None
        self._available = False
        self._query: StyleQuery | None = None

    def _reset(self) -> None:
        self.epoch += 1
        self._points.clear()
        self._roles = self._scope = self._fighters = None
        self._available = False
        self._query = None

    def update(self, battle: BattleState | None, slot: int, supports, guest_us: int | None) -> bool:
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError("Style observation requires a valid fighter slot")
        if battle is not None and not battle.active:
            if self._scope is not None:
                self._reset()
            return False
        if battle is None or type(guest_us) is not int or guest_us < 0:
            self._fighters = None
            self._available = False
            return False

        own, enemy = battle.fighters[slot], battle.fighters[1 - slot]
        previous_roles = self._roles
        if isinstance(supports, (tuple, list)) and len(supports) == 2:
            own_support, opponent_support = _support(supports[slot]), _support(supports[1 - slot])
        else:
            own_support = opponent_support = None
        roles = (enemy.character, opponent_support, own.character, own_support)
        scope = slot, battle.mode, battle.stage
        if (scope != self._scope or previous_roles is None
                or (roles[0], roles[2]) != (previous_roles[0], previous_roles[2])
                or (self._points and not 0 <= guest_us - self._points[-1].us <= _MAX_TRANSITION_GAP_US)):
            self._reset()
        self._roles, self._scope = roles, scope
        self._available = True
        if roles != previous_roles:
            self._query = None
        if self._points and guest_us == self._points[-1].us:
            return True
        self._query = None

        action = min(max(0, enemy.action_id), _ACTION_BINS - 1)
        prior, motion = None, _MOTION_BINS - 1
        assist = hits_taken = hits_dealt = block = False
        if self._fighters is not None and self._points:
            elapsed = guest_us - self._points[-1].us
            previous_own, previous_enemy = self._fighters
            if enemy.action_id != previous_enemy.action_id or (
                enemy.action_ticks is not None and previous_enemy.action_ticks is not None
                and enemy.action_ticks < previous_enemy.action_ticks
            ):
                prior = self._points[-1].action
            direction = _opponent_movement(previous_own, previous_enemy, enemy, elapsed)
            if direction is not None:
                motion = direction
            assist = (previous_enemy.assist_cooldown is not None and enemy.assist_cooldown is not None
                      and previous_enemy.assist_cooldown <= 0 < enemy.assist_cooldown)
            hits_taken = own.hit_confirmed_since(previous_own)
            hits_dealt = enemy.hit_confirmed_since(previous_enemy)
            block = confirmed_guard_contact(previous_enemy, enemy)

        distance = battle.distance
        fraction = min(1.0, distance / 10) if distance is not None and isfinite(distance) else None
        self._points.append(_Point(guest_us, action, prior, _distance_bucket(distance), motion, assist,
                                   hits_taken, hits_dealt, block, fraction))
        self._fighters = own, enemy
        while self._points[0].us < guest_us - _LOOKBACK_US:
            self._points.popleft()
        return True

    def query(self) -> StyleQuery | None:
        if not self._available or self._roles is None or len(self._points) < _MIN_FINGERPRINT_SAMPLES:
            return None
        if self._query is not None:
            return self._query
        first_us, last_us = self._points[0].us, self._points[-1].us
        if last_us - first_us < _MIN_SPAN_US:
            return None
        if len(self._points) < (last_us - first_us) / _MAX_TRANSITION_GAP_US + 1:
            return None

        action = [0.0] * _ACTION_BINS
        transitions = [0.0] * _TRANSITION_BINS
        ranges = [0.0] * _DISTANCE_BINS
        motion = [0.0] * _MOTION_BINS
        weight_sum = starts = repetitions = assists = hits_taken = hits_dealt = blocks = 0.0
        distance_sum = distance_weight = 0.0
        for point in self._points:
            weight = 1.0 - 0.7 * (last_us - point.us) / _LOOKBACK_US
            weight_sum += weight
            starts_here = point.prior_action is not None and point.us != first_us
            action[point.action] += weight * (2.0 if starts_here else 0.5)
            ranges[point.distance] += weight
            motion[point.motion] += weight
            assists += weight * point.assist
            hits_taken += weight * point.hits_taken
            hits_dealt += weight * point.hits_dealt
            blocks += weight * point.block
            if starts_here:
                bucket = ((point.prior_action * 131) ^ (point.action * 17)) % _TRANSITION_BINS
                transitions[bucket] += weight
                starts += weight
                repetitions += weight * (point.prior_action == point.action)
            if point.range_fraction is not None:
                distance_sum += point.range_fraction * weight
                distance_weight += weight

        action_weight = sum(action)
        fingerprint = (
            *(value / action_weight for value in action),
            *(value / starts if starts else 0.0 for value in transitions),
            *(value / weight_sum for value in ranges),
            *(value / weight_sum for value in motion),
            starts / weight_sum, repetitions / starts if starts else 0.0,
            assists / weight_sum, hits_taken / weight_sum, hits_dealt / weight_sum, blocks / weight_sum,
            distance_sum / distance_weight if distance_weight else 0.0,
            min(1.0, (last_us - first_us) / _LOOKBACK_US),
        )
        self._query = StyleQuery(*self._roles, fingerprint)
        return self._query

    def observe(self, battle: BattleState | None, slot: int, supports, guest_us: int | None) -> StyleQuery | None:
        return self.query() if self.update(battle, slot, supports, guest_us) else None


@dataclass(frozen=True, slots=True)
class _Episode:
    query: StyleQuery
    source: str
    action: int
    outcome: float


def _episode(row) -> _Episode:
    if not isinstance(row, dict):
        raise ValueError("Style episode must be an object")
    source, action, outcome = row.get("source"), row.get("action"), row.get("outcome")
    opponent, own = row.get("opponent"), row.get("own")
    opponent_support, own_support = row.get("opponent_support"), row.get("own_support")
    fingerprint = row.get("fingerprint")
    if (not isinstance(source, str) or not 0 < len(source.strip()) <= 128 or source != source.strip()
            or type(action) is not int or not 0 <= action < _CONTROL_COUNT
            or type(outcome) not in (int, float) or not -1 <= outcome <= 1
            or any(type(role) is not int or not 1 <= role <= 14 for role in (opponent, own))
            or any(role is not None and _support(role) is None for role in (opponent_support, own_support))
            or not isinstance(fingerprint, list) or len(fingerprint) != STYLE_FINGERPRINT_WIDTH
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in fingerprint)):
        raise ValueError("Style episode has malformed roles, fingerprint or outcome")
    if not any(fingerprint[_ACTION]) or not any(fingerprint[_RANGE]):
        raise ValueError("Style episode does not contain an observed action and range sample")
    return _Episode(StyleQuery(opponent, opponent_support, own, own_support, tuple(fingerprint)),
                    source, action, float(outcome))


def _read_only(data, dtype) -> np.ndarray:
    array = np.asarray(data, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True)
class _NeighborGroup:
    matrix: np.ndarray
    action_norm: np.ndarray
    transition_norm: np.ndarray
    roles: np.ndarray
    episodes: tuple[_Episode, ...]

    @classmethod
    def build(cls, episodes: tuple[_Episode, ...]) -> _NeighborGroup:
        matrix = _read_only([episode.query.fingerprint for episode in episodes], np.float32)
        roles = _read_only([
            (q.opponent_support if q.opponent_support is not None else -1, q.own,
             q.own_support if q.own_support is not None else -1)
            for q in (episode.query for episode in episodes)
        ], np.int16)
        return cls(matrix, _read_only(np.linalg.norm(matrix[:, _ACTION], axis=1), np.float32),
                   _read_only(np.linalg.norm(matrix[:, _TRANSITION], axis=1), np.float32), roles, episodes)

    def similarities(self, query: StyleQuery) -> np.ndarray:
        vector = np.asarray(query.fingerprint, dtype=np.float32)
        action = vector[_ACTION]
        transition = vector[_TRANSITION]
        action_sim = np.einsum("ij,j->i", self.matrix[:, _ACTION], action) / np.maximum(
            1e-8, self.action_norm * np.linalg.norm(action))
        transition_norm = np.linalg.norm(transition)
        if transition_norm > 0:
            transition_sim = np.einsum("ij,j->i", self.matrix[:, _TRANSITION], transition) / np.maximum(
                1e-8, self.transition_norm * transition_norm)
        else:
            transition_sim = np.where(self.transition_norm == 0, action_sim, 0.0)
        range_sim = 1.0 - np.minimum(1.0, np.abs(self.matrix[:, _RANGE] - vector[_RANGE]).sum(axis=1) / 2)
        motion_sim = 1.0 - np.minimum(1.0, np.abs(self.matrix[:, _MOTION] - vector[_MOTION]).sum(axis=1) / 2)
        stats_sim = 1.0 - np.abs(self.matrix[:, _STATS] - vector[_STATS]).mean(axis=1)
        role_match = np.full(len(self.episodes), 0.91, dtype=np.float32)
        role_match += 0.03 * (self.roles[:, 1] == query.own)
        if query.opponent_support is not None:
            role_match += 0.045 * (self.roles[:, 0] == query.opponent_support)
        if query.own_support is not None:
            role_match += 0.015 * (self.roles[:, 2] == query.own_support)
        return np.clip(role_match * (
            0.54 * action_sim + 0.24 * transition_sim + 0.10 * range_sim + 0.07 * motion_sim + 0.05 * stats_sim
        ), 0, 1)


def _empty_vector() -> torch.Tensor:
    return torch.zeros(STYLE_WIDTH, dtype=torch.float32, device="cpu")


@dataclass(frozen=True, slots=True)
class StyleIndex:
    digest: str
    _groups: Mapping[int, _NeighborGroup]

    @property
    def schema(self) -> str:
        return STYLE_SCHEMA

    @classmethod
    def load(cls, path: str | Path) -> StyleIndex:
        with Path(path).open("rb") as stream:
            raw = stream.read(_MAX_FILE_BYTES + 1)
        if len(raw) > _MAX_FILE_BYTES:
            raise ValueError("Style index exceeds its size limit")
        data = json.loads(raw)
        if (not isinstance(data, dict) or data.get("schema") != STYLE_SCHEMA
                or not isinstance(data.get("episodes"), list) or len(data["episodes"]) > _MAX_FILE_EPISODES):
            raise ValueError("Unsupported style index schema or episode count")
        by_character = defaultdict(lambda: defaultdict(list))
        for row in data["episodes"]:
            episode = _episode(row)
            source_samples = by_character[episode.query.opponent][episode.source]
            if len(source_samples) < _MAX_SOURCE_EPISODES:
                source_samples.append(episode)

        groups = {}
        for character, sources in by_character.items():
            ordered = [sources[source] for source in sorted(sources)]
            balanced = tuple(
                rows[depth] for depth in range(_MAX_SOURCE_EPISODES) for rows in ordered if depth < len(rows)
            )[:_MAX_CHARACTER_EPISODES]
            groups[character] = _NeighborGroup.build(balanced)
        return cls(sha256(raw).hexdigest(), MappingProxyType(groups))

    def lookup(self, query: StyleQuery | None) -> torch.Tensor:
        group = self._groups.get(query.opponent) if query is not None else None
        if group is None:
            return _empty_vector()
        scores = group.similarities(query)
        cutoff = max(_MIN_SIMILARITY, float(scores.max()) - _NEIGHBOR_SCORE_BAND)
        source_counts: Counter[str] = Counter()
        outcomes = defaultdict(dict)
        similarities = []
        for index in np.argsort(-scores, kind="stable"):
            similarity = float(scores[index])
            if similarity < cutoff or len(similarities) >= _MAX_NEIGHBORS:
                break
            episode = group.episodes[index]
            if source_counts[episode.source] >= 2 or episode.source in outcomes[episode.action]:
                continue
            source_counts[episode.source] += 1
            outcomes[episode.action][episode.source] = similarity, episode.outcome
            similarities.append(similarity)
        if len(source_counts) < _MIN_INDEPENDENT_SOURCES:
            return _empty_vector()

        means = [0.0] * _CONTROL_COUNT
        evidence = [0.0] * _CONTROL_COUNT
        for action, samples in outcomes.items():
            if len(samples) < _MIN_ACTION_SOURCES:
                continue
            picked = tuple(samples.values())
            means[action] = sum(score * score * outcome for score, outcome in picked) / sum(
                score * score for score, _ in picked)
            evidence[action] = min(1.0, len(samples) / 6)
        if not any(evidence):
            return _empty_vector()
        similarity = sum(similarities) / len(similarities)
        support = min(1.0, len(source_counts) / 8)
        confidence = similarity * support
        return torch.tensor([confidence, similarity, support, *means, *evidence], dtype=torch.float32, device="cpu")


def _file_stamp(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=4)
def _load_stamped(path: Path, stamp: tuple[int, int, int, int]) -> StyleIndex:
    index = StyleIndex.load(path)
    if _file_stamp(path) != stamp:
        raise OSError("Style index changed while loading")
    return index


def style_index_from_env() -> StyleIndex | None:
    """Load or reuse the immutable index named by the environment."""
    name = os.environ.get(STYLE_INDEX_ENV)
    if not name:
        return None
    path = Path(name).expanduser().resolve()
    stamp = _file_stamp(path)
    try:
        return _load_stamped(path, stamp)
    except OSError:
        updated = _file_stamp(path)
        if updated == stamp:
            raise
        return _load_stamped(path, updated)


class ArenaStyleMemory:
    """Track current strategy and look up new evidence at most twice a guest second."""

    def __init__(self, index: StyleIndex | None):
        self.index = index
        self._trace = StyleTrace()
        self._last_lookup_us: int | None = None
        self._cached = _empty_vector()

    @property
    def latest_query(self) -> StyleQuery | None:
        """Return the current pre-action fingerprint for a corpus producer."""
        return self._trace.query()

    def observe(self, battle: BattleState | None, slot: int, supports, guest_us: int | None) -> torch.Tensor:
        epoch = self._trace.epoch
        valid = self._trace.update(battle, slot, supports, guest_us)
        if self._trace.epoch != epoch:
            self._last_lookup_us = None
            self._cached = _empty_vector()
        if not valid or self.index is None:
            return _empty_vector()
        if self._last_lookup_us is None or guest_us - self._last_lookup_us >= _LOOKUP_INTERVAL_US:
            self._last_lookup_us = guest_us
            self._cached = self.index.lookup(self.latest_query)
        return self._cached.clone()
