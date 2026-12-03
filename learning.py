"""A CPU-only contextual bandit for Survival and netplay."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

from policy import InputAction, Observation


_WINDOW = 0.45
_MAX_WINDOW = 1.25
_REPEAT_INTERVAL = 1.8
_MIN_SAMPLES = 10
_MIN_MARGIN = 0.015
_VERSION = 1
_ACTIONS = frozenset({"approach", "retreat", "reposition", "guard", "evade", "attack"})
_PASSTHROUGH = frozenset({"neutral", "wait", "support", "ukemi"})
_ZONES = frozenset({"near", "mid", "far"})
_THREATS = frozenset({"quiet", "melee", "projectile", "unblockable"})
_SITUATIONS = frozenset({"open", "pressure", "opportunity"})

_Context = tuple[str, str, str]
_Key = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class LearningStats:
    samples: int
    rounds: int
    contexts: int
    matches: int = 0


@dataclass(slots=True)
class _Estimate:
    count: int = 0
    reward: float = 0.0
    squared_reward: float = 0.0

    def add(self, reward: float) -> None:
        self.count += 1
        self.reward += reward
        self.squared_reward += reward * reward

    def mean_and_error(self) -> tuple[float, float]:
        mean = self.reward / self.count
        variance = max(0.0, self.squared_reward / self.count - mean * mean)
        return mean, math.sqrt(variance / self.count)


@dataclass(slots=True)
class _Sample:
    key: _Key
    character: str
    enemy: str | None
    started_at: float
    self_hp: float
    enemy_hp: float
    lowest_self_hp: float
    lowest_enemy_hp: float

    def reward(self) -> float:
        return (self.enemy_hp - self.lowest_enemy_hp) - (self.self_hp - self.lowest_self_hp)


def _health(observation: Observation) -> tuple[float, float] | None:
    own, enemy = observation.self_hp, observation.opponent_hp
    if own is None or enemy is None or not (0.0 <= own <= 1.0 and 0.0 <= enemy <= 1.0):
        return None
    return own, enemy


def _context(observation: Observation) -> _Context | None:
    distance = observation.distance
    if distance is None or not 0.0 <= distance <= 1.0 or not observation.confidence >= 0.65:
        return None
    zone = "near" if distance < 0.26 else "mid" if distance < 0.62 else "far"
    threat = observation.incoming_threat
    if threat not in _THREATS:
        threat = "melee" if threat in {"attack", "unknown"} else "quiet"
    if observation.hit_confirmed or observation.opponent_recovering:
        situation = "opportunity"
    else:
        situation = "pressure" if observation.opponent_approaching else "open"
    return zone, threat, situation


def _choices(
    observation: Observation, context: _Context, baseline: InputAction
) -> dict[str, InputAction]:
    zone, threat, situation = context
    baseline_name = baseline.name if baseline.name in _ACTIONS else "attack"
    candidates = {baseline_name: baseline}
    if threat == "unblockable":
        return candidates

    if threat != "quiet":
        side = "left" if observation.lateral_direction < 0 else "right"
        candidates.setdefault("evade", InputAction("evade", (side, "cross"), duration=0.085))
        if threat == "melee":
            candidates.setdefault("guard", InputAction("guard", ("cross",), duration=0.12))
    elif zone == "far":
        candidates.setdefault("approach", InputAction("approach", ("up",), duration=0.15))
    elif situation != "opportunity":
        candidates.setdefault("retreat", InputAction("retreat", ("down",), duration=0.14))
        if zone == "near":
            candidates.setdefault("guard", InputAction("guard", ("cross",), duration=0.10))
        if zone == "mid":
            candidates.setdefault("approach", InputAction("approach", ("up",), duration=0.15))
    return candidates


class SurvivalLearner:
    """Compare short-horizon rewards for shared combat choices.

    Survival updates as samples arrive. Netplay buffers samples until a
    verified match completion. Play mode is read-only and never explores.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        mode: str = "play",
        seed: int | None = None,
        epsilon: float = 0.08,
    ) -> None:
        if mode not in {"survival", "netplay", "play"}:
            raise ValueError(f"Unknown learning mode: {mode!r}")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("Exploration probability must be between zero and one")
        self.path = Path(path) if path is not None else None
        self.mode = mode
        self.training = mode != "play"
        self._rng = random.Random(seed)
        self._epsilon = epsilon
        self._table: dict[_Key, _Estimate] = {}
        self._rounds = 0
        self._samples = 0
        self._matches = 0
        self._dirty = False
        self._match_open = False
        self._match_table: dict[_Key, _Estimate] = {}
        self._match_rounds = 0
        self._pending: _Sample | None = None
        self._last_credited: dict[tuple[str, str | None, _Key], float] = {}
        self._baseline: InputAction | None = None
        self._selected: InputAction | None = None
        self._selected_until = 0.0
        if self.path is not None and self.path.exists():
            self._load(self.path)

    @property
    def stats(self) -> LearningStats:
        return LearningStats(
            self._samples, self._rounds, len({key[:3] for key in self._table}), self._matches,
        )

    def decide(
        self,
        observation: Observation,
        character: str,
        enemy: str | None,
        default: InputAction,
        now: float,
    ) -> InputAction:
        """Choose once for each input pulse produced by the underlying policy."""
        if observation.phase != "battle":
            self._baseline = None
            self._selected = None
            return default
        if self.mode == "netplay" and not self._match_open:
            return default
        if default is self._baseline and self._selected is not None:
            if self._selected is default or now < self._selected_until:
                return self._selected
            self._selected = InputAction("neutral")
            self._selected_until = math.inf
            return self._selected

        self._baseline = default
        self._selected = default
        if (self.training and self._pending is not None) or (not self.training and not self._table):
            return default
        context = _context(observation)
        if default.name in _PASSTHROUGH or default.duration < 0.05 or context is None:
            return default
        health = _health(observation)
        if self.training and health is None:
            return default

        candidates = _choices(observation, context, default)
        baseline_name = next(iter(candidates))
        name = self._select(context, candidates, baseline_name)
        key = (*context, name)
        if self.training and now - self._last_credited.get((character, enemy, key), -math.inf) < _REPEAT_INTERVAL:
            return default
        if name != baseline_name:
            chosen = candidates[name]
            self._selected = InputAction(
                chosen.name,
                chosen.buttons,
                chosen.analog_x,
                chosen.analog_y,
                min(default.duration, chosen.duration),
            )
            self._selected_until = now + self._selected.duration

        if self.training:
            assert health is not None
            own, opponent = health
            self._pending = _Sample(key, character, enemy, now, own, opponent, own, opponent)
        return self._selected

    def _select(
        self, context: _Context, choices: dict[str, InputAction], baseline: str
    ) -> str:
        alternatives = tuple(choice for choice in choices if choice != baseline)
        if not alternatives:
            return baseline
        if self.training and self._rng.random() < self._epsilon:
            return self._rng.choice(alternatives)
        reference = self._table.get((*context, baseline))
        if reference is None or reference.count < _MIN_SAMPLES:
            return baseline
        base_mean, base_error = reference.mean_and_error()
        best, best_margin = baseline, _MIN_MARGIN
        for choice in alternatives:
            estimate = self._table.get((*context, choice))
            if estimate is None or estimate.count < _MIN_SAMPLES:
                continue
            mean, error = estimate.mean_and_error()
            margin = mean - base_mean - 1.64 * math.hypot(error, base_error)
            if margin > best_margin:
                best, best_margin = choice, margin
        return best

    def observe(self, observation: Observation, now: float) -> None:
        """Close a reward window from fresh health samples in the same fight."""
        sample = self._pending
        if not self.training or sample is None:
            return
        health = _health(observation)
        if observation.phase != "battle" or health is None or now - sample.started_at > _MAX_WINDOW:
            self._pending = None
            return
        own, opponent = health
        if own - sample.lowest_self_hp > 0.10 or opponent - sample.lowest_enemy_hp > 0.10:
            self._pending = None
            return
        sample.lowest_self_hp = min(sample.lowest_self_hp, own)
        sample.lowest_enemy_hp = min(sample.lowest_enemy_hp, opponent)
        if now - sample.started_at >= _WINDOW:
            self._record(sample, sample.reward(), now)

    def end_round(self, won: bool | None, now: float | None = None) -> None:
        """Finish a round and discard any unresolved reward window."""
        now = time.monotonic() if now is None else now
        if (self.mode == "survival" or self._match_open) and won is not None:
            if self.mode == "netplay":
                self._match_rounds += 1
            else:
                self._rounds += 1
                self._dirty = True
            sample = self._pending
            if sample is not None and 0.05 <= now - sample.started_at <= _MAX_WINDOW:
                bonus = 0.08 if won else -0.08
                self._record(sample, max(-1.0, min(1.0, sample.reward() + bonus)), now)
        self._reset_round()

    def _reset_round(self) -> None:
        self._pending = None
        self._last_credited.clear()
        self._baseline = None
        self._selected = None

    def _record(self, sample: _Sample, reward: float, now: float) -> None:
        if self.mode == "netplay":
            self._match_table.setdefault(sample.key, _Estimate()).add(reward)
        else:
            self._table.setdefault(sample.key, _Estimate()).add(reward)
            self._samples += 1
            self._dirty = True
        self._last_credited[(sample.character, sample.enemy, sample.key)] = now
        self._pending = None

    def begin_match(self) -> bool:
        """Start collecting for one netplay match."""
        if self.mode != "netplay" or self._match_open:
            return False
        self._match_open = True
        return True

    def finish_match(self) -> int:
        """Commit observed netplay samples after the caller verifies a result."""
        if not self._match_open:
            return 0
        samples = sum(estimate.count for estimate in self._match_table.values())

        table = self._table.copy()
        for key, delta in self._match_table.items():
            current = table.get(key)
            table[key] = delta if current is None else _Estimate(
                current.count + delta.count,
                current.reward + delta.reward,
                current.squared_reward + delta.squared_reward,
            )
        rounds = self._rounds + self._match_rounds
        matches = self._matches + 1
        if self.path is not None:
            self._write(self.path, table, rounds, matches)

        self._table = table
        self._rounds = rounds
        self._samples += samples
        self._matches = matches
        self.abort_match()
        return samples

    def abort_match(self) -> None:
        """Discard all queued samples from an incomplete netplay match."""
        if self.mode == "netplay":
            self._match_open = False
            self._match_table.clear()
            self._match_rounds = 0
            self._reset_round()

    def save(self) -> bool:
        """Atomically replace the model after new Survival data has been learned."""
        path = self.path
        if self.mode != "survival" or path is None or not self._dirty:
            return False
        self._write(path, self._table, self._rounds, self._matches)
        self._dirty = False
        return True

    @staticmethod
    def _write(path: Path, table: dict[_Key, _Estimate], rounds: int, matches: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": _VERSION,
            "rounds": rounds,
            "matches": matches,
            "table": [
                [*key, estimate.count, estimate.reward, estimate.squared_reward]
                for key, estimate in sorted(table.items())
            ],
        }
        pending_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                encoding="utf-8", delete=False,
            ) as output:
                pending_path = Path(output.name)
                json.dump(data, output, separators=(",", ":"), allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(pending_path, path)
        finally:
            if pending_path is not None:
                pending_path.unlink(missing_ok=True)

    def _load(self, path: Path) -> None:
        try:
            with path.open(encoding="utf-8") as source:
                data = json.load(source)
            if type(data) is not dict or type(data.get("version")) is not int or data["version"] != _VERSION:
                raise ValueError("unsupported model version")
            rounds, matches, rows = data.get("rounds"), data.get("matches", 0), data.get("table")
            capacity = len(_ZONES) * len(_THREATS) * len(_SITUATIONS) * len(_ACTIONS)
            if (
                type(rounds) is not int or rounds < 0 or type(matches) is not int or matches < 0
                or type(rows) is not list or len(rows) > capacity
            ):
                raise ValueError("invalid model totals")
            table: dict[_Key, _Estimate] = {}
            for row in rows:
                if type(row) is not list or len(row) != 7:
                    raise ValueError("invalid model row")
                zone, threat, situation, action, count, reward, squared_reward = row
                key = (zone, threat, situation, action)
                if (
                    zone not in _ZONES or threat not in _THREATS
                    or situation not in _SITUATIONS or action not in _ACTIONS or key in table
                    or type(count) is not int or count <= 0
                    or type(reward) not in (int, float) or type(squared_reward) not in (int, float)
                    or not math.isfinite(reward) or not math.isfinite(squared_reward)
                    or abs(reward) > count + 1e-9 or not 0 <= squared_reward <= count + 1e-9
                    or reward * reward / count > squared_reward + 1e-9
                ):
                    raise ValueError("invalid model statistics")
                table[key] = _Estimate(count, reward, squared_reward)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Cannot load combat model {path}: {exc}") from exc
        self._table = table
        self._rounds = rounds
        self._matches = matches
        self._samples = sum(estimate.count for estimate in table.values())
