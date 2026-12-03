"""Learn a bounded quake-versus-approach choice from matched native branches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import dist, expm1, isfinite, log
import os
from pathlib import Path
import re
import tempfile


_VERSION = 2
_SAME_OPPONENT_VERSION = 3
_CLOSING_SPEED_VERSION = 4
_ACTION_CLASS_VERSION = 5
_POLICY_VERSION = 4
_HISTORY = 6
_FEATURE_COUNT = 33
_MACROS = 13
_QUAKE = 0
_APPROACH = 1
_ROUND_HP_MARGIN = 500
_QUAKE_BUTTONS = frozenset(("down", "triangle"))
_QUAKE_FEATURES = (0, 1, 0, 0, 0, 1, 0, 0, 0, 0)
_HIT_REACTIONS = frozenset((18, 20, 22, 23))
_RADII = (0.25, 0.40, 0.55, 0.70, 0.85)
_SEPARATIONS = (0.10, 0.20, 0.30)
_DISTANCE_RANGE = (1.67, 6.5)
_SUPPORT_BOUNDS = ((0.835, 3.25), (-1, 1), (0, 1.5), (0, 0.65), (0, 0.8), (0, 0.75), (0, 0.35), (0, 0.65))
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _digest(value):
    return type(value) is str and _SHA256.fullmatch(value) is not None


def _finite_number(value):
    return type(value) in (int, float) and -float("inf") < value < float("inf")


def _native_round_result(row: dict, key: str) -> tuple[bool, int]:
    result = row[f"{key}_result"]
    if type(result) is not dict:
        raise ValueError("Expected a native round result object")
    winner, hp, elapsed = (result[field] for field in ("native_winner", "ending_hp", "elapsed_us"))
    if type(winner) is not int or winner not in (0, 1) or row[f"{key}_won"] is not (winner == 0):
        raise ValueError("Native winner and round victory disagree")
    if type(hp) is not int or not 0 <= hp <= 30_000 or type(elapsed) is not int or elapsed <= 0:
        raise ValueError("Native round result requires measured HP and positive guest time")
    source, hp_source = result["source"], result["ending_hp_source"]
    if not (
        (source == "stage_advanced" and winner == 0 and hp_source == "last_original_stage_sample")
        or (source == "survival_result" and hp_source == "native_result_sample")
    ):
        raise ValueError("Invalid native winner or ending HP evidence")
    return winner == 0, hp


def validate_branch_evidence(row: dict, *, round_outcome: bool) -> None:
    """Keep the comparison corpora separate and verify the native round preference."""
    continuation = row.get("continuation")
    if (continuation == "policy_round") != round_outcome:
        raise ValueError("Keep round-outcome and short-window comparisons in separate input files")
    if not round_outcome:
        return
    observed, chosen, preferred = (row[key] for key in ("observed", "chosen", "preferred"))
    if (
        row.get("branch") not in {"attack", "evasion"} or any(type(index) is not int or not 0 <= index < _MACROS
                                             for index in (observed, chosen, preferred))
        or chosen == preferred or observed not in (chosen, preferred)
    ):
        raise ValueError("Invalid round comparison action pair")
    if row["branch"] == "evasion":
        from neural_policy import _EVADE_LEFT, _EVADE_RIGHT

        alternative = preferred if observed == chosen else chosen
        if alternative not in {_EVADE_LEFT, _EVADE_RIGHT} or row.get("alternative_native_dodge") is not True:
            raise ValueError("Evasion comparison requires a verified native sidestep")
    observed_won, observed_hp = _native_round_result(row, "observed")
    alternative_won, alternative_hp = _native_round_result(row, "alternative")
    margin = row["margin_hp"]
    if type(margin) is not int or margin != abs(observed_hp - alternative_hp):
        raise ValueError("Round HP margin must match the measured ending HP values")
    if not (observed_won or alternative_won) or (observed_won and alternative_won and margin < _ROUND_HP_MARGIN):
        raise ValueError("Round comparison requires a sole winner or at least 500 HP between two victories")
    observed_better = observed_won if observed_won != alternative_won else observed_hp > alternative_hp
    if (preferred == observed) != observed_better:
        raise ValueError("Round preference disagrees with the measured native outcomes")


def _context(last_ids, frames, *, closing_speed_only: bool = False):
    """Use only observed timing, movement, distance and health before the input."""
    first, last = frames[0], frames[-1]
    if last_ids[3] != 2 or last[5] < 0.5 or not 0 <= last[29] <= 1:
        return None
    distance = expm1(last[29] * log(31))
    if not _DISTANCE_RANGE[0] <= distance <= _DISTANCE_RANGE[1]:
        return None
    enemy_action = last_ids[4]
    recent_damage = min(0.25, max(0.0, first[1] - last[1]))
    return (
        distance / 2,
        max(0.0, last[30]) if closing_speed_only else last[30],
        min(1.5, max(0.0, last[32] * 1.5)),
        0.65 if 54 <= enemy_action < 256 else 0.0,
        0.80 if enemy_action in _HIT_REACTIONS else 0.0,
        3 * recent_damage,
        0.35 * last[0],
        # A stationary cast and a cast after repositioning can have different follow-ups.
        0.65 * last[6],
    )


@dataclass(frozen=True, slots=True)
class DecisionAdapter:
    base_checkpoint_sha256: str
    radius: float
    separation: float
    approach: tuple[tuple[float, ...], ...]
    keep: tuple[tuple[float, ...], ...]
    same_opponent: bool = False
    closing_speed_only: bool = False
    same_action_class: bool = False

    @property
    def payload(self) -> dict:
        version = {
            (False, False, False): _VERSION,
            (True, False, False): _SAME_OPPONENT_VERSION,
            (True, True, False): _CLOSING_SPEED_VERSION,
            (True, True, True): _ACTION_CLASS_VERSION,
        }[self.same_opponent, self.closing_speed_only, self.same_action_class]
        return {
            "version": version,
            "base_checkpoint_sha256": self.base_checkpoint_sha256,
            "radius": self.radius,
            "separation": self.separation,
            "approach": [list(point) for point in self.approach],
            "keep": [list(point) for point in self.keep],
        }

    @classmethod
    def from_payload(cls, data: dict) -> DecisionAdapter:
        fields = {"version", "base_checkpoint_sha256", "radius", "separation", "approach", "keep"}
        if type(data) is not dict or data.keys() != fields:
            raise ValueError("Invalid decision adapter fields")
        if (type(data["version"]) is not int
                or data["version"] not in (_VERSION, _SAME_OPPONENT_VERSION, _CLOSING_SPEED_VERSION, _ACTION_CLASS_VERSION)
                or not _digest(data["base_checkpoint_sha256"])):
            raise ValueError("Invalid decision adapter version or base checkpoint digest")
        same_opponent = data["version"] >= _SAME_OPPONENT_VERSION
        closing_speed_only = data["version"] >= _CLOSING_SPEED_VERSION
        same_action_class = data["version"] == _ACTION_CLASS_VERSION
        bounds = (*_SUPPORT_BOUNDS, (1, 17)) if same_opponent else _SUPPORT_BOUNDS
        radius, separation = data["radius"], data["separation"]
        if not _finite_number(radius) or radius not in _RADII or not _finite_number(separation) or separation not in _SEPARATIONS:
            raise ValueError("Decision adapter thresholds are outside the calibrated grid")
        points = []
        for name in ("approach", "keep"):
            arm = data[name]
            if type(arm) is not list or not arm:
                raise ValueError("Decision adapter requires support for both actions")
            for point in arm:
                if (type(point) is not list or len(point) != len(bounds)
                        or any(not _finite_number(value) or not lower <= value <= upper
                               for value, (lower, upper) in zip(point, bounds))
                        or (closing_speed_only and point[1] < 0)
                        or (same_opponent and int(point[-1]) != point[-1])):
                    raise ValueError("Invalid decision adapter support point")
            points.append(tuple(sorted({tuple(float(value) if value else 0.0 for value in point) for point in arm})))
        return cls(data["base_checkpoint_sha256"], float(radius), float(separation), *points,
                   same_opponent, closing_speed_only, same_action_class)

    def _approach_wins(self, context: tuple[float, ...]) -> bool:
        def nearest(points):
            return min((dist(context, point) for point in points
                        if (not self.same_opponent or context[-1] == point[-1])
                        # The same opponent's startup and hit reaction need separate evidence.
                        and (not self.same_action_class or context[3:5] == point[3:5])), default=float("inf"))

        positive_distance = nearest(self.approach)
        if positive_distance > self.radius:
            return False
        negative_distance = nearest(self.keep)
        return isfinite(negative_distance) and negative_distance - positive_distance >= self.separation

    def choose(self, sequence, legal, action: int, baseline_buttons) -> int:
        if action != _QUAKE or not legal[_APPROACH] or _QUAKE_BUTTONS != frozenset(baseline_buttons):
            return action
        context = _context(sequence[-1].ids, tuple(frame.features for frame in sequence),
                           closing_speed_only=self.closing_speed_only)
        if context is not None and self.same_opponent:
            context = (*context, sequence[-1].ids[1])
        return _APPROACH if context is not None and self._approach_wins(context) else action


@dataclass(frozen=True, slots=True)
class _Example:
    context: tuple[float, ...]
    approach: bool


def _read_examples(
    path: Path, base_sha256: str, *, same_opponent: bool = False, round_outcome: bool = False,
    closing_speed_only: bool = False,
) -> tuple[dict[str, list[_Example]], int]:
    groups = defaultdict(list)
    seen = {}
    duplicates = 0
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if type(row) is not dict:
                    raise ValueError("Expected a comparison object")
                if row.get("event") != "policy_branch_comparison":
                    continue
                validate_branch_evidence(row, round_outcome=round_outcome)
                if row.get("branch") != "attack":
                    continue
                if row.get("observed") != _QUAKE or {row.get("chosen"), row.get("preferred")} != {_QUAKE, _APPROACH}:
                    continue
                if (any(type(row[key]) is not int for key in ("observed", "chosen", "preferred", "version"))
                        or row["version"] != _POLICY_VERSION or row["checkpoint_sha256"] != base_sha256):
                    raise ValueError("Comparison does not match the frozen timing checkpoint")
                source, fork = row["source_sha256"], row["fork_sha256"]
                if not _digest(source) or not _digest(fork):
                    raise ValueError("Invalid native opener or fork digest")
                ids, frames, mask = row["ids"], row["features"], row["legal"]
                if (type(ids) is not list or len(ids) != _HISTORY
                        or any(type(frame) is not list or len(frame) != 7
                               or any(type(value) is not int or not 0 <= value <= 256 for value in frame) for frame in ids)):
                    raise ValueError("Invalid recorded decision history")
                if (type(frames) is not list or len(frames) != _HISTORY
                        or any(type(frame) is not list or len(frame) != _FEATURE_COUNT
                               or any(not _finite_number(value) for value in frame) for frame in frames)):
                    raise ValueError("Invalid recorded decision features")
                if (type(mask) is not list or len(mask) != _MACROS or any(type(value) is not bool for value in mask)
                        or not mask[_QUAKE] or not mask[_APPROACH] or tuple(frames[-1][19:29]) != _QUAKE_FEATURES):
                    raise ValueError("Comparison is not between an emitted baseline quake and a legal approach")
                margin = row["margin_hp"]
                if not round_outcome and (not _finite_number(margin) or margin < 300):
                    raise ValueError("Comparison has no verified decisive HP margin")
                context = _context(ids[-1], frames, closing_speed_only=closing_speed_only)
                if context is None:
                    continue
                if any(not lower <= value <= upper for value, (lower, upper) in zip(context, _SUPPORT_BOUNDS)):
                    raise ValueError("Recorded decision is outside the adapter's feature bounds")
                if same_opponent:
                    enemy = ids[-1][1]
                    if enemy not in range(1, 18) or row.get("enemy") != enemy:
                        raise ValueError("Recorded opponent does not match the decision history")
                    context = (*context, enemy)
                example = _Example(context, row["preferred"] == _APPROACH)
                identity = (source, tuple(tuple(frame) for frame in ids),
                            tuple(tuple(round(value, 6) for value in frame) for frame in frames))
                if identity in seen:
                    if seen[identity] != example.approach:
                        raise ValueError("Conflicting outcomes for the same native decision")
                    duplicates += 1
                    continue
                seen[identity] = example.approach
                groups[source].append(example)
            except (KeyError, TypeError, OverflowError, ValueError) as exc:
                raise ValueError(f"Invalid branch comparison at {path}:{number}: {exc}") from exc
    return dict(groups), duplicates


def _support(base_sha256, examples, radius, separation, same_opponent=False, closing_speed_only=False,
             same_action_class=False):
    approach, keep = set(), set()
    for example in examples:
        (approach if example.approach else keep).add(example.context)
    return DecisionAdapter(base_sha256, radius, separation, tuple(sorted(approach)), tuple(sorted(keep)),
                           same_opponent, closing_speed_only, same_action_class)


def _fit(
    base_sha256: str, groups: dict[str, list[_Example]], *, same_opponent: bool = False, closing_speed_only: bool = False,
    same_action_class: bool = False,
) -> tuple[DecisionAdapter, dict]:
    sources = sorted(groups)
    sign_openers = {
        approach: sum(any(example.approach == approach for example in groups[source]) for source in sources)
        for approach in (True, False)
    }
    if min(sign_openers.values()) < 2:
        raise ValueError(
            "Need at least two independent openers supporting each action for leave-one-opener-out validation "
            f"(approach={sign_openers[True]}, keep={sign_openers[False]})"
        )
    best = None
    trials = []
    for radius, separation in product(_RADII, _SEPARATIONS):
        folds = []
        for heldout in sources:
            examples = (example for source in sources if source != heldout for example in groups[source])
            policy = _support(base_sha256, examples, radius, separation, same_opponent, closing_speed_only,
                              same_action_class)
            approach_tested, keep_tested, approach_selected, keep_switched = 0, 0, 0, 0
            for example in groups[heldout]:
                selected = policy._approach_wins(example.context)
                approach_tested += example.approach
                keep_tested += not example.approach
                approach_selected += selected and example.approach
                keep_switched += selected and not example.approach
            folds.append({
                "opener_sha256": heldout, "approach_tested": approach_tested, "keep_tested": keep_tested,
                "approach_selected": approach_selected, "keep_switched": keep_switched,
            })
        positive_openers = sum(fold["approach_selected"] > 0 for fold in folds)
        positives = sum(fold["approach_selected"] for fold in folds)
        mistakes = sum(fold["keep_switched"] for fold in folds)
        trial = {"radius": radius, "separation": separation, "positive_openers": positive_openers,
                 "approach_selected": positives, "keep_switched": mistakes}
        trials.append(trial)
        if not positives or mistakes:
            continue
        score = positive_openers, positives, -radius, separation
        if best is None or score > best[0]:
            best = score, radius, separation, folds
    if best is None:
        raise ValueError("No threshold selected a held-out approach without switching a known keep: "
                         + json.dumps(trials, separators=(",", ":")))
    _, radius, separation, folds = best
    fitted = _support(base_sha256, (example for rows in groups.values() for example in rows), radius, separation,
                      same_opponent, closing_speed_only, same_action_class)
    return fitted, {"leave_one_opener_out": folds, "threshold_trials": trials}


def _save_new(data, output: Path, torch) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--branch-decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--same-opponent", action="store_true", help="Require native branch evidence against the current opponent")
    parser.add_argument("--closing-speed-only", action="store_true",
                        help="Calibrate distance closure within one opponent without scoring separation speed")
    parser.add_argument("--same-action-class", action="store_true",
                        help="Require relevant examples of both actions from the same opponent activity")
    parser.add_argument("--branch-round-outcome", action="store_true", help="Fit from a separate corpus of native round outcomes")
    opts = parser.parse_args()
    if opts.closing_speed_only and not opts.same_opponent:
        parser.error("--closing-speed-only requires --same-opponent")
    if opts.same_action_class and not opts.closing_speed_only:
        parser.error("--same-action-class requires --closing-speed-only")
    checkpoint, output = opts.checkpoint.resolve(strict=True), opts.output.resolve()
    if output.exists():
        parser.error("Choose a new checkpoint path")
    raw = checkpoint.read_bytes()
    base_sha256 = sha256(raw).hexdigest()
    state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    if (type(state) is not dict or state.get("version") != _POLICY_VERSION or "decision_adapter" in state
            or type(state.get("updates")) is not int or state["updates"] < 1):
        raise ValueError("Start with an unadapted trained timing-observation checkpoint")
    groups, duplicates = _read_examples(
        opts.branch_decisions.resolve(strict=True), base_sha256,
        same_opponent=opts.same_opponent, round_outcome=opts.branch_round_outcome,
        closing_speed_only=opts.closing_speed_only,
    )
    fitted, report = _fit(base_sha256, groups, same_opponent=opts.same_opponent,
                          closing_speed_only=opts.closing_speed_only, same_action_class=opts.same_action_class)
    adapter = DecisionAdapter.from_payload(fitted.payload)
    _save_new({**state, "decision_adapter": adapter.payload}, output, torch)
    print(json.dumps({
        "checkpoint": str(output), "base_generation": state["updates"], "base_checkpoint_sha256": base_sha256,
        "examples": sum(map(len, groups.values())), "duplicate_decisions": duplicates,
        "radius": adapter.radius, "separation": adapter.separation, "same_opponent": adapter.same_opponent, **report,
        **({"closing_speed_only": True} if opts.closing_speed_only else {}),
        **({"same_action_class": True} if opts.same_action_class else {}),
        **({"branch_corpus": "policy_round"} if opts.branch_round_outcome else {}),
    }), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
