"""Grade frozen policies from mirrored Ad Hoc duels and repeated fixed Challenge runs."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from math import comb, isfinite
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile


REQUIRED_MIRRORS = 12
REQUIRED_FIXED_RUNS = 3
ALPHA = 0.05
_LABELS = ("candidate", "incumbent")
_FIXED_PROTOCOL = ("roster_sha256", "engine_sha256", "game_sha256", "inference",
                   "native_opener_skip", "native_transition_skip", "round_memory")


def _read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def _pin(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _fixed_result(data, digest):
    if not isinstance(data, dict) or (
        data.get("checkpoint_sha256") != digest or data.get("status") != "complete"
        or data.get("health_carry") is not True or data.get("stage_retries") != 0
        or data.get("stages_requested") != 30
    ):
        return None
    wins, losses, stages = (data.get(name) for name in ("wins", "losses", "stages"))
    if (
        type(wins) is not int or not 0 <= wins <= 30
        or type(losses) is not int or losses != int(wins < 30)
        or not isinstance(stages, list) or len(stages) != wins + losses
        or any(name not in data for name in _FIXED_PROTOCOL)
    ):
        return None
    route, elapsed = {}, 0.0
    for number, stage in enumerate(stages, 1):
        if not isinstance(stage, dict) or (
            stage.get("stage") != number or stage.get("native_fight_observed") is not True
            or stage.get("outcome") != ("win" if number <= wins else "loss")
            or stage.get("route_entry") != ("initial_snapshot" if number == 1 else "native_advance")
            or stage.get("source") != ("survival_result" if number == len(stages) else "stage_advanced")
        ):
            return None
        clock = stage.get("game_seconds"), stage.get("native_opener_guest_elapsed_seconds")
        if any(type(value) not in (float, int) or not isfinite(value) or value < 0 for value in clock):
            return None
        elapsed += sum(clock)
        if number <= wins:
            route[number] = elapsed
    return wins, route, tuple(data[name] for name in _FIXED_PROTOCOL)


def _read_mirror(data, incumbent, candidate):
    if not isinstance(data, dict) or (
        data.get("version") != 1 or data.get("state") != "complete" or data.get("training_rollouts") != 0
        or data.get("backend") != "NULL" or data.get("inference") != "sample" or data.get("temperature") != 1.0
        or data.get("wins_required") != 2
    ):
        return None
    checkpoints, legs = data.get("checkpoints"), data.get("legs")
    if not isinstance(checkpoints, dict) or not isinstance(legs, list) or len(legs) != 2:
        return None
    for label, digest in zip(_LABELS, (candidate, incumbent), strict=True):
        model = checkpoints.get(label)
        if not isinstance(model, dict) or model.get("sha256") != digest:
            return None
    if not all(isinstance(leg, dict) for leg in legs):
        return None
    teams = legs[0].get("teams")
    seed = legs[0].get("seed")
    if (
        type(seed) is not int or not isinstance(teams, list) or len(teams) != 2
        or any(not isinstance(team, list) or len(team) != 2
               or any(type(role) is not int or not 1 <= role <= 16 for role in team) for team in teams)
        or legs[1].get("seed") != seed or legs[1].get("teams") != teams
    ):
        return None
    count = dict.fromkeys((*_LABELS, "draw"), 0)
    for leg, seats in zip(legs, (_LABELS, _LABELS[::-1]), strict=True):
        rounds = leg.get("rounds")
        if (leg.get("state") != "complete" or leg.get("seats") != list(seats)
                or not isinstance(rounds, list) or not rounds):
            return None
        leg_wins = dict.fromkeys(_LABELS, 0)
        for item in rounds:
            if (not isinstance(item, dict) or item.get("verified") is not True
                    or item.get("outcome") not in ("knockout", "finish", "timeout")
                    or type(item.get("policy_seed")) is not int
                    or not isinstance(item.get("sampled_action_counts"), list)
                    or len(item["sampled_action_counts"]) != 2
                    or any(not isinstance(counts, dict) or not counts
                           or any(type(count) is not int or count <= 0 for count in counts.values())
                           for counts in item["sampled_action_counts"])):
                return None
            winner, seat = item.get("winner"), item.get("winner_seat")
            if item.get("draw") is True and winner is None and seat is None:
                if item["outcome"] != "timeout":
                    return None
                count["draw"] += 1
            elif type(seat) is int and seat in (0, 1) and winner == seats[seat]:
                count[winner] += 1
                leg_wins[winner] += 1
            else:
                return None
        winner = leg.get("winner")
        if (leg.get("wins") != leg_wins or winner not in _LABELS
                or leg_wins[winner] != data.get("wins_required")
                or leg_wins[winner] <= leg_wins[_LABELS[1 - _LABELS.index(winner)]]):
            return None
    return seed, count


def _benchmark_times(champion_runs, candidate_runs):
    if not champion_runs or not candidate_runs:
        return None
    depth = min(item[0] for item in (*champion_runs, *candidate_runs))
    if depth < 1:
        return None
    return {
        "stage": depth,
        "incumbent_median_guest_seconds": median(item[1][depth] for item in champion_runs),
        "candidate_median_guest_seconds": median(item[1][depth] for item in candidate_runs),
    }


def qualify(incumbent, candidates, fixed_paths, duel_paths):
    fixed = defaultdict(list)
    for path in fixed_paths:
        data = _read(path)
        for digest in (incumbent, *candidates):
            result = _fixed_result(data, digest)
            if result is not None:
                fixed[digest].append(result)
    raw_duels = [_read(path) for path in duel_paths]
    champion_runs = fixed[incumbent]
    reports = {}
    for candidate in candidates:
        by_seed = {}
        for data in raw_duels:
            pairing = _read_mirror(data, incumbent, candidate)
            if pairing is not None:
                seed, count = pairing
                by_seed.setdefault(seed, count)
        blocks = tuple(by_seed.values())
        positive = sum(count["candidate"] > count["incumbent"] for count in blocks)
        negative = sum(count["candidate"] < count["incumbent"] for count in blocks)
        decisive = positive + negative
        p_value = sum(comb(decisive, n) for n in range(positive, decisive + 1)) / 2**decisive
        rounds = sum(sum(count.values()) for count in blocks)
        win_rate = (sum(count["candidate"] + 0.5 * count["draw"] for count in blocks) / rounds
                    if rounds else None)
        candidate_runs = fixed[candidate]
        compatible = bool(champion_runs and candidate_runs) and all(
            row[2] == champion_runs[0][2] for row in (*champion_runs, *candidate_runs)
        )
        champion_median = median(item[0] for item in champion_runs) if champion_runs else None
        candidate_median = median(item[0] for item in candidate_runs) if candidate_runs else None
        timing = _benchmark_times(champion_runs, candidate_runs) if compatible else None
        enough_fixed = min(len(champion_runs), len(candidate_runs)) >= REQUIRED_FIXED_RUNS and compatible
        qualified = (
            len(blocks) >= REQUIRED_MIRRORS and win_rate > 0.5 and p_value < ALPHA / len(candidates)
            and enough_fixed and candidate_median >= champion_median
        )
        reports[candidate] = {
            "state": "qualified" if qualified else ("graded" if enough_fixed and len(blocks) >= REQUIRED_MIRRORS
                                                    else "pending"),
            "mirrored_blocks": len(blocks), "verified_rounds": rounds, "candidate_round_win_rate": win_rate,
            "candidate_block_wins": positive, "incumbent_block_wins": negative,
            "tied_blocks": len(blocks) - decisive, "one_sided_p": p_value,
            "fixed_runs": len(candidate_runs), "fixed_wins": [run[0] for run in candidate_runs],
            "fixed_median_wins": candidate_median, "fixed_protocol_compatible": compatible,
            "same_stage_timing": timing,
        }
    eligible = [digest for digest, result in reports.items() if result["state"] == "qualified"]
    eligible.sort(key=lambda digest: (
        -reports[digest]["candidate_round_win_rate"], -reports[digest]["fixed_median_wins"],
        (reports[digest]["same_stage_timing"] or {}).get("candidate_median_guest_seconds", float("inf")),
        digest,
    ))
    return {
        "incumbent": incumbent, "incumbent_fixed_wins": [item[0] for item in champion_runs],
        "required_mirrored_blocks": REQUIRED_MIRRORS, "required_fixed_runs_per_model": REQUIRED_FIXED_RUNS,
        "one_sided_threshold": ALPHA / len(candidates), "candidates": reports,
        "qualified_candidate": eligible[0] if eligible else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--fixed-root", type=Path, action="append", required=True)
    parser.add_argument("--duel-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    incumbent = _pin(args.incumbent)
    candidates = {_pin(path): str(path) for path in args.candidate}
    if incumbent in candidates or len(candidates) != len(args.candidate):
        parser.error("Checkpoint digests must be distinct")
    result = qualify(
        incumbent, candidates,
        sorted(path for root in args.fixed_root for path in root.glob("gen-*/rep-*/result.json")),
        sorted(path for root in args.duel_root for path in root.glob("gen-*/block-*/try-*/receipt.json")),
    )
    result["checkpoints"] = {incumbent: str(args.incumbent), **candidates}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(args.output)


if __name__ == "__main__":
    main()
