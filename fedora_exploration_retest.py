"""Retest exploratory Arena tactics in isolated frozen native matches."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass, fields
from hashlib import file_digest, sha256
import json
from math import dist, isfinite
from pathlib import Path
import random
import socket
import subprocess
import sys

from fedora_arena_exploration import CLIP_SCHEMA, ROUND_SCHEMA, native_trace_row
from fedora_guard_telemetry import confirmed_guard_contact
from fedora_selfplay import atomic_json, run_pair
from fedora_selfplay_policy import ARENA_CONTROL_ACTIONS, SelfPlayBout
from game_state import Fighter


RETEST_SCHEMA = "indexai-arena-exploration-retest-v1"
HISTORY_SCHEMA = "indexai-approved-exploratory-history-v1"
MIN_REPRODUCTIONS = 2
_MAX_ACTION_GAP_US = 400_000
_CAUSAL_WINDOW_US = 1_200_000
_OPENER_US = 750_000
_FIGHTER_FIELDS = tuple(field.name for field in fields(Fighter))
_OFFENSE = frozenset(("square", "triangle", "circle", "ltrigger", "rtrigger"))
_ATTACK_CHANNELS = tuple(frozenset(intent.pulse + intent.press) for intent in ARENA_CONTROL_ACTIONS)


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _key(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class _Sample:
    time: int
    own: Fighter
    enemy: Fighter
    action: int | None


def _samples(rows):
    samples = []
    for row in rows:
        us, slot, action = (row[key] for key in ("round_guest_us", "slot", "action"))
        if (type(us) is not int or us < 0 or type(slot) is not int or slot not in (0, 1)
                or (action is not None and (type(action) is not int or not 0 <= action < len(ARENA_CONTROL_ACTIONS)))):
            raise ValueError("Malformed action or clock in exploratory trace")
        own, enemy = (Fighter(**{key: row["fighters"][index][key] for key in _FIGHTER_FIELDS})
                      for index in (slot, 1 - slot))
        if samples and (us < samples[-1].time or (own.character, enemy.character) != (
                samples[-1].own.character, samples[-1].enemy.character)):
            raise ValueError("Exploratory trace changes fighter identities or reverses its clock")
        samples.append(_Sample(us, own, enemy, action))
    return samples


def _onset(previous, current):
    return previous.action_id != current.action_id or (
        previous.action_ticks is not None and current.action_ticks is not None
        and current.action_ticks < previous.action_ticks
    )


def _effects(samples):
    """Tie native contact to the preceding input and native move sequence."""
    first = 0
    for index, (previous, current) in enumerate(zip(samples, samples[1:]), 1):
        if not 0 < current.time - previous.time <= _MAX_ACTION_GAP_US:
            first = index
            continue
        damage = ((previous.enemy.hp - current.enemy.hp) / previous.enemy.max_hp
                  if previous.enemy.max_hp > 0 else 0)
        guard = confirmed_guard_contact(previous.own, current.own)
        if damage <= 0 and not guard:
            continue
        while first < index and current.time - samples[first].time > _CAUSAL_WINDOW_US:
            first += 1
        for kind, magnitude, buttons in (("damage", damage, _OFFENSE), ("guard", guard, {"cross"})):
            if not magnitude or magnitude < 0 or current.own.hp < previous.own.hp:
                continue
            controls = [sample for sample in samples[first:index]
                        if sample.action is not None and _ATTACK_CHANNELS[sample.action] & buttons]
            if not controls:
                continue
            controls = controls[-3:]
            start = controls[0].time
            context = [sample for sample in samples[first:index + 1] if sample.time >= start]
            if any(sample.own.hp < context[0].own.hp for sample in context):
                continue
            onsets = tuple(right.own.action_id for left, right in zip(context, context[1:])
                           if _onset(left.own, right.own))
            if not onsets:
                continue
            if kind == "damage" and not _onset(previous.enemy, current.enemy) and not (
                    previous.enemy.combo_received is not None and current.enemy.combo_received is not None
                    and current.enemy.combo_received > previous.enemy.combo_received):
                continue
            yield {
                "kind": kind, "controls": tuple(sample.action for sample in controls),
                "native_onsets": onsets, "impact_action": current.own.action_id,
                "damage_fraction": damage if kind == "damage" else None,
                "window_start_guest_us": start, "impact_guest_us": current.time,
                "hp_before": [previous.own.hp, previous.enemy.hp],
                "hp_after": [current.own.hp, current.enemy.hp],
            }


def _signature(effect):
    return tuple(effect[key] for key in ("kind", "controls", "native_onsets", "impact_action"))


def _opening(samples, before):
    """Hash observed early action and relative-position states in guest time."""
    if not samples or samples[0].time > _MAX_ACTION_GAP_US or before < _OPENER_US:
        return None
    states = {}
    for sample in samples:
        if sample.time >= _OPENER_US:
            break
        if sample.own.position is None or sample.enemy.position is None:
            continue
        relative_dist = dist(sample.own.position, sample.enemy.position)
        if isfinite(relative_dist):
            states.setdefault(sample.time // 250_000, (
                sample.own.action_id, sample.enemy.action_id, round(relative_dist * 2),
            ))
    if len(states) != 3:
        return None
    sequence = [states[index] for index in range(3)]
    return {"sha256": _key(sequence), "state_bins": sequence, "span_guest_us": _OPENER_US}


def prove_reproduction(candidate, retest_trace):
    """Require the same controls, own native transitions and effect after a fresh opener."""
    samples = _samples(retest_trace)
    target = _signature(candidate)
    for effect in _effects(samples):
        if _signature(effect) != target:
            continue
        if effect["kind"] == "damage" and effect["damage_fraction"] < candidate["damage_fraction"] / 2:
            continue
        opening = _opening(samples, effect["window_start_guest_us"])
        if opening is not None:
            return {"effect": effect, "opening": opening}
    return None


def _source_rounds(archive):
    rounds = {}
    path = archive / "rounds.jsonl"
    if not path.is_file():
        return rounds
    with path.open(encoding="utf-8") as log:
        for line in log:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # The live producer can be appending its final line.
                continue
            if (row.get("schema") == ROUND_SCHEMA and row.get("verified") is True
                    and row.get("source") == "localhost_ad_hoc" and row.get("backend") == "NULL"
                    and isinstance(row.get("round_id"), str) and isinstance(row.get("terminal"), dict)):
                rounds[row["round_id"]] = row
    return rounds


def _candidate(archive, path, rounds):
    clip = _read(path)
    source = rounds.get(clip.get("source_round_id"))
    if (clip.get("schema") != CLIP_SCHEMA or clip.get("signature_id") != path.parent.name or source is None
            or source.get("signature_id") != path.parent.name or source.get("status") != "archived"
            or clip.get("source") != source["source"] or clip.get("backend") != source["backend"]
            or clip.get("terminal") != source["terminal"]):
        return None
    checkpoint_hash = clip["checkpoint_sha256"]
    if len(checkpoint_hash) != 64 or any(digit not in "0123456789abcdef" for digit in checkpoint_hash):
        raise ValueError("Expected the source checkpoint's SHA-256")
    seat = clip["exploratory_seat"]
    temperature = clip["behavior_temperature"]
    temperatures = clip.get("seat_temperatures")
    if (type(seat) is not int or seat not in (0, 1) or type(temperature) not in (float, int)
            or not isfinite(temperature) or temperature <= 1
            or not isinstance(temperatures, list) or len(temperatures) != 2 or temperatures[seat] != temperature
            or any(type(value) not in (float, int) or not isfinite(value) or value <= 0 for value in temperatures)
            or any(source.get(key) != clip.get(key)
                   for key in ("generation", "checkpoint_sha256", "behavior_temperature", "exploratory_seat",
                               "teams", "seat_temperatures"))):
        raise ValueError("Candidate provenance differs from the verified exploratory round")
    relative_checkpoint = Path("checkpoints") / f"{checkpoint_hash}.pt"
    checkpoint = archive / relative_checkpoint
    if Path(clip["checkpoint"]) != relative_checkpoint or checkpoint.resolve() != checkpoint or _digest(checkpoint) != checkpoint_hash:
        raise ValueError("Candidate checkpoint differs from its immutable archive reference")
    source_samples = _samples(clip["clip"]["trace"])
    teams = tuple(tuple(team) for team in clip["teams"])
    if (len(teams) != 2 or any(len(team) != 2 for team in teams) or not source_samples
            or (source_samples[0].own.character, source_samples[0].enemy.character)
            != (teams[seat][0], teams[1 - seat][0])):
        raise ValueError("Candidate timeline differs from the recorded native lineup")
    effects = list(_effects(source_samples))
    if not effects:
        return None
    effect = max(effects, key=lambda row: (len(row["native_onsets"]), len(row["controls"]), row["damage_fraction"] or 0))
    return {
        **clip, "checkpoint": str(checkpoint), "source_clip": str(path), "clip_sha256": _digest(path),
        "tactic_id": _key((teams[seat], _signature(effect))), "target_effect": effect,
    }


def _valid_retests(directory, candidate):
    proofs = []
    enemy_seat = 1 - candidate["exploratory_seat"]
    source_main = candidate["teams"][enemy_seat][0]
    for path in sorted(directory.glob("attempt-*/receipt.json")):
        receipt = _read(path)
        if (receipt.get("schema") != RETEST_SCHEMA or receipt.get("status") != "reproduced"
                or receipt.get("clip_sha256") != candidate["clip_sha256"]
                or receipt.get("checkpoint_sha256") != candidate["checkpoint_sha256"]
                or receipt.get("behavior_temperature") != candidate["behavior_temperature"]
                or receipt.get("training_rollouts") != 0 or receipt.get("backend") != "NULL"
                or receipt.get("native_round", {}).get("verified") is not True):
            continue
        teams = receipt["native_round"]["teams"]
        opponent_main = teams[enemy_seat][0]
        if (source_main == opponent_main or teams[1 - enemy_seat] != candidate["teams"][1 - enemy_seat]):
            continue
        trace_path = path.with_name("trace.json")
        native_log = path.with_name("native.jsonl")
        try:
            if _digest(trace_path) != receipt["trace_sha256"] or _digest(native_log) != receipt["native_log_sha256"]:
                continue
            proof = prove_reproduction(candidate["target_effect"], _read(trace_path)[1 - enemy_seat])
        except (OSError, ValueError, KeyError):
            continue
        if proof is None or proof["opening"]["sha256"] != receipt["reproduction"]["opening"]["sha256"]:
            continue
        proofs.append({"receipt": str(path), "receipt_sha256": _digest(path), "opponent_main": opponent_main,
                       "opening_sha256": proof["opening"]["sha256"],
                       "opponent_checkpoint_sha256": receipt["opponent_checkpoint_sha256"]})
    # Only two independent proofs are required. Check pairs directly so duplicate
    # openings against one rival do not hide a valid match against another.
    for index, left in enumerate(proofs):
        for right in proofs[index + 1:]:
            if all(left[key] != right[key]
                   for key in ("opponent_main", "opponent_checkpoint_sha256", "opening_sha256")):
                return [left, right]
    return []


def publish_reports(directory, rounds, candidates):
    validated = set()
    retest_outcomes = Counter()
    by_checkpoint = defaultdict(list)
    for candidate in candidates:
        root = directory / candidate["signature_id"]
        for attempt in root.glob("attempt-*"):
            path = attempt / "receipt.json"
            retest_outcomes[_read(path)["status"] if path.is_file() else "incomplete"] += 1
        verified = _valid_retests(root, candidate)
        if verified:
            validated.add(candidate["tactic_id"])
            by_checkpoint[(candidate["checkpoint"], candidate["checkpoint_sha256"], candidate["generation"],
                           candidate["behavior_temperature"])].append({
                **{key: candidate[key] for key in ("tactic_id", "signature_id", "source_round_id", "clip_sha256")},
                "retests": verified,
            })
    report = {
        "schema": "indexai-arena-exploration-report-v1", "verified_exploratory_rounds": len(rounds),
        "matchable_candidates": len(candidates), "validated_tactics": len(validated),
        "validated_tactics_per_100_verified_exploratory_rounds": 100 * len(validated) / len(rounds) if rounds else None,
        "minimum_distinct_opponents_and_openers": MIN_REPRODUCTIONS,
        "minimum_distinct_opponent_checkpoints": MIN_REPRODUCTIONS,
        "native_retest_outcomes": dict(retest_outcomes),
    }
    atomic_json(directory / "approved-history.json", {
        "schema": HISTORY_SCHEMA,
        "opponents": [{"checkpoint": path, "checkpoint_sha256": digest, "generation": generation,
                       "behavior_temperature": temperature, "tactics": tactics}
                      for (path, digest, generation, temperature), tactics in sorted(by_checkpoint.items())],
    })
    atomic_json(directory / "report.json", report)
    return report


def _run_attempt(args, candidate, opponent_checkpoint, directory, number):
    from fedora_arena_promotion_duel import (
        FrozenDuelPilot, frozen_arena_pilot, native_pair_args, native_rounds, seed_for_teams,
    )
    from fedora_roster_selector import legal_choices

    exploring = candidate["exploratory_seat"]
    source_teams = tuple(tuple(team) for team in candidate["teams"])
    other = 1 - exploring
    rng = random.Random(candidate["clip_sha256"])
    opponents = [main for main in legal_choices("attacker") if main != source_teams[other][0]]
    rng.shuffle(opponents)
    opponent_main = opponents[(number - 1) % len(opponents)]
    teams = list(source_teams)
    teams[other] = (opponent_main, rng.choice(legal_choices("partner", opponent_main)))
    teams = tuple(teams)
    seed = seed_for_teams(teams, start=rng.randrange(1 << 28) + number * 1_000_000)
    exploratory_checkpoint = Path(candidate["checkpoint"])
    checkpoints = [opponent_checkpoint, opponent_checkpoint]
    checkpoints[exploring] = exploratory_checkpoint

    class RetestDuel(FrozenDuelPilot):
        def __init__(self):
            super().__init__(tuple(frozen_arena_pilot(path) for path in checkpoints), teams, wins_required=1)
            if self.pilots[exploring].generation != candidate["generation"]:
                raise ValueError("Retest model generation differs from the exploratory clip")
            self.trace = ([], [])
            self.previous = [None, None]

        def prepare_bout(self, seats, slots, battles):
            super().prepare_bout(seats, slots, battles)
            self.origins = tuple(seat.reader.sample_us for seat in seats)
            if any(type(us) is not int for us in self.origins):
                raise RuntimeError("Native retest starts need both guest clocks")

        def new_bout(self, **kwargs):
            bout = super().new_bout(**kwargs)
            actors = []
            for index, pilot in enumerate(self.pilots):
                temperatures = [1.0, 1.0]
                temperatures[index] = candidate["seat_temperatures"][index]
                actors.append(SelfPlayBout(
                    pilot.learner.model, pilot.learner.device, pilot.generation, kwargs["seed"], training=True,
                    action_version=bout.action_version, sampling_temperatures=tuple(temperatures),
                ))
            bout.bouts = tuple(actors)
            return bout

        def act(self, bout, battle, slot, supports, seat):
            number = seat.number
            decisions = bout.bouts[number]._decisions[number]
            before = len(decisions)
            intent = super().act(bout, battle, slot, supports, seat)
            if len(decisions) == before + 1:
                self.trace[number].append(native_trace_row(
                    battle, slot, seat.reader.sample_us - self.origins[number], previous=self.previous[number],
                    action=decisions[-1].action,
                ))
                self.previous[number] = battle
            return intent

    pilot = RetestDuel()
    options = native_pair_args(exe=args.exe, iso=args.iso, save_template=args.save_template,
                               directory=directory, checkpoint=exploratory_checkpoint, seed=seed, max_rounds=1,
                               menu_timeout=90, fight_timeout=180)
    log = directory / "native.jsonl"
    trace_path = directory / "trace.json"
    receipt = {
        "schema": RETEST_SCHEMA, "checkpoint_sha256": candidate["checkpoint_sha256"],
        "opponent_checkpoint_sha256": _digest(opponent_checkpoint), "clip_sha256": candidate["clip_sha256"],
        "behavior_temperature": candidate["behavior_temperature"], "seed": seed,
        "seat_temperatures": candidate["seat_temperatures"], "teams": teams,
        "backend": "NULL", "training_rollouts": 0,
    }
    try:
        with log.open("x", encoding="utf-8") as output, redirect_stdout(output):
            run_pair(options, policy_pilot=pilot)
        round_result, = native_rounds(log, pilot, ("seat0", "seat1"))
        if not round_result["verified"]:
            raise RuntimeError("Both native clients must verify the retest outcome")
        proof = prove_reproduction(candidate["target_effect"], pilot.trace[exploring])
        receipt.update(status="reproduced" if proof else "not_reproduced", native_round=round_result,
                       reproduction=proof)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        receipt.update(status="infrastructure_error", error=str(error))
    finally:
        atomic_json(trace_path, pilot.trace)
        receipt.update(trace_sha256=_digest(trace_path), native_log_sha256=_digest(log) if log.is_file() else None)
        atomic_json(directory / "receipt.json", receipt)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    for name in ("exe", "iso", "save-template"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--opponent-checkpoint", type=Path, action="append", default=[], metavar="PATH",
                        help="Repeat for independently frozen ordinary opponent policies")
    parser.add_argument("--candidate", action="append", default=[], help="Retest these signature IDs explicitly")
    parser.add_argument("--auto-select", action="store_true", help="Start with the oldest supported unqualified candidate")
    parser.add_argument("--max-new-attempts", type=int, default=0, help="Zero regenerates reports without launching")
    parser.add_argument("--max-attempts-per-candidate", type=int, default=12, help="Bound total attempts across restarts")
    args = parser.parse_args()
    archive = args.archive.resolve(strict=True)
    directory = args.directory.resolve()
    if directory == archive or directory.is_relative_to(archive) or archive.is_relative_to(directory):
        parser.error("Use an isolated result directory separate from the exploration archive")
    if args.max_new_attempts < 0 or args.max_attempts_per_candidate < MIN_REPRODUCTIONS:
        parser.error("Use a nonnegative new-attempt limit and allow at least two attempts per candidate")
    if args.auto_select and args.candidate:
        parser.error("Choose automatic or explicit candidate selection")
    if args.max_new_attempts:
        if ((not args.candidate and not args.auto_select) or not args.opponent_checkpoint or any(
                path is None or not path.exists()
                for path in (args.exe, args.iso, args.save_template, *args.opponent_checkpoint))):
            parser.error("Native retests need candidate selection, emulator, ISO, savedata and frozen opponents")
        if any(name != "lo" for _, name in socket.if_nameindex()):
            return subprocess.run([
                "unshare", "--user", "--map-root-user", "--net", "sh", "-c",
                'ip link set lo up && exec "$@"', "indexai-retest", sys.executable, "-B", str(Path(__file__).resolve()),
                *sys.argv[1:],
            ], check=False).returncode
    import fcntl

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "retest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rounds = _source_rounds(archive)
        candidates = [candidate for path in sorted((archive / "candidates").glob("*/clip.json"))
                      if (candidate := _candidate(archive, path, rounds)) is not None]
        if args.max_new_attempts:
            opponents = []
            for source in args.opponent_checkpoint:
                payload = source.read_bytes()
                checksum = sha256(payload).hexdigest()
                pinned = directory / f"opponent-{checksum}.pt"
                if not pinned.exists():
                    with pinned.open("xb") as output:
                        output.write(payload)
                    pinned.chmod(0o400)
                if _digest(pinned) != checksum:
                    raise ValueError("Frozen retest opponent changed on disk")
                if pinned not in opponents:
                    opponents.append(pinned)
            requested = [candidate for candidate in candidates
                         if args.auto_select or candidate["signature_id"] in args.candidate]
            if not args.auto_select and len(requested) != len(set(args.candidate)):
                parser.error("One or more selected candidates have no verified causal trace")
            if args.auto_select:
                chronology = {round_id: index for index, round_id in enumerate(rounds)}
                requested.sort(key=lambda item: (
                    item["novelty"]["classification"] != "novel_supported", chronology[item["source_round_id"]],
                ))
            while args.max_new_attempts:
                used = 0
                for candidate in requested:
                    if not args.max_new_attempts:
                        break
                    target = directory / candidate["signature_id"]
                    if _valid_retests(target, candidate):
                        continue
                    target.mkdir(exist_ok=True)
                    number = max((int(path.name.split("-")[-1]) for path in target.glob("attempt-*")), default=0) + 1
                    if number > args.max_attempts_per_candidate:
                        continue
                    attempt = target / f"attempt-{number:04d}"
                    attempt.mkdir()
                    args.max_new_attempts -= 1
                    used += 1
                    opponent = opponents[(number - 1) % len(opponents)]
                    _run_attempt(args, candidate, opponent, attempt, number)
                    publish_reports(directory, rounds, candidates)
                if not used:
                    break
        print(json.dumps(publish_reports(directory, rounds, candidates), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
