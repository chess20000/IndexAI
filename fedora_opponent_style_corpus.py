"""Build a bounded style index from completed public or private native rounds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import uuid4

from fedora_cvn_data import load_public_match
from fedora_opponent_style import STYLE_FINGERPRINT_WIDTH, STYLE_SCHEMA, StyleTrace
from fedora_selfplay_policy import ARENA_CONTROL_ACTIONS, _ARENA_LATCH_BUTTONS
from game_state import BattleState, Fighter


PRIVATE_ROUND_SCHEMA = "indexai-private-style-round-v1"
_SOURCE_CVN = "cvn"
_SOURCE_PRIVATE = "private"
_VALUES = {-1: 0.0, 0: 1.0, 1: -1.0}
_ROUND_BUCKETS = 12
_BUCKET_US = 7_500_000
_ARCHIVE_SLOTS = 4
_MAX_INDEX_ROWS = 2048
_PULSE_BY_HELD = {
    frozenset(intent.pulse): index
    for index, intent in enumerate(ARENA_CONTROL_ACTIONS)
    if intent.pulse and not intent.press and not intent.release
    and not frozenset(intent.pulse).intersection(_ARENA_LATCH_BUTTONS)
}
_KIND_BY_FLAGS = {1: "knockout", 2: "finish", 8: "timeout"}


def _atomic_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".style-", mode="w", encoding="utf-8",
                                delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, separators=(",", ":"), allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _training_directory(path: Path, *, exists: bool) -> Path:
    resolved = Path(path).resolve(strict=exists)
    if any(part == "eval" or part.startswith("eval-") or "benchmark" in part or part == "fixed-30"
           for part in (value.casefold() for value in resolved.parts)):
        raise ValueError("Style sources and archives must be separate from fixed-route benchmarks")
    if exists and not resolved.is_dir():
        raise ValueError("Expected a style source directory")
    return resolved


def _character(value, *, support=False) -> bool:
    if support and value is None:
        return True
    return type(value) is int and (0 <= value <= 16 if support else 1 <= value <= 14)


def _action(value) -> bool:
    return type(value) is int and 0 <= value < len(ARENA_CONTROL_ACTIONS)


def _fingerprint(value):
    if (
        not isinstance(value, (tuple, list)) or len(value) != STYLE_FINGERPRINT_WIDTH
        or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)
    ):
        raise ValueError("Malformed style fingerprint")
    return list(value)


def _candidate(query, action, guest_us):
    if not _action(action) or type(guest_us) is not int or guest_us < 0:
        raise ValueError("Expected an observed decision with an exact Arena V2 action and guest clock")
    return {
        "own": query.own, "opponent": query.opponent,
        "own_support": query.own_support, "opponent_support": query.opponent_support,
        "fingerprint": _fingerprint(query.fingerprint), "action": action, "guest_us": guest_us,
    }


def _check_candidate(row):
    if (
        not isinstance(row, dict) or not _character(row.get("own")) or not _character(row.get("opponent"))
        or not _character(row.get("own_support"), support=True)
        or not _character(row.get("opponent_support"), support=True)
        or not _action(row.get("action")) or type(row.get("guest_us")) is not int or row["guest_us"] < 0
    ):
        raise ValueError("Malformed style candidate")
    _fingerprint(row.get("fingerprint"))


def _episode(row, source, outcome):
    return {
        "source": source, "opponent": row["opponent"], "opponent_support": row.get("opponent_support"),
        "own": row["own"], "own_support": row.get("own_support"), "fingerprint": row["fingerprint"],
        "action": row["action"], "outcome": outcome,
    }


class _RoundSamples:
    def __init__(self):
        self.start_us = None
        self.examples = {}

    def add(self, query, action, guest_us):
        if query is None or type(guest_us) is not int or guest_us < 0:
            return
        if self.start_us is None:
            self.start_us = guest_us
        elapsed = guest_us - self.start_us
        if elapsed < 0:
            return
        bucket = min(elapsed // _BUCKET_US, _ROUND_BUCKETS - 1)
        if bucket not in self.examples:
            self.examples[bucket] = _candidate(query, action, guest_us)


class PrivateStyleRound:
    """Record one exact sampled decision per seat in each observed time bucket."""

    def __init__(self):
        self._seats = (_RoundSamples(), _RoundSamples())

    def add(self, query, action, seat, guest_us):
        if type(seat) is not int or seat not in (0, 1):
            raise ValueError("Invalid native policy seat")
        self._seats[seat].add(query, action, guest_us)

    def save(self, directory, *, terminal):
        from fedora_arena_training import ArenaTerminal

        if type(terminal) is not ArenaTerminal:
            raise ValueError("A private style archive requires a native terminal result")
        terminal._validate()
        rows = [
            {**row, "seat": seat}
            for seat, samples in enumerate(self._seats)
            for row in samples.examples.values()
            if (row["own"], row["opponent"]) == (terminal.characters[seat], terminal.characters[1 - seat])
        ]
        if not rows:
            return None
        archive = _training_directory(directory, exists=False)
        match_id = uuid4().hex
        first, second = sorted(terminal.characters)
        slot = int(match_id[-2:], 16) % _ARCHIVE_SLOTS
        path = archive / f"style-private-{first:02d}-{second:02d}-{slot}.json"
        _atomic_json(path, {
            "schema": PRIVATE_ROUND_SCHEMA, "source": "localhost_ad_hoc", "match_id": match_id,
            "terminal": asdict(terminal), "examples": rows,
        })
        return path


def _private_episodes(path):
    from fedora_arena_training import ArenaTerminal

    root = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(root, dict) or root.get("schema") != PRIVATE_ROUND_SCHEMA
        or root.get("source") != "localhost_ad_hoc" or not isinstance(root.get("match_id"), str)
        or re.fullmatch(r"[0-9a-f]{32}", root["match_id"]) is None
        or not isinstance(root.get("examples"), list) or not 1 <= len(root["examples"]) <= 2 * _ROUND_BUCKETS
        or not isinstance(root.get("terminal"), dict)
    ):
        raise ValueError("Malformed private native style round")
    terminal = root["terminal"].copy()
    for field in ("characters", "slots", "health", "native_winners"):
        terminal[field] = tuple(terminal[field])
    terminal = ArenaTerminal(**terminal)
    terminal._validate()
    rows = []
    source = f"{_SOURCE_PRIVATE}:{root['match_id']}"
    seat_counts = Counter()
    last_us = {}
    for row in root["examples"]:
        _check_candidate(row)
        seat = row.get("seat")
        if (
            type(seat) is not int or seat not in (0, 1)
            or (row["own"], row["opponent"]) != (terminal.characters[seat], terminal.characters[1 - seat])
            or row["guest_us"] <= last_us.get(seat, -1)
        ):
            raise ValueError("Private style observations do not match their native result")
        seat_counts[seat] += 1
        last_us[seat] = row["guest_us"]
        if seat_counts[seat] > _ROUND_BUCKETS:
            raise ValueError("Private round provides too many decision examples")
        rows.append(_episode(row, source, 0.0 if terminal.winner == -1 else 1.0 if terminal.winner == seat else -1.0))
    return rows


def _historical_battle(value):
    fighters = []
    for raw in value["fighters"]:
        data = raw.copy()
        if data["position"] is not None:
            if len(data["position"]) != 3 or any(
                type(component) not in (int, float) or not math.isfinite(component) for component in data["position"]
            ):
                raise ValueError("Invalid historical fighter position")
            data["position"] = tuple(data["position"])
        fighter = Fighter(**data)
        if (
            not _character(fighter.character) or type(fighter.hp) is not int
            or type(fighter.max_hp) is not int or not 0 <= fighter.hp <= fighter.max_hp
            or fighter.max_hp == 0 or type(fighter.action_id) is not int or not 0 <= fighter.action_id <= 256
        ):
            raise ValueError("Invalid historical fighter sample")
        fighters.append(fighter)
    if len(fighters) != 2:
        raise ValueError("Expected one local and one opposing fighter")
    control = value["control"]
    if control is not None and (
        not isinstance(control, (list, tuple)) or len(control) != 4
        or any(type(field) is not int or not 0 <= field <= 0xFFFF for field in control)
    ):
        raise ValueError("Malformed recorded battle control")
    return BattleState(tuple(fighters), 1, value["mode_flags"], value["stage"],
                       tuple(control) if control is not None else None, value["offline_screen"])


def _historical_result(battle):
    # Old match recordings can omit the peer ACK after storing the local terminal
    # frame. Accept that frame only within a separately verified complete set.
    if battle.control is None or battle.control[0] != 4:
        return None
    local, peer = (value & 0x30F for value in battle.control[2:])
    if local == peer == 8 and battle.control[1] == 4:
        return -1
    if local & 0xF in _KIND_BY_FLAGS and peer in (0, local ^ 0x300):
        return {0x100: 0, 0x200: 1}.get(local & 0x300)
    return None


def _observed_action(row):
    held = row.get("local_buttons")
    if isinstance(held, list) and all(isinstance(button, str) for button in held):
        # A pulse release emits only latched buttons. An observed nonempty set
        # of non-latchable buttons therefore identifies its issuing pulse.
        return _PULSE_BY_HELD.get(frozenset(held))
    return None


def _cvn_episodes(path):
    match = load_public_match(path)
    if match.result.get("outcome_verified") is not True or match.start.get("local_seat") != 0:
        return [], 0
    match_id = match.start["match_id"]
    if re.fullmatch(r"[0-9a-f]{32}", match_id) is None:
        raise ValueError("Invalid CVN match provenance")
    supports = tuple(match.start["supports"])
    if len(supports) != 2 or not all(_character(item, support=True) for item in supports):
        raise ValueError("Malformed CVN support lineup")
    by_round = defaultdict(list)
    for row in match.samples:
        number, guest_us = row.get("round_number"), row.get("game_time_us")
        if type(number) is int and number > 0 and type(guest_us) is int and guest_us >= 0:
            by_round[number].append((guest_us, _historical_battle(row["battle"]), _observed_action(row)))
    episodes = []
    usable_rounds = 0
    for samples in by_round.values():
        outcomes = {
            winner for _, battle, _ in samples if (winner := _historical_result(battle)) is not None
        }
        if len(outcomes) != 1:
            continue
        winner, = outcomes
        last_us = None
        terminal_us = None
        trace = StyleTrace()
        recorded = _RoundSamples()
        for guest_us, battle, action in samples:
            if _historical_result(battle) is not None:
                terminal_us = guest_us
                break
            if not battle.active or (last_us is not None and guest_us <= last_us):
                continue
            if tuple(fighter.character for fighter in battle.fighters) != tuple(match.start["fighters"]):
                raise ValueError("CVN round sample changed fighter lineup")
            last_us = guest_us
            query = trace.observe(battle, 0, supports, guest_us)
            if action is not None:
                recorded.add(query, action, guest_us)
        if terminal_us is None or (last_us is not None and terminal_us < last_us):
            continue
        before_result = [row for row in recorded.examples.values() if row["guest_us"] < terminal_us]
        usable_rounds += bool(before_result)
        episodes.extend(_episode(row, f"{_SOURCE_CVN}:{match_id}", _VALUES[winner]) for row in before_result)
    return episodes, usable_rounds


def _held_out(source):
    return source.startswith(f"{_SOURCE_CVN}:") and sha256(source.encode("ascii")).digest()[0] < 51


def _balanced(rows, limit):
    by_label = defaultdict(deque)
    for row in rows:
        label = (row["source"].split(":", 1)[0], row["own"], row["opponent"], row["action"])
        by_label[label].append(row)
    active = deque(by_label[key] for key in sorted(by_label))
    result = []
    while active and len(result) < limit:
        group = active.popleft()
        result.append(group.popleft())
        if group:
            active.append(group)
    return result


def build_corpus(cvn_directories, private_directories, *, limit=_MAX_INDEX_ROWS):
    if type(limit) is not int or not 1 <= limit <= _MAX_INDEX_ROWS:
        raise ValueError(f"Style index size must be between 1 and {_MAX_INDEX_ROWS}")
    training, held_out = [], []
    summary = Counter()
    known = set()
    for kind, paths, pattern, read in (
        (_SOURCE_CVN, cvn_directories, "cvn-*.jsonl", _cvn_episodes),
        (_SOURCE_PRIVATE, private_directories, "style-private-*.json", _private_episodes),
    ):
        for directory in paths:
            for path in sorted(_training_directory(directory, exists=True).glob(pattern)):
                try:
                    if path.is_symlink() or path.stat().st_size > 32 * 1024 * 1024:
                        raise ValueError("Unexpected source file")
                    if kind == _SOURCE_CVN:
                        rows, rounds = read(path)
                    else:
                        rows = read(path)
                        rounds = int(bool(rows))
                except (OSError, ValueError, TypeError, KeyError):
                    summary[f"{kind}_rejected_files"] += 1
                    continue
                if not rows or rows[0]["source"] in known:
                    continue
                source = rows[0]["source"]
                known.add(source)
                summary[f"{kind}_usable_rounds"] += rounds
                summary[f"{kind}_usable_groups"] += 1
                if _held_out(source):
                    held_out.extend(rows)
                else:
                    training.extend(rows)
    train_rows = _balanced(training, limit)
    holdout_rows = _balanced(held_out, limit)
    summary.update(training_rows=len(train_rows), held_out_rows=len(holdout_rows),
                   held_out_groups=len({row["source"] for row in holdout_rows}),
                   training_cvn_rows=sum(row["source"].startswith(f"{_SOURCE_CVN}:") for row in train_rows),
                   training_private_rows=sum(row["source"].startswith(f"{_SOURCE_PRIVATE}:") for row in train_rows))
    return train_rows, holdout_rows, dict(summary)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cvn", action="append", type=Path, default=[], help="Directory of finalized public JSONL matches")
    parser.add_argument("--private", action="append", type=Path, default=[], help="Directory of private style round archives")
    parser.add_argument("--output", required=True, type=Path, help="Training lookup index")
    parser.add_argument("--held-out-output", type=Path, help="Separate CVN match holdout for offline evaluation")
    parser.add_argument("--limit", type=int, default=_MAX_INDEX_ROWS, help="Maximum episodes in each output")
    parser.add_argument("--dry-run", action="store_true", help="Count usable material without writing outputs")
    args = parser.parse_args(argv)
    holdout = args.held_out_output or args.output.with_name(f"{args.output.stem}.held-out.json")
    if not (args.cvn or args.private) or args.output.resolve() == holdout.resolve():
        parser.error("Provide a source directory and two distinct output paths")
    train, test, summary = build_corpus(args.cvn, args.private, limit=args.limit)
    if not args.dry_run:
        if not train:
            parser.exit(2, "No verified training episodes. The existing index was preserved.\n")
        identifier = sha256(json.dumps((train, test), separators=(",", ":")).encode()).hexdigest()
        for path, rows, split in ((holdout, test, "cvn_held_out"), (args.output, train, "training")):
            _atomic_json(path, {"schema": STYLE_SCHEMA, "episodes": rows,
                                "metadata": {"split": split, "corpus_sha256": identifier, **summary}})
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
