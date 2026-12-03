"""Archive promising native tactics from verified exploratory rounds."""

from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from uuid import uuid4

from fedora_arena_training import ArenaTerminal
from fedora_guard_telemetry import confirmed_guard_contact
from fedora_opponent_style import StyleIndex, StyleQuery, StyleTrace, _Episode, _NeighborGroup, style_index_from_env
from fedora_opponent_style_corpus import _atomic_json
from fedora_selfplay_policy import ARENA_CONTROL_ACTIONS, _health_loss


ROUND_SCHEMA = "indexai-arena-exploration-round-v1"
CLIP_SCHEMA = "indexai-arena-exploration-clip-v1"
_WINDOW_US = 5_000_000
_MIN_WINDOW_US = 3_000_000
_SAMPLE_PERIOD_US = 500_000
_CANDIDATE_BUCKET_US = 4_000_000
_MAX_OBSERVATIONS = 180
_MAX_WINDOWS = 12
_MAX_CANDIDATES = 192
_MAX_COVERAGE_GAPS = 24
_MIN_OUTGOING = 0.08
_MIN_NET_DAMAGE = 0.05
_KNOWN_STYLE = 0.84
_ARCHIVED_MATCH = 0.88
_MIN_LIBRARY_SOURCES = 3
_MIN_LIBRARY_WINDOWS = 6
_ATTACK_BUTTONS = frozenset(("square", "triangle", "circle", "ltrigger", "rtrigger"))


def native_trace_row(battle, slot, round_guest_us, *, previous=None, action=None, applied_buttons=None):
    """Encode the current state in this client's fighter-slot and clock order."""
    return {
        "round_guest_us": round_guest_us,
        "slot": slot,
        "action": action,
        "applied_buttons": tuple(sorted(applied_buttons)) if applied_buttons is not None else None,
        "fighters": [asdict(fighter) for fighter in battle.fighters],
        "guard_contacts": [confirmed_guard_contact(before, current)
                           for before, current in zip(previous.fighters, battle.fighters, strict=True)]
        if previous is not None else [False, False],
    }


def _round_terminal(terminal, slots, winner, seconds, outcome):
    if winner not in (-1, 0, 1) or terminal is None:
        return None
    try:
        if isinstance(terminal, ArenaTerminal):
            result = terminal
            result._validate()
            seconds = result.guest_seconds
        else:
            seconds = seconds if type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0 else None
            # Duration is required by the PPO terminal schema. Native agreement remains verifiable without it.
            result = ArenaTerminal.from_battles(tuple(terminal), tuple(slots), seconds if seconds is not None else 1.0)
    except (ValueError, TypeError):
        return None
    if (result.winner, result.outcome) != (winner, outcome):
        return None
    return {**asdict(result), "guest_seconds": seconds}


def _attack_decision(action):
    if action is None:
        return False
    intent = ARENA_CONTROL_ACTIONS[action]
    return bool(_ATTACK_BUTTONS.intersection(intent.pulse + intent.press + intent.release))


@dataclass(slots=True)
class _Sample:
    battle: object
    row: dict

    @property
    def elapsed(self):
        return self.row["round_guest_us"]


class _SeatTrace:
    def __init__(self):
        self.start_us = None
        self.opener = None
        self.rows = deque(maxlen=_MAX_OBSERVATIONS)

    def observe(self, battle, slot, guest_us, action, applied_buttons):
        if self.start_us is None:
            self.start_us = guest_us
        elapsed = guest_us - self.start_us
        if elapsed < 0 or self.rows and elapsed <= self.rows[-1].elapsed:
            return None
        previous = self.rows[-1].battle if self.rows else None
        if self.rows and elapsed - self.rows[-1].elapsed > _SAMPLE_PERIOD_US:
            previous = None
        row = native_trace_row(battle, slot, elapsed, previous=previous, action=action,
                               applied_buttons=applied_buttons)
        sample = _Sample(battle, row)
        if self.opener is None:
            self.opener = row
        self.rows.append(sample)
        while self.rows[0].elapsed < elapsed - _WINDOW_US - _SAMPLE_PERIOD_US:
            self.rows.popleft()
        return sample


def _positive_local_effect(samples, slot):
    outgoing = incoming = 0.0
    attack_seen = False
    for before, after in zip(samples, samples[1:]):
        own, enemy = before.battle.fighters[slot], before.battle.fighters[1 - slot]
        own_after, enemy_after = after.battle.fighters[slot], after.battle.fighters[1 - slot]
        if min(own.max_hp, enemy.max_hp) <= 0:
            return None
        attack_seen |= _attack_decision(before.row["action"])
        if attack_seen:
            outgoing += _health_loss(enemy, enemy_after)
        incoming += _health_loss(own, own_after)
    if outgoing >= _MIN_OUTGOING and outgoing - incoming >= _MIN_NET_DAMAGE:
        return outgoing, incoming
    return None


def _library_evidence(index, query):
    group = index._groups.get(query.opponent) if index is not None else None
    if group is None:
        return {"classification": "coverage_gap", "style_index_sha256": index.digest if index else None,
                "relevant_library_windows": 0, "independent_library_sources": 0, "closest_library_similarity": None}
    scores = group.similarities(query)
    relevant = [position for position, row in enumerate(group.episodes)
                if row.query.opponent_support == query.opponent_support]
    sources = {group.episodes[position].source for position in relevant}
    closest = float(scores.max())
    if closest >= _KNOWN_STYLE:
        classification = "known_style"
    elif len(sources) >= _MIN_LIBRARY_SOURCES and len(relevant) >= _MIN_LIBRARY_WINDOWS:
        classification = "novel_supported"
    else:
        classification = "coverage_gap"
    return {"classification": classification, "style_index_sha256": index.digest,
            "relevant_library_windows": len(relevant), "independent_library_sources": len(sources),
            "closest_library_similarity": closest}


def _signature_id(query):
    # Quantization stabilizes the file identity. Deduplication also compares neighboring fingerprints.
    fingerprint = [round(value * 20) for value in query.fingerprint]
    value = [query.opponent, query.opponent_support, fingerprint]
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()[:32]


@contextmanager
def _archive_lock(archive):
    import fcntl

    archive.mkdir(parents=True, exist_ok=True)
    with (archive / ".archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _published_signatures(archive):
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in (archive / "candidates").glob("*/signature.json") if not path.parent.name.startswith(".")]


def _archived_similarity(query, published):
    related = tuple(_Episode(StyleQuery(**item["style_roles"], fingerprint=tuple(item["fingerprint"])),
                             item["signature_id"], 0, 0.0)
                    for item in published if (item["style_roles"]["opponent"], item["style_roles"]["opponent_support"])
                    == (query.opponent, query.opponent_support))
    if not related:
        return None
    return float(_NeighborGroup.build(related).similarities(query).max())


def _pin_checkpoint(archive, checkpoint, digest, pinned_state):
    path = archive / "checkpoints" / f"{digest}.pt"
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Archived tactic checkpoint digest does not match its file")
        return path, False
    payload = pinned_state if pinned_state is not None else checkpoint.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Exploration behavior checkpoint changed before it could be archived")
    path.parent.mkdir(exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as file:
            temporary = Path(file.name)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        temporary.chmod(0o400)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path, True


def _append_round(archive, row):
    # The archive lock serializes writers. A leading newline also isolates a truncated crash tail.
    with (archive / "rounds.jsonl").open("a+b") as journal:
        journal.seek(0, os.SEEK_END)
        if journal.tell():
            journal.seek(-1, os.SEEK_END)
            if journal.read(1) != b"\n":
                journal.write(b"\n")
        journal.write(json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        journal.flush()
        os.fsync(journal.fileno())


class ExplorationRecorder:
    """Keep only bounded causal windows and commit verified wins with local advantage."""

    def __init__(self, archive, style_index=None):
        self.archive = Path(archive).resolve()
        self.style_index = StyleIndex.load(style_index) if isinstance(style_index, (str, Path)) else style_index
        self._lock = Lock()
        self._meta = None
        self._pinned_state = None

    def begin(self, *, exploratory_seat, generation, checkpoint, checkpoint_sha256,
              behavior_temperature, seed, pinned_state=None, opponent_temperature=1.0):
        if (type(exploratory_seat) is not int or exploratory_seat not in (0, 1)
                or type(generation) is not int or generation < 0 or not 1.0 < behavior_temperature < math.inf
                or not 0.0 < opponent_temperature < math.inf
                or type(checkpoint_sha256) is not str or len(checkpoint_sha256) != 64
                or any(character not in "0123456789abcdef" for character in checkpoint_sha256)):
            raise ValueError("Invalid exploration seat, model generation, digest or sampling temperature")
        self._checkpoint = Path(checkpoint)
        self._pinned_state = pinned_state
        self._meta = {"round_id": uuid4().hex, "exploratory_seat": exploratory_seat, "generation": generation,
                      "checkpoint_sha256": checkpoint_sha256, "behavior_temperature": behavior_temperature,
                      "opponent_temperature": opponent_temperature, "seed": seed}
        self._index = self.style_index if self.style_index is not None else style_index_from_env()
        self._tracks = (_SeatTrace(), _SeatTrace())
        self._style = StyleTrace()
        self._style_epoch_start = 0
        self._windows = {}
        self._last_query_us = -_SAMPLE_PERIOD_US
        self._has_positive_window = False
        self._seat_temperatures = [None, None]
        self._observed_teams = [None, None]

    def observe(self, *, seat, slot, battle, guest_us, supports=(None, None), action=None,
                temperature=None, applied_buttons=None):
        if self._meta is None or battle is None or not battle.active or battle.mode != 1:
            return
        if (seat not in (0, 1) or slot not in (0, 1) or type(guest_us) is not int or guest_us < 0
                or action is not None and (type(action) is not int or not 0 <= action < len(ARENA_CONTROL_ACTIONS))):
            raise ValueError("Invalid exploratory decision, observation slot or guest clock")
        with self._lock:
            exploratory = seat == self._meta["exploratory_seat"]
            if temperature is not None:
                expected = self._meta["behavior_temperature" if exploratory else "opponent_temperature"]
                if temperature != expected:
                    raise ValueError("Sampled policy temperature does not match the assigned exploration seat")
                self._seat_temperatures[seat] = temperature
            track = self._tracks[seat]
            sample = track.observe(battle, slot, guest_us, action, applied_buttons)
            if sample is None:
                return
            own, enemy = battle.fighters[slot], battle.fighters[1 - slot]
            physical_teams = ((own.character, supports[slot]), (enemy.character, supports[1 - slot]))
            self._observed_teams[seat] = physical_teams if seat == 0 else physical_teams[::-1]
            if not exploratory:
                return
            epoch = self._style.epoch
            self._style.update(battle, 1 - slot, supports, guest_us)
            if epoch != self._style.epoch:
                self._style_epoch_start = sample.elapsed
            if sample.elapsed - self._last_query_us < _SAMPLE_PERIOD_US:
                return
            self._last_query_us = sample.elapsed
            samples = [value for value in track.rows
                       if value.elapsed >= max(sample.elapsed - _WINDOW_US, self._style_epoch_start)]
            if sample.elapsed - samples[0].elapsed < _MIN_WINDOW_US:
                return
            advantage = _positive_local_effect(samples, slot)
            query = self._style.query() if advantage is not None else None
            if query is not None:
                self._has_positive_window = True
                self._remember(query, samples, seat, slot, advantage)

    def _remember(self, query, samples, seat, slot, advantage):
        outgoing, incoming = advantage
        first, last = samples[0], samples[-1]
        bucket = last.elapsed // _CANDIDATE_BUCKET_US
        grade = outgoing - incoming
        if bucket in self._windows and grade <= self._windows[bucket][0]:
            return
        other = [value.row for value in self._tracks[1 - seat].rows if first.elapsed <= value.elapsed <= last.elapsed]
        self._windows[bucket] = grade, query, {
            "start_round_guest_us": first.elapsed, "duration_guest_us": last.elapsed - first.elapsed,
            "stage_field": first.battle.stage, "damage_dealt_fraction": outgoing,
            "damage_taken_fraction": incoming, "confirmed_guard_contacts": sum(
                row.row["guard_contacts"][slot] for row in samples[1:]),
            "trace": [value.row for value in samples], "other_seat_trace": other,
        }
        if len(self._windows) > _MAX_WINDOWS:
            del self._windows[min(self._windows, key=lambda item: self._windows[item][0])]

    def _publish(self, row):
        published = _published_signatures(self.archive)
        coverage = sum(item["novelty"]["classification"] == "coverage_gap" for item in published)
        candidates = []
        rejections = Counter()
        for grade, query, clip in self._windows.values():
            novelty = _library_evidence(self._index, query)
            classification = novelty["classification"]
            if classification == "known_style":
                rejections[classification] += 1
                continue
            signature = _signature_id(query)
            closest = _archived_similarity(query, published)
            if any(item["signature_id"] == signature for item in published) or (
                closest is not None and closest >= _ARCHIVED_MATCH
            ):
                rejections["archived_duplicate"] += 1
                continue
            if len(published) >= _MAX_CANDIDATES or classification == "coverage_gap" and coverage >= _MAX_COVERAGE_GAPS:
                rejections["retention_limit"] += 1
                continue
            novelty["closest_archived_similarity"] = closest
            candidates.append((classification == "novel_supported", grade, query, clip, signature, novelty))
        row["rejected_windows"] = dict(rejections)
        if not candidates:
            return "no_new_candidate"
        _, _, query, clip, signature, novelty = max(candidates, key=lambda item: item[:2])
        path, created = _pin_checkpoint(self.archive, self._checkpoint, row["checkpoint_sha256"], self._pinned_state)
        try:
            candidate_root = self.archive / "candidates"
            candidate_root.mkdir(exist_ok=True)
            roles = asdict(query)
            fingerprint = roles.pop("fingerprint")
            motif = {"signature_id": signature, "style_roles": roles, "fingerprint": fingerprint, "novelty": novelty}
            meta = {key: value for key, value in self._meta.items() if key != "round_id"}
            with TemporaryDirectory(dir=candidate_root, prefix=".stage-") as scratch:
                stage = Path(scratch)
                _atomic_json(stage / "signature.json", motif)
                _atomic_json(stage / "clip.json", {
                    **meta, **motif, "schema": CLIP_SCHEMA, "source_round_id": row["round_id"],
                    "checkpoint": str(path.relative_to(self.archive)), "source": row["source"],
                    "backend": row["backend"], "terminal": row["terminal"], "teams": row["teams"],
                    "seat_temperatures": row["seat_temperatures"],
                    "openers": [track.opener for track in self._tracks], "clip": clip,
                })
                stage.rename(candidate_root / signature)
        except (OSError, ValueError):
            if created:
                path.unlink(missing_ok=True)
            raise
        row["signature_id"] = signature
        row["novelty"] = novelty
        return "archived"

    def finalize(self, *, winner, terminal=None, slots=None, elapsed_guest_seconds=None, outcome=None):
        if self._meta is None:
            return None
        result = _round_terminal(terminal, slots, winner, elapsed_guest_seconds, outcome)
        teams = self._observed_teams[0] if self._observed_teams[0] == self._observed_teams[1] else None
        row = {**self._meta, "schema": ROUND_SCHEMA, "source": "localhost_ad_hoc", "backend": "NULL",
               "verified": result is not None, "terminal": result,
               "teams": teams, "seat_temperatures": self._seat_temperatures,
               "positive_window_seen": self._has_positive_window, "signature_id": None}
        try:
            with _archive_lock(self.archive):
                if result is None:
                    row["status"] = "unverified"
                elif result["winner"] != row["exploratory_seat"]:
                    row["status"] = "draw" if result["winner"] == -1 else "lost"
                elif result["guest_seconds"] is None:
                    row["status"] = "duration_unresolved"
                elif teams is None or tuple(team[0] for team in teams) != result["characters"]:
                    row["status"] = "lineup_unresolved"
                elif not self._windows:
                    row["status"] = "no_positive_window"
                else:
                    try:
                        row["status"] = self._publish(row)
                    except (OSError, ValueError) as error:
                        row["status"] = "archive_error"
                        row["error"] = str(error)
                _append_round(self.archive, row)
        finally:
            self._meta = self._pinned_state = None
        return row


def exploration_metrics(archive, *, reproduced_signatures=()):
    """Use every verified exploratory round as the denominator, including losses and draws."""
    archive = Path(archive)
    status = Counter()
    novel, gaps = set(), set()
    verified = 0
    path = archive / "rounds.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as rounds:
            for line in rounds:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("schema") != ROUND_SCHEMA or not row.get("verified"):
                    continue
                verified += 1
                status[row["status"]] += 1
                signature = row.get("signature_id")
                if signature is not None:
                    group = novel if row["novelty"]["classification"] == "novel_supported" else gaps
                    group.add(signature)
    reproduced = novel.intersection(reproduced_signatures)
    return {"verified_exploration_rounds": verified, "round_statuses": dict(status),
            "unique_novel_tactics_archived": len(novel), "unique_coverage_gaps_archived": len(gaps),
            "unique_novel_tactics_reproduced": len(reproduced),
            "unique_novel_tactics_reproduced_per_verified_round": len(reproduced) / verified if verified else None}
