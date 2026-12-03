"""Record and read public CVN matches independently of self-play rollouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from ppsspp import CVN_PLAY_SERVER

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import TextIO

    from game_state import BattleState


SOURCE = "cvn_public_ad_hoc"
SCHEMA = 1


@dataclass(frozen=True)
class PublicMatch:
    start: dict
    samples: tuple[dict, ...]
    result: dict


def _role_ids(values: Iterable[int | None], *, min_id: int = 1, max_id: int, allow_unknown: bool) -> tuple:
    ids = tuple(values)
    if len(ids) != 2 or any(
        not (allow_unknown and item is None)
        and (type(item) is not int or not min_id <= item <= max_id)
        for item in ids
    ):
        raise ValueError(f"Expected two native roster IDs between {min_id} and {max_id}")
    return ids


def _guest_clock(guest_us: int | None) -> int | None:
    if guest_us is not None and (type(guest_us) is not int or guest_us < 0):
        raise ValueError("Expected a nonnegative PSP guest clock")
    return guest_us


class PublicMatchRecorder:
    """Keep one JSONL record per native match, including all its rounds."""

    def __init__(self, directory: str | Path, *, run_id: str, sample_interval: float = 0.10):
        if not run_id or not math.isfinite(sample_interval) or sample_interval < 0:
            raise ValueError("Expected a run ID and a finite nonnegative sample interval")
        self.directory = Path(directory).resolve()
        self.run_id = run_id
        self.sample_interval = sample_interval
        self._stream: TextIO | None = None
        self._path: Path | None = None
        self._match_id: str | None = None
        self._fighters: tuple = ()
        self._start_time = self._last_at = 0.0
        self._last_input = None
        self._samples = 0

    @property
    def active(self) -> bool:
        return self._stream is not None

    def _write(self, event: str, **fields) -> None:
        row = {
            "schema": SCHEMA, "source": SOURCE, "event": event, "match_id": self._match_id,
            "at": time.time(), **fields,
        }
        self._stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def start(
        self, generation: int, fighters: Iterable[int], supports: Iterable[int | None], *,
        player_slot: int = 0, guest_us: int | None = None, model_sha256: str | None = None,
    ) -> Path:
        """Begin a match with the roster in the emulator's observed slot order."""
        if self.active:
            raise RuntimeError("Finish the current CVN match before starting another")
        if type(generation) is not int or generation < 0:
            raise ValueError("Expected the loaded policy's nonnegative generation")
        if type(player_slot) is not int or player_slot not in (0, 1):
            raise ValueError("Expected local emulator slot zero or one")
        if model_sha256 is not None and re.fullmatch(r"[0-9a-fA-F]{64}", model_sha256) is None:
            raise ValueError("Expected a 64-digit policy SHA-256")
        fighters = _role_ids(fighters, max_id=14, allow_unknown=False)
        supports = _role_ids(supports, min_id=0, max_id=16, allow_unknown=True)
        guest_us = _guest_clock(guest_us)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        match_id = uuid4().hex
        path = self.directory / f"cvn-{stamp}-{match_id}.jsonl"
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self._partial(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        stream = os.fdopen(fd, "w", encoding="utf-8", buffering=1)
        self._stream, self._path, self._match_id = stream, path, match_id
        self._fighters = fighters
        self._start_time = time.monotonic()
        self._last_at, self._last_input, self._samples = 0.0, None, 0
        try:
            self._write(
                "match_started", server=CVN_PLAY_SERVER, run_id=self.run_id,
                opponent_kind="unknown", opponent_input_observed=False,
                model_generation=generation, model_sha256=model_sha256.lower() if model_sha256 else None,
                local_seat=player_slot, fighters=fighters, supports=supports, game_time_us=guest_us,
            )
        except BaseException:
            self._stream = self._path = self._match_id = None
            stream.close()
            raise
        return path

    def sample(
        self, battle: BattleState | None, buttons: Iterable[str] | None, guest_us: int | None = None, *,
        round_number: int | None = None,
    ) -> bool:
        """Store in-game telemetry for both seats and known policy inputs for the local seat."""
        if not self.active or battle is None or battle.mode != 1:
            return False
        if tuple(fighter.character for fighter in battle.fighters) != self._fighters:
            return False
        if round_number is not None and (type(round_number) is not int or round_number < 1):
            raise ValueError("Expected a positive round number")
        payload = tuple(sorted(set(buttons))) if buttons is not None else None
        phase = battle.control[0] if battle.control is not None else None
        current = (payload, phase, round_number)
        now = time.monotonic()
        if current == self._last_input and now - self._last_at < self.sample_interval:
            return False
        self._write(
            "match_sample", sequence=self._samples + 1, elapsed_seconds=round(now - self._start_time, 6),
            game_time_us=_guest_clock(guest_us), round_number=round_number, battle=asdict(battle),
            local_buttons=payload,
        )
        self._samples += 1
        self._last_at, self._last_input = now, current
        return True

    def finish(self, reason: str, winner: int | None = None, verified: bool = False) -> Path | None:
        """Publish a match. Winner 0 is local, 1 is the peer, verified None is a draw."""
        if not self.active:
            return None
        if type(verified) is not bool or not isinstance(reason, str) or not reason:
            raise ValueError("Expected an outcome reason and a boolean verification flag")
        if winner is not None and (type(winner) is not int or winner not in (0, 1) or not verified):
            raise ValueError("Only a verified result can assign a winner")
        outcome = "unverified"
        if verified:
            outcome = {0: "win", 1: "loss", None: "draw"}[winner]
        path, stream = self._path, self._stream
        try:
            self._write(
                "match_finished", outcome=outcome, outcome_verified=verified, winner=winner,
                reason=reason, samples=self._samples, elapsed_seconds=round(time.monotonic() - self._start_time, 6),
            )
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            self._stream = self._path = self._match_id = None
            stream.close()
        self._partial(path).replace(path)
        return path

    def close(self) -> None:
        self.finish("controller_closed")

    @staticmethod
    def _partial(path: Path) -> Path:
        return path.with_suffix(".jsonl.partial")


def load_public_match(path: str | Path) -> PublicMatch:
    """Load a finalized CVN record with checked provenance and outcome."""
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) < 2 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a public match with both start and finish records")
    start, *samples, result = rows
    match_id = start.get("match_id")
    if not isinstance(match_id, str) or any(
        row.get("schema") != SCHEMA or row.get("source") != SOURCE or row.get("match_id") != match_id
        for row in rows
    ):
        raise ValueError("Inconsistent public CVN match provenance")
    if start.get("event") != "match_started" or start.get("server") != CVN_PLAY_SERVER:
        raise ValueError("Missing public CVN match header")
    if result.get("event") != "match_finished" or result.get("samples") != len(samples):
        raise ValueError("Incomplete public CVN match record")
    for index, row in enumerate(samples, 1):
        if row.get("event") != "match_sample" or row.get("sequence") != index:
            raise ValueError("Public CVN samples are out of sequence")
        if not isinstance(row.get("battle"), dict) or row["battle"].get("mode") != 1:
            raise ValueError("Expected native network battle telemetry")
    outcome, verified, winner = (result.get(key) for key in ("outcome", "outcome_verified", "winner"))
    if verified is True:
        if outcome not in ("win", "loss", "draw") or {"win": 0, "loss": 1, "draw": None}[outcome] != winner:
            raise ValueError("Inconsistent verified public CVN outcome")
    elif verified is not False or outcome != "unverified" or winner is not None:
        raise ValueError("Inconsistent unverified public CVN outcome")
    return PublicMatch(start, tuple(samples), result)


def iter_public_matches(directory: str | Path, *, include_unverified: bool = False) -> Iterator[PublicMatch]:
    """Read verified wins, losses and draws. Opt in to finalized incomplete records."""
    for path in sorted(Path(directory).glob("cvn-*.jsonl")):
        match = load_public_match(path)
        if include_unverified or match.result["outcome_verified"]:
            yield match
