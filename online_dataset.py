"""Write one append-only JSONL file for each observed CVN match."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, TextIO
from uuid import uuid4

if TYPE_CHECKING:
    from game_state import BattleState
    from policy import InputAction


class OnlineDataset:
    """Record observed input and telemetry. Seat indices are zero-based."""

    def __init__(self, directory: str | Path, sample_interval: float = 0.10):
        if not math.isfinite(sample_interval) or sample_interval < 0:
            raise ValueError("Sample interval must be finite and nonnegative")
        self.directory = Path(directory).resolve()
        self.sample_interval = sample_interval
        self._stream: TextIO | None = None
        self._path: Path | None = None
        self._match_id: str | None = None
        self._started = 0.0
        self._last_sample = -math.inf
        self._last_input = None
        self._samples = 0

    @property
    def active(self) -> bool:
        return self._stream is not None

    @staticmethod
    def _line(event: str, match_id: str, **fields) -> str:
        row = {"schema": 1, "event": event, "match_id": match_id, "at": time.time(), **fields}
        return json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"

    def begin(
        self, *, model_generation: int | None, model_source: str | Path | None,
        local_seat: int, model_sha256: str | None = None,
    ) -> Path:
        """Start a match with metadata for the policy already loaded by the controller."""
        if self.active:
            raise RuntimeError("Finish the current CVN match before starting another")
        if type(local_seat) is not int or local_seat not in (0, 1):
            raise ValueError("Local seat must be 0 or 1")
        if model_generation is not None and (type(model_generation) is not int or model_generation < 0):
            raise ValueError("Model generation must be a nonnegative integer or None")
        if model_sha256 is not None and (
            not isinstance(model_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", model_sha256) is None
        ):
            raise ValueError("Model SHA-256 must contain 64 hexadecimal digits")

        match_id = uuid4().hex
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"cvn-{stamp}-{match_id}.jsonl"
        header = self._line(
            "match_started", match_id, local_seat=local_seat, model_generation=model_generation,
            model_source=str(model_source) if model_source is not None else None,
            model_sha256=model_sha256.lower() if model_sha256 is not None else None,
        )
        stream = path.open("x", encoding="utf-8", buffering=1)
        try:
            stream.write(header)
        except BaseException:
            stream.close()
            raise
        self._stream, self._path, self._match_id = stream, path, match_id
        self._started = time.monotonic()
        self._last_sample = -math.inf
        self._last_input = None
        self._samples = 0
        return path

    def sample(
        self, battle: BattleState | None, action: InputAction | None, *, game_time_us: int | None = None,
    ) -> bool:
        """Sample ordinary frames at the configured interval and record input changes immediately."""
        if self._stream is None or self._match_id is None or battle is None or battle.mode != 1:
            return False
        if game_time_us is not None and (type(game_time_us) is not int or game_time_us < 0):
            raise ValueError("Game time must be a nonnegative integer or None")
        now = time.monotonic()
        phase = battle.control[0] if battle.control is not None else None
        current = (action, phase)
        if current == self._last_input and now - self._last_sample < self.sample_interval:
            return False
        self._stream.write(self._line(
            "match_sample", self._match_id, sequence=self._samples + 1,
            elapsed_seconds=round(now - self._started, 6), game_time_us=game_time_us,
            battle=asdict(battle), action=asdict(action) if action is not None else None,
        ))
        self._samples += 1
        self._last_sample, self._last_input = now, current
        return True

    def finish(self, *, won: bool | None = None, complete: bool, reason: str | None = None) -> Path | None:
        """Record the caller's observed result and close the match file."""
        if self._stream is None or self._match_id is None:
            return None
        if type(complete) is not bool or (won is not None and type(won) is not bool):
            raise ValueError("Complete must be boolean and won must be boolean or None")
        if not complete and won is not None:
            raise ValueError("An incomplete match cannot have a confirmed winner")
        path, stream = self._path, self._stream
        try:
            stream.write(self._line(
                "match_finished", self._match_id, complete=complete, won=won, reason=reason,
                samples=self._samples, elapsed_seconds=round(time.monotonic() - self._started, 6),
            ))
        finally:
            self._path = self._match_id = self._stream = None
            stream.close()
        return path

    def close(self) -> None:
        self.finish(complete=False, reason="controller_closed")

    def __enter__(self) -> OnlineDataset:
        return self

    def __exit__(self, exc_type, _exc, _traceback) -> None:
        try:
            self.close()
        except OSError:
            if exc_type is None:
                raise
