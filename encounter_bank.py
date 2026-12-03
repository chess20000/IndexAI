"""Save authentic Survival openings from already running loopback workers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import time
from uuid import uuid4

from game_state import (
    GameStateReader, _BATTLE_SIGNATURE, _BATTLE_SIGNATURE_ADDRESS,
    _IDENTIFIER, _IDENTIFIER_ADDRESS, _SURVIVAL_STAGE,
)
from ppsspp import PPSSPPClient, PPSSPPError


PROJECT = Path(__file__).resolve().parent
TEAM = (5, 8)
SETUP_PHASES = (4, 5, 6)
_RETRY_PHASES = (*SETUP_PHASES, 7)
LOAD_METRICS = ("cpu", "ram", "gpu", "vram")
STATUS_MAX_AGE = 15
_PPST_HEADER_SIZE = 176
_MAX_SNAPSHOT_SIZE = 128 * 1024 * 1024
_RAM_BASE = 0x08000000
_SAVE_SECTION = b"SaveStart".ljust(16, b"\0")
_MEMORY_SECTION = b"Memory".ljust(16, b"\0")
_HARD_LOSS_WINS = 5
_DRILL_FOLDER = re.compile(r"stage-[0-9]{2}-[0-9a-f]{32}")


@dataclass(frozen=True)
class Target:
    port: int
    pid: int


def _target(value: str) -> Target:
    try:
        port, pid = map(int, value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected PORT:PID") from error
    if not 1 <= port <= 65535 or pid <= 0:
        raise argparse.ArgumentTypeError("Expected a valid debugger port and positive PID")
    return Target(port, pid)


def _budget(status: dict) -> bool:
    try:
        now = datetime.now(timezone.utc)
        measured = datetime.fromisoformat(status["at"])
        resources = status["resources"]
        limit = float(resources["limit"])
        return (
            status["state"] == "running"
            and 0 <= (now - measured).total_seconds() <= STATUS_MAX_AGE
            and 0 < limit <= 100
            and all(0 <= float(resources["latest"][metric]) < limit for metric in LOAD_METRICS)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _workers(status: dict, names: list[str]) -> list[Target]:
    return [
        Target(row["port"], row["emulator_pid"])
        for row in status.get("workers", ())
        if row.get("emulator_pid") and (not names or row["name"] in names)
    ]


def _lineup(reader, battle):
    return tuple(
        (fighter.character, reader.support_character(slot), fighter.hp, fighter.max_hp, fighter.overdrive_hp)
        for slot, fighter in enumerate(battle.fighters)
    )


def _opening(
    reader: GameStateReader, minimum: int, expected_lineup=None, *, phases=SETUP_PHASES,
) -> tuple[int, int, int, int] | None:
    battle = reader.sample(native_survival=True)
    if battle is None or not battle.survival or not minimum <= battle.stage + 1 <= 30:
        return None
    phase = battle.survival_phase
    if phase not in phases:
        return None
    player, enemy = battle.fighters
    if player.character != TEAM[0] or (player.hp <= 0 and player.overdrive_hp <= 0) or enemy.hp != enemy.max_hp:
        return None
    if reader.support_character(0) != TEAM[1]:
        return None
    assist = reader.support_character(1)
    if assist is None or not 0 <= assist < 18:
        return None
    if expected_lineup is not None and _lineup(reader, battle) != expected_lineup:
        return None
    return battle.stage + 1, enemy.character, assist, phase


@dataclass(frozen=True)
class _SavedRAM:
    memory: memoryview

    def read_bytes(self, address: int, size: int) -> bytes:
        start = address - _RAM_BASE
        if start < 0 or size < 0 or start + size > len(self.memory):
            raise ValueError("PSP address is outside saved RAM")
        return self.memory[start:start + size].tobytes()


def _decode_snapshot(path: Path) -> bytes:
    # Serializer.cpp writes a revision-5 chunk header and a fixed title, then the payload.
    with path.open("rb") as stream:
        header = stream.read(_PPST_HEADER_SIZE)
        if len(header) != _PPST_HEADER_SIZE:
            raise ValueError("Incomplete PPSSPP header")
        revision, codec, packed_size, raw_size = struct.unpack_from("<4I", header)
        if revision != 5 or codec not in (0, 2):
            raise ValueError("Unsupported PPSSPP snapshot format")
        if not 0 < packed_size <= _MAX_SNAPSHOT_SIZE or not 0 < raw_size <= _MAX_SNAPSHOT_SIZE:
            raise ValueError("Invalid PPSSPP snapshot size")
        payload = stream.read(packed_size + 1)
    if len(payload) != packed_size:
        raise ValueError("PPSSPP payload length does not match the header")
    if codec == 0:
        if packed_size != raw_size:
            raise ValueError("Uncompressed PPSSPP payload length is invalid")
        return payload
    try:
        import zstandard
    except ImportError as exc:
        raise ValueError("Opener validation requires the zstandard Python package") from exc
    try:
        frame = zstandard.get_frame_parameters(payload)
        if frame.window_size > _MAX_SNAPSHOT_SIZE or frame.content_size not in (raw_size, zstandard.CONTENTSIZE_UNKNOWN):
            raise ValueError("Zstandard size does not match the PPSSPP header")
        decoded = zstandard.ZstdDecompressor().decompress(
            payload, max_output_size=raw_size, allow_extra_data=False,
        )
    except zstandard.ZstdError as exc:
        raise ValueError(f"Invalid PPSSPP compressed payload: {exc}") from exc
    if len(decoded) != raw_size:
        raise ValueError("Decoded PPSSPP payload length is invalid")
    return decoded


def _snapshot_ram(path: Path) -> _SavedRAM:
    decoded = _decode_snapshot(path)
    if len(decoded) < 64 or not decoded.startswith(_SAVE_SECTION):
        raise ValueError("Missing SaveStart section")
    version, _, git_size = struct.unpack_from("<3I", decoded, 16)
    # SaveStart v3–5 has generation, git-version string and savedata generation before Memory.
    memory_section = 32 + git_size
    start = memory_section + 32
    if version not in (3, 4, 5) or start > len(decoded) or decoded[memory_section:memory_section + 16] != _MEMORY_SECTION:
        raise ValueError("Missing supported Memory section")
    memory_version, _, cookie, size = struct.unpack_from("<4I", decoded, memory_section + 16)
    if memory_version != 3 or cookie != 0x42 or size not in (32 * 1024**2, 64 * 1024**2) or start + size > len(decoded):
        raise ValueError("Invalid saved PSP RAM region")
    return _SavedRAM(memoryview(decoded)[start:start + size])


def inspect_saved_opening(
    path: Path, *, minimum: int = 1, expected_lineup=None, phases=SETUP_PHASES,
) -> tuple[int, int, int, int] | None:
    """Read the actual saved stage, opponent, support and setup phase."""
    try:
        ram = _snapshot_ram(path)
        if (
            ram.read_bytes(_IDENTIFIER_ADDRESS, len(_IDENTIFIER)) != _IDENTIFIER
            or ram.read_bytes(_BATTLE_SIGNATURE_ADDRESS, len(_BATTLE_SIGNATURE)) != _BATTLE_SIGNATURE
        ):
            raise ValueError("Snapshot does not match the supported PSP game signature")
        reader = GameStateReader(ram)
        reader.identified = True  # The saved executable was checked directly above.
        return _opening(reader, minimum, expected_lineup, phases=phases)
    except ValueError as exc:
        raise PPSSPPError(f"Opener snapshot validation failed: {exc}") from exc


def _save_opening(
    reader: GameStateReader, target: Target, opening: tuple[int, int, int, int],
    directory: Path, timeout: float, *, expected_lineup=None, phases=SETUP_PHASES,
) -> Path | None:
    stage, enemy, assist, phase = opening
    path = directory / f"stage{stage:02d}-enemy{enemy:02d}-assist{assist:02d}.ppst"
    if path.exists():
        return None
    if reader.client.version().get("pid") != target.pid:
        raise PPSSPPError("Debugger PID changed before capture")
    temporary = directory / f".opening-{uuid4().hex}.ppst"
    try:
        reader.client.request("game.state.save", path=temporary.as_posix(), wait=True, _timeout=timeout)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise OSError("The emulator did not write a complete snapshot")
        saved = inspect_saved_opening(temporary, minimum=stage, expected_lineup=expected_lineup, phases=phases)
        if saved is None or saved[:3] != opening[:3] or saved[3] < phase:
            return None
        # Publish the completed file atomically, without replacing an existing matchup.
        try:
            os.link(temporary, path)
        except FileExistsError:
            return None
        return path
    finally:
        temporary.unlink(missing_ok=True)


def save_current_opening(
    reader: GameStateReader, port: int, pid: int, directory: Path, *, minimum: int = 8,
) -> Path | None:
    """Save a verified setup while the owning controller is waiting to start the fight."""
    opening = _opening(reader, minimum)
    if opening is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    return _save_opening(reader, Target(port, pid), opening, directory, 6.0)


def _write_drill_record(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{uuid4().hex}.json")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _copy_drill_snapshot(source: Path, destination: Path, digest: str) -> None:
    with source.open("rb") as stream:
        payload = stream.read(_MAX_SNAPSHOT_SIZE + _PPST_HEADER_SIZE + 1)
    if (
        not 0 < len(payload) <= _MAX_SNAPSHOT_SIZE + _PPST_HEADER_SIZE
        or hashlib.sha256(payload).hexdigest() != digest
    ):
        raise PPSSPPError(f"Hard-loss drill snapshot digest does not match {source}")
    with destination.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


class NativeLossOpeners:
    """Save verified losses and the costly win immediately preceding a low-health loss."""

    def __init__(self, reader, target: Target, scratch: Path, archive: Path, run_id: str, checkpoint_sha256: str):
        self.reader = reader
        self.target = target
        self.scratch = scratch
        self.archive = archive
        self.run_id = run_id
        self.checkpoint_sha256 = checkpoint_sha256
        self._checked = set()
        self._saved = {}
        self._previous_win = None

    def prepare(self, battle) -> None:
        if battle is None or not battle.survival or battle.survival_phase not in SETUP_PHASES:
            return
        stage = battle.stage + 1
        check = stage, battle.survival_phase
        if stage in self._saved or check in self._checked:
            return
        self._checked.add(check)
        try:
            opening = _opening(self.reader, stage)
            if opening is None or opening[0] != stage:
                return
            lineup = _lineup(self.reader, battle)
            path = _save_opening(self.reader, self.target, opening, self.scratch, 6.0, expected_lineup=lineup)
            if path is not None:
                identity = inspect_saved_opening(path, minimum=stage, expected_lineup=lineup)
                if identity is not None:
                    self._saved[stage] = path, identity, lineup
        except (OSError, PPSSPPError) as exc:
            print(f"Native opener skipped at stage {stage}: {exc}", flush=True)

    @staticmethod
    def _matches_result(saved, result):
        _, identity, lineup = saved
        return identity[0] == result["stage"] and lineup[0] == (
            result["self_id"], result["self_support_id"], result["starting_hp"],
            result["max_hp"], result["starting_overdrive"],
        ) and lineup[1][:2] == (result["opponent_id"], result["opponent_support_id"])

    @staticmethod
    def _publish_snapshot(saved, result, staging, relative):
        path, identity, lineup = saved
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _copy_drill_snapshot(path, staging / relative, digest)
        return {
            "stage": result["stage"], "phase": identity[3], "lineup": lineup,
            "opener": relative.as_posix(), "sha256": digest, "result": result,
        }

    def finish(self, result: dict, *, verified_loss: bool) -> None:
        stage = result["stage"]
        saved = self._saved.pop(stage, None)
        previous, self._previous_win = self._previous_win, None
        try:
            if not verified_loss:
                if (saved is not None and result["won"] is True and result["native_start"]
                        and result["source"] == "stage_advanced" and self._matches_result(saved, result)):
                    self._previous_win = saved, result
                    saved = None
                return
            if saved is None:
                print(f"No validated setup snapshot for native loss at stage {stage}", flush=True)
                return
            if not self._matches_result(saved, result):
                print(f"Setup snapshot does not match native loss at stage {stage}", flush=True)
                return
            loss_path = Path(saved[0].name)
            prior_path = None
            self.archive.parent.mkdir(parents=True, exist_ok=True)
            staging = self.archive.with_name(f".{self.archive.name}-{uuid4().hex}.tmp")
            staging.mkdir()
            try:
                record = {
                    "schema": 1, "run_id": self.run_id, "checkpoint_sha256": self.checkpoint_sha256,
                    **self._publish_snapshot(saved, result, staging, loss_path),
                }
                if previous is not None:
                    preceding, win = previous
                    # A costly win matters only if the game actually carries low health into the loss.
                    if (win["stage"] == stage - 1 and result["starting_hp"] * 4 < result["max_hp"] * 3
                            and (win["starting_hp"] - win["self_hp"]) * 4 >= win["max_hp"]):
                        prior_path = Path("preceding-win") / preceding[0].name
                        (staging / prior_path.parent).mkdir()
                        try:
                            record["preceding_win"] = self._publish_snapshot(preceding, win, staging, prior_path)
                        except (OSError, PPSSPPError) as exc:
                            print(f"Preceding-win archival skipped at stage {win['stage']}: {exc}", flush=True)
                            (staging / prior_path).unlink(missing_ok=True)
                            (staging / prior_path.parent).rmdir()
                            prior_path = None
                _write_drill_record(staging / "manifest.json", record)
                os.rename(staging, self.archive)
            finally:
                if staging.is_dir():
                    (staging / loss_path).unlink(missing_ok=True)
                    if prior_path is not None:
                        (staging / prior_path).unlink(missing_ok=True)
                        (staging / prior_path.parent).rmdir()
                    (staging / "manifest.json").unlink(missing_ok=True)
                    staging.rmdir()
            print(f"Archived native loss opener at stage {stage}: {self.archive / loss_path}", flush=True)
            if "preceding_win" in record:
                print(f"Archived costly stage {stage - 1} win before loss: {self.archive / prior_path}", flush=True)
        except (OSError, PPSSPPError) as exc:
            print(f"Native opener archival skipped at stage {stage}: {exc}", flush=True)
        finally:
            for discarded in (saved, previous[0] if previous is not None else None):
                if discarded is None:
                    continue
                try:
                    discarded[0].unlink(missing_ok=True)
                except OSError as exc:
                    print(f"Native opener scratch cleanup deferred: {exc}", flush=True)


class SurvivalRetry:
    """Keep one private opener and replay it after a confirmed training loss."""

    def __init__(self, reader, port, pid, directory, neural, *, hard_loss_drill_dir=None):
        self.reader = reader
        self.target = Target(port, pid)
        self.directory = directory
        self.neural = neural
        self.base_temperature = neural.temperature
        self.path = None
        self.identity = None
        self.digest = None
        self.generation = None
        self.retry_count = 0
        self.clean_prefix = 0
        self.run_reloads = 0
        self.opening_phase = None
        self.hard_loss_drill_dir = Path(hard_loss_drill_dir).resolve() if hard_loss_drill_dir is not None else None
        self.drill: tuple[Path, dict] | None = None
        self._drill_lock = None

    def __enter__(self):
        if self.hard_loss_drill_dir is not None:
            import msvcrt

            self.hard_loss_drill_dir.mkdir(parents=True, exist_ok=True)
            lock = (self.hard_loss_drill_dir / ".worker.lock").open("a+b")
            try:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                self.drill = self._pending_drill()
            except BaseException:
                lock.close()
                raise
            self._drill_lock = lock
        return self

    def __exit__(self, *_exc):
        if self._drill_lock is not None:
            self._drill_lock.close()

    def _pending_drill(self) -> tuple[Path, dict] | None:
        pending = None
        for folder in self.hard_loss_drill_dir.iterdir():
            if not _DRILL_FOLDER.fullmatch(folder.name):
                continue
            if folder.resolve() != folder:
                raise ValueError(f"Unexpected hard-loss drill archive link: {folder}")
            record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("schema") != 1 or record.get("status") not in {"pending", "mastered"}:
                raise ValueError(f"Invalid hard-loss drill archive at {folder}")
            if record["status"] == "pending":
                if pending is not None or record.get("model") != str(self.neural.path.resolve()):
                    raise ValueError(f"Cannot identify a single pending drill for this checkpoint at {folder}")
                pending = folder, record
        return pending

    def resume_pending(self) -> None:
        if self.drill is None:
            return
        folder, record = self.drill
        if "drill_phase" not in record:
            # Legacy recorded wins have no native clock evidence for a target.
            record = {
                **record, "previous_untimed_streak": record.get("streak", 0), "streak": 0,
                "drill_phase": "streak", "streak_win_times_us": [], "target_guest_us": None,
                "best_guest_us": None, "time_trial_best_us": None,
            }
            _write_drill_record(folder / "manifest.json", record)
            self.drill = folder, record
        try:
            stage, phase = record["stage"], record["phase"]
            lineup = tuple(tuple(player) for player in record["lineup"])
            streak = record["streak"]
            times = record["streak_win_times_us"]
            drill_phase = record["drill_phase"]
            target = record["target_guest_us"]
            losses = record["losses"]
            attempts = record["attempts"]
            recorded_generation = record["latest_generation"]
            if (
                type(stage) is not int or not 1 <= stage <= 30 or phase not in _RETRY_PHASES
                or len(lineup) != 2 or any(len(player) != 5 or any(type(v) is not int for v in player) for player in lineup)
                or lineup[0][:2] != TEAM or any(not 0 <= value < 18 for value in lineup[1][:2])
                or type(streak) is not int or not isinstance(times, list) or streak != len(times)
                or any(type(duration) is not int or duration <= 0 for duration in times)
                or drill_phase not in {"streak", "time_trial"}
                or (drill_phase == "streak" and (streak >= _HARD_LOSS_WINS or target is not None))
                or (drill_phase == "time_trial" and (
                    streak != _HARD_LOSS_WINS or target != sum(times) / (2 * _HARD_LOSS_WINS)
                ))
                or any(
                    value is not None and (type(value) is not int or value <= 0)
                    for value in (record["best_guest_us"], record["time_trial_best_us"])
                )
                or type(losses) is not int or losses < 1 or type(attempts) is not int or attempts < streak
                or type(recorded_generation) is not int
                or self.neural.updates < recorded_generation or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            ):
                raise ValueError("Invalid pending drill progress")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot resume hard-loss drill at {folder}: {error}") from error
        filename = f"stage{stage:02d}-enemy{lineup[1][0]:02d}-assist{lineup[1][1]:02d}.ppst"
        source = folder / filename
        if record.get("opener") != filename or source.resolve(strict=True) != source:
            raise ValueError(f"Unexpected hard-loss drill opener at {folder}")
        path = self.directory / filename
        _copy_drill_snapshot(source, path, record["sha256"])
        saved = inspect_saved_opening(path, minimum=stage, expected_lineup=lineup, phases=_RETRY_PHASES)
        if saved is None or saved[:3] != (stage, *lineup[1][:2]) or saved[3] < phase:
            raise PPSSPPError(f"Pending hard-loss drill opener no longer matches {folder}")
        self.path, self.identity, self.digest = path, (stage, lineup), record["sha256"]
        self.opening_phase = phase
        self.retry_count = losses
        self.generation = self.neural.updates
        print(f"Retry checkpoint saved: stage={stage}, phase={phase}, lineup={lineup}, sha256={self.digest}", flush=True)
        self._restore("resuming hard-loss drill", lost=False)
        print(
            f"Hard-loss drill resumed: stage={stage}, phase={drill_phase}, "
            f"streak={streak}/{_HARD_LOSS_WINS}, target_us={target}, archive={folder}", flush=True,
        )

    def prepare(self, battle):
        if not battle.survival or battle.survival_phase not in _RETRY_PHASES:
            return False
        stage = battle.stage + 1
        if self.path is not None:
            return stage == self.identity[0]
        if not battle.active:
            return self._capture(battle)
        # Some openings reach the first fighting frame between menu samples.
        # Freeze before the controller emits its first combat input.
        client = self.reader.client
        client.neutral()
        client.set_stepping(True)
        try:
            armed = self.reader.sample(native_survival=True)
            return (
                armed is not None and armed.active and armed.survival and armed.stage == battle.stage
                and self._capture(armed)
            )
        finally:
            client.set_stepping(False)

    def _capture(self, battle):
        stage = battle.stage + 1
        lineup = _lineup(self.reader, battle)
        opening = (stage, lineup[1][0], lineup[1][1], battle.survival_phase)
        if _opening(self.reader, 1, lineup, phases=_RETRY_PHASES) != opening:
            return False
        self.path = _save_opening(
            self.reader, self.target, opening, self.directory, 6.0,
            expected_lineup=lineup, phases=_RETRY_PHASES,
        )
        if self.path is None:
            return False
        self.identity = stage, lineup
        self.opening_phase = opening[3]
        with self.path.open("rb") as stream:
            self.digest = hashlib.file_digest(stream, "sha256").hexdigest()
        self.retry_count = 0
        if stage == 1:
            self.clean_prefix = self.run_reloads = 0
        self.generation = self.neural.updates
        print(
            f"Retry checkpoint saved: stage={stage}, phase={opening[3]}, lineup={lineup}, sha256={self.digest}",
            flush=True,
        )
        return True

    def require_prepared(self, battle):
        if self.path is None:
            self.prepare(battle)
        if (
            self.path is None or self.identity[0] != battle.stage + 1
            or tuple(fighter.character for fighter in battle.fighters) != tuple(row[0] for row in self.identity[1])
        ):
            raise PPSSPPError("Training fight started without its verified opening snapshot")

    def _unlock(self):
        stage = self.identity[0]
        self.path.unlink()
        self.path = None
        self.drill = None
        if self.run_reloads == 0:
            self.clean_prefix += 1
        self.neural.set_training_temperature(self.base_temperature)
        print(
            f"Retry checkpoint deleted after native win: stage={stage}, retries={self.retry_count}, "
            f"played_generation={self.generation}, updated_generation={self.neural.updates}, "
            f"clean_prefix={self.clean_prefix}, run_reloads={self.run_reloads}",
            flush=True,
        )

    def _restore(self, reason, *, lost):
        stage, lineup = self.identity
        source = self.path if self.drill is None else self.drill[0] / self.path.name
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.digest:
                raise PPSSPPError(f"Training retry snapshot changed on disk at stage {stage}")
        self.retry_count += lost
        self.run_reloads += 1
        temperature = min(3.0, self.base_temperature + 0.15 * min(self.retry_count, 6))
        if self.drill is not None:
            _, record = self.drill
            if record["drill_phase"] == "streak" and record["streak"] > 0:
                temperature = self.base_temperature
        self.neural.set_training_temperature(temperature)
        client = self.reader.client
        client.neutral()
        client.set_stepping(True)
        try:
            client.request("game.state.load", path=source.as_posix(), wait=True, _timeout=20.0)
            restored = _opening(self.reader, stage, lineup, phases=_RETRY_PHASES)
            if restored is None or restored[:3] != (stage, lineup[1][0], lineup[1][1]):
                raise PPSSPPError(f"Restored training opener does not match stage {stage} and its lineup")
            print(
                f"Retry checkpoint loaded and verified after {reason}: stage={stage}, retry={self.retry_count}, "
                f"phase={restored[3]}, played_generation={self.generation}, updated_generation={self.neural.updates}, "
                f"lineup={lineup}, temperature={temperature:g}, sha256={self.digest}",
                flush=True,
            )
            self.generation = self.neural.updates
        finally:
            client.set_stepping(False)
        return True

    def _start_drill(self, result, health_gap):
        stage, lineup = self.identity
        folder = self.hard_loss_drill_dir / f"stage-{stage:02d}-{uuid4().hex}"
        staging = folder.with_name(f".{folder.name}.tmp")
        staging.mkdir()
        _copy_drill_snapshot(self.path, staging / self.path.name, self.digest)
        record = {
            "schema": 1, "status": "pending", "stage": stage, "phase": self.opening_phase,
            "lineup": lineup, "opener": self.path.name, "sha256": self.digest,
            "model": str(self.neural.path.resolve()), "played_generation": self.generation,
            "latest_generation": self.neural.updates, "port": self.target.port,
            "initial_emulator_pid": self.target.pid, "created_at": datetime.now(timezone.utc).isoformat(),
            "required_wins": _HARD_LOSS_WINS, "streak": 0, "losses": 1, "attempts": 0,
            "drill_phase": "streak", "streak_win_times_us": [], "target_guest_us": None,
            "best_guest_us": None, "time_trial_best_us": None,
            "health_gap": health_gap, "trigger": result,
        }
        _write_drill_record(staging / "manifest.json", record)
        os.replace(staging, folder)
        self.drill = folder, record
        # Exploration for a new matchup should not inherit unrelated retries.
        self.retry_count = 0
        print(f"Hard-loss drill archived: stage={stage}, gap={100 * health_gap:.4f}pp, archive={folder}", flush=True)

    def _drill_attempt(self, result) -> bool:
        folder, record = self.drill
        won = result["won"]
        duration = result.get("guest_kill_us")
        timed_win = won is True and type(duration) is int and duration > 0
        drill_phase = record["drill_phase"]
        times = record["streak_win_times_us"]
        target = record["target_guest_us"]
        best = record["best_guest_us"]
        trial_best = record["time_trial_best_us"]
        mastered = False
        if timed_win:
            best = duration if best is None else min(best, duration)
        if drill_phase == "streak":
            if won is False:
                times = []
            elif timed_win:
                times = [*times, duration]
                if len(times) == _HARD_LOSS_WINS:
                    target = sum(times) / (2 * _HARD_LOSS_WINS)
                    drill_phase = "time_trial"
        elif drill_phase == "time_trial" and timed_win:
            trial_best = duration if trial_best is None else min(trial_best, duration)
            # Compare to the exact rational target even if it falls between two ticks.
            mastered = duration * (2 * _HARD_LOSS_WINS) <= sum(times)
            if mastered:
                drill_phase = "completed"
        streak = len(times)
        updated = {
            **record, "streak": streak, "status": "mastered" if mastered else "pending",
            "drill_phase": drill_phase, "streak_win_times_us": times, "target_guest_us": target,
            "best_guest_us": best, "time_trial_best_us": trial_best,
            "losses": record["losses"] + (won is False), "attempts": record["attempts"] + 1,
            "latest_generation": self.neural.updates, "last_attempt": result,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _write_drill_record(folder / "manifest.json", updated)
        self.drill = folder, updated
        outcome = "timed win" if timed_win else "loss" if won is False else "unresolved"
        print(
            f"Hard-loss drill {outcome}: stage={self.identity[0]}, phase={drill_phase}, "
            f"streak={streak}/{_HARD_LOSS_WINS}, kill_us={duration}, target_us={target}, best_trial_us={trial_best}, "
            f"archive={folder}", flush=True,
        )
        return mastered

    def time_trial_bonus(self, stage: int, guest_kill_us: int) -> float:
        """Reward speed only after the opener's five measured wins set a target."""
        if self.drill is None or self.path is None or stage != self.identity[0] or guest_kill_us <= 0:
            return 0.0
        _, record = self.drill
        if record["drill_phase"] != "time_trial":
            return 0.0
        return 0.4 * min(1.0, record["target_guest_us"] / guest_kill_us)

    def finish(self, result):
        stage = result["stage"]
        if self.path is None or stage != self.identity[0] or not result["native_start"]:
            raise PPSSPPError(f"Training result has no matching native opening snapshot at stage {stage}")
        won, source = result["won"], result["source"]
        native_win = won is True and source in {"stage_advanced", "survival_result"}
        if not native_win and (source != "survival_result" or (won is None and self.hard_loss_drill_dir is None)):
            raise PPSSPPError(f"Cannot confirm a native training loss at stage {stage}")
        if self.drill is not None:
            if not self._drill_attempt(result):
                return self._restore("hard-loss drill attempt", lost=won is False)
        elif self.hard_loss_drill_dir is not None and won is False:
            our_max, opponent_max = result["self_final_max_hp"], result["opponent_final_max_hp"]
            numerator = result["opponent_hp"] * our_max - result["self_hp"] * opponent_max
            denominator = our_max * opponent_max
            if 2 * numerator > denominator:
                self._start_drill(result, numerator / denominator)
                return self._restore("severe native loss", lost=True)
        if native_win:
            self._unlock()
            return False
        return self._restore("native loss" if won is False else "unresolved native result", lost=won is False)


def run(options) -> None:
    deadline = time.monotonic() + options.seconds
    directory = options.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    readers: dict[Target, GameStateReader] = {}
    seen: dict[Target, int] = {}
    errors: dict[Target, str] = {}
    saved = 0
    next_save = 0.0
    try:
        while time.monotonic() < deadline and saved < options.limit:
            try:
                status = json.loads(options.status.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(options.interval)
                continue
            targets = set(options.target or _workers(status, options.worker))
            for target in readers.keys() - targets:
                readers.pop(target).client.close()
                seen.pop(target, None)
                errors.pop(target, None)
            if _budget(status):
                for target in sorted(targets, key=lambda item: item.port):
                    now = time.monotonic()
                    if now >= deadline or saved >= options.limit:
                        break
                    try:
                        reader = readers.get(target)
                        if reader is None:
                            client = PPSSPPClient(target.port, timeout=0.7)
                            try:
                                if client.version().get("pid") != target.pid:
                                    raise PPSSPPError("Debugger PID does not match the authorized target")
                                reader = GameStateReader(client)
                                if not reader.identify():
                                    client.close()
                                    continue
                            except Exception:
                                client.close()
                                raise
                            readers[target] = reader
                        stage = struct.unpack("<H", reader.client.read_bytes(_SURVIVAL_STAGE, 2))[0] + 1
                        if stage != seen.get(target):
                            print(f"PID {target.pid} on {target.port}: observed stage {stage}", flush=True)
                            seen[target] = stage
                        if stage < options.min_stage or now < next_save:
                            continue
                        opening = _opening(reader, options.min_stage)
                        if opening is None:
                            continue
                        next_save = time.monotonic() + options.save_interval
                        path = _save_opening(reader, target, opening, directory, min(6, max(0.25, deadline - now)))
                        if path is not None:
                            saved += 1
                            print(f"Saved {path} from PID {target.pid}, observed phase {opening[3]}", flush=True)
                    except (PPSSPPError, OSError, ValueError) as error:
                        active = readers.pop(target, None)
                        if active is not None:
                            active.client.close()
                        if errors.get(target) != str(error):
                            print(f"PID {target.pid} on {target.port}: {error}", flush=True)
                            errors[target] = str(error)
            remaining = deadline - time.monotonic()
            if remaining > 0 and saved < options.limit:
                time.sleep(min(options.interval, remaining))
    finally:
        for reader in readers.values():
            reader.client.close()
    print(f"Saved {saved} opening snapshot(s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, required=True, help="Live supervisor status and load readings")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target", type=_target, action="append", help="Authorized PORT:PID, may repeat")
    selection.add_argument("--worker", action="append", default=[], help="Worker name from status, may repeat")
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "encounters")
    parser.add_argument("--min-stage", type=int, default=6)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--limit", type=int, default=3, help="Stop after this many distinct openings")
    parser.add_argument("--interval", type=float, default=0.2, help="Seconds between polling sweeps")
    parser.add_argument("--save-interval", type=float, default=2.0, help="Minimum seconds between saves")
    options = parser.parse_args()
    if not 1 <= options.min_stage <= 30 or options.limit < 1:
        parser.error("Expected a valid minimum stage and positive snapshot limit")
    if not all(math.isfinite(value) and value > 0 for value in (options.seconds, options.interval, options.save_interval)):
        parser.error("Expected finite positive timing values")
    run(options)


if __name__ == "__main__":
    main()
