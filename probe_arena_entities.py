"""Read arena actor and motion-record candidates from an isolated ULJS00329 guest.

Inspect saved RAM with --snapshot or use the already running local debugger.
This diagnostic never writes guest memory or inputs. Older debuggers require
an already paused emulator to guarantee a consistent view.
Motion records still need move-by-move validation before use as model input.
"""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import struct
import sys
import time


PROJECT = Path(__file__).resolve().parents[1] / "netplay-ai"
sys.path.insert(0, str(PROJECT))

from encounter_bank import _snapshot_ram
from game_state import (
    DISC_ID, _BATTLE_SIGNATURE, _BATTLE_SIGNATURE_ADDRESS, _BATTLE_TABLE,
    _MAIN_OBJECT_FIELDS, _MODE, _SUPPORT_ID_OFFSETS, _valid_pointer,
)
from ppsspp import PPSSPPClient, PPSSPPError


_MOTION_MANAGER = 0x08A44644
_MOTION_PRODUCER = 0x0881EAAC
_MOTION_UPDATER = 0x0881D9E4
_MOTION_OFFSET = 0x98
_MOTION_COUNT = 48
_MOTION_STRIDE = 0x28
_ACTORS = (*_MAIN_OBJECT_FIELDS, 0x0A90, 0x150C, 0x2A04, 0x3480)
_OWNER_STRIDE = 0xA7C
_ATTACHMENTS_START = 0x1C
_ATTACHMENTS_COUNT = 32
_ATTACHMENT_ENTRY = struct.Struct("<HHIII")
_REGISTERED_RENDER_MODELS = {
    (3, 9): (7, 0x53434400, 0x51, b"EF03_CARD_M00"),
    (6, 22): (9, 0x4D534D00, 0x68, b"EF06_BULLET_M00"),
}
_ATTACHMENT_DIRECTORY_PATHS = tuple(
    (_BATTLE_TABLE, (slot * _OWNER_STRIDE + _ATTACHMENTS_START,),
     _ATTACHMENTS_COUNT * _ATTACHMENT_ENTRY.size)
    for slot in range(6)
)
_SIGNATURES = (
    (_BATTLE_SIGNATURE_ADDRESS, _BATTLE_SIGNATURE),
    (_MOTION_PRODUCER, bytes.fromhex("a4 08 02 3c 44 46 43 8c")),
    (_MOTION_UPDATER, bytes.fromhex("a4 08 02 3c 44 46 44 8c")),
)
_PATHS = (
    (_MODE, (), 4),
    (_BATTLE_TABLE, (), 4),
    (_MOTION_MANAGER, (), 4),
    (_MOTION_MANAGER, (_MOTION_OFFSET,), _MOTION_COUNT * _MOTION_STRIDE),
    *((_BATTLE_TABLE, (offset,), 2) for offset in _SUPPORT_ID_OFFSETS),
    *(path for offset in _ACTORS for path in (
        (_BATTLE_TABLE, (offset,), 4),
        (_BATTLE_TABLE, (offset, 0x0C, 0x10), 12),
        (_BATTLE_TABLE, (offset, 0x1C, 0x418), 16),
    )),
)


def _word(data: bytes, offset: int = 0) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _vectors(data: bytes) -> tuple[float, float, float] | None:
    vector = struct.unpack("<3f", data)
    return vector if all(isfinite(value) and abs(value) < 1e6 for value in vector) else None


def _verify(reader) -> None:
    for address, signature in _SIGNATURES:
        if reader.read_bytes(address, len(signature)) != signature:
            raise ValueError(f"Unsupported ULJS00329 instruction signature at 0x{address:08X}")


def _read_path(reader, address: int, offsets: tuple[int, ...], size: int) -> bytes | None:
    try:
        for offset in offsets:
            pointer = _word(reader.read_bytes(address, 4))
            if not _valid_pointer(pointer):
                return None
            address = pointer + offset
        return reader.read_bytes(address, size)
    except ValueError:
        return None


def _paused_paths(client: PPSSPPClient, paths) -> tuple[bytes | None, ...]:
    """Resolve each depth with deduplicated pipelined reads while already paused."""
    pending = list(enumerate(paths))
    result = [None] * len(pending)
    while pending:
        requests = tuple(dict.fromkeys((address, 4 if offsets else size)
                                      for _, (address, offsets, size) in pending))
        data = dict(zip(requests, client.read_many(requests), strict=True))
        following = []
        for index, (address, offsets, size) in pending:
            if not offsets:
                result[index] = data[address, size]
                continue
            pointer = _word(data[address, 4])
            if _valid_pointer(pointer):
                following.append((index, (pointer + offsets[0], offsets[1:], size)))
        pending = following
    return tuple(result)


def _actors(raw) -> list[dict]:
    actors = []
    for index, offset in enumerate(_ACTORS):
        pointer, transform, fields = raw[index * 3:index * 3 + 3]
        if pointer is None or not _valid_pointer(_word(pointer)):
            continue
        character = struct.unpack_from("<H", fields, 0xE)[0] if fields is not None else None
        actors.append({
            "battle_offset": offset,
            "actor_address": _word(pointer),
            "role": "main" if offset in _MAIN_OBJECT_FIELDS else "assist_slot_candidate",
            "character": character,
            "action": fields[0] if fields is not None else None,
            "action_ticks": _word(fields, 4) if fields is not None else None,
            "position": _vectors(transform) if transform is not None else None,
        })
    return actors


def _attachment_slots(directories, actors: list[dict]) -> list[dict]:
    owner_characters = {(actor["battle_offset"] - 0x14) // _OWNER_STRIDE: actor["character"] for actor in actors}
    slots = []
    for owner, directory in enumerate(directories):
        if directory is None:
            continue
        for index, (entry_index, kind, tag, obj, generation) in enumerate(_ATTACHMENT_ENTRY.iter_unpack(directory)):
            if entry_index == index and _valid_pointer(obj):
                slots.append({
                    "owner_slot": owner, "owner_character": owner_characters.get(owner), "slot": index,
                    "object_kind": kind, "registration_tag": tag, "object_address": obj, "generation": generation,
                })
    return slots


def _attachments(read_paths, candidates: list[dict]) -> list[dict]:
    requests = []
    plans = []
    for candidate in candidates:
        obj = candidate["object_address"]
        asset = _REGISTERED_RENDER_MODELS.get((candidate["owner_character"], candidate["object_kind"]))
        known_asset = (asset is not None and candidate["slot"] < asset[0]
                       and (candidate["registration_tag"] & 0xFFFFFF00) == asset[1])
        rune = known_asset and candidate["object_kind"] == 9
        plans.append((rune, asset if known_asset else None))
        requests.extend(((obj, (), 0x14), (obj + 0x0C, (0x10,), 12)))
        if rune:
            requests.append((obj + 0x10, (0x28, 4), 2))
        if known_asset:
            requests.extend(((obj + 0x10, (0,), 0xA4), (obj + 0x10, (0x24, 0x44, 0), 16)))
    data = iter(read_paths(tuple(requests)))
    objects = []
    for candidate, (rune, asset) in zip(candidates, plans, strict=True):
        object_fields, position = next(data), next(data)
        rune_state = next(data) if rune else None
        model, name = (next(data), next(data)) if asset is not None else (None, None)
        if object_fields is None or _word(object_fields, 8) != candidate["generation"] or position is None:
            continue
        vector = _vectors(position)
        if vector is None:
            continue
        renderer = None
        if (asset is not None and model is not None and name is not None
                and struct.unpack_from("<H", object_fields)[0] == asset[2]
                and name.split(b"\0", 1)[0] == asset[3]
                and _valid_pointer(_word(object_fields, 0x10)) and _valid_pointer(_word(model, 0x24))):
            renderer = {
                "asset": asset[3].decode("ascii"), "model": _word(object_fields, 0x10),
                "descriptor": _word(model, 0x24), "model_local_setup": _word(model, 0x38),
                "pose_index": struct.unpack_from("<h", model, 0x70)[0],
                "alpha_override": model[0x73], "texture_table": _word(model, 0x88),
            }
        objects.append({
            **candidate, "position": vector,
            # The Stiyl HUD counts only phase < 2. Do not export trap arming or action selection.
            "stiyl_hud_rune": int.from_bytes(rune_state, "little") < 2 if rune_state is not None else None,
            "render_candidate": renderer,
        })
    return objects


def _motions(data: bytes | None) -> tuple[list[dict] | None, list[int]]:
    if data is None:
        return None, []
    records = []
    rejected = []
    for slot in range(_MOTION_COUNT):
        begin = slot * _MOTION_STRIDE
        if not _word(data, begin):
            continue
        lifetime = struct.unpack_from("<i", data, begin + 4)[0]
        position = _vectors(data[begin + 8:begin + 20])
        velocity = _vectors(data[begin + 24:begin + 36])
        if position is None or velocity is None:
            rejected.append(slot)
            continue
        records.append({
            "slot": slot, "position": position, "velocity": velocity,
            "lifetime_units": lifetime if lifetime > 0 else None,
        })
    return records, rejected


def unpack_frame(raw, *, guest_us: int | None = None, vblank: int | None = None) -> dict:
    mode, battle, manager, record_data, *actor_data = raw
    supports, actor_data = actor_data[:len(_SUPPORT_ID_OFFSETS)], actor_data[len(_SUPPORT_ID_OFFSETS):]
    mode_value, mode_flags = struct.unpack("<HH", mode)
    manager_address = _word(manager)
    battle_address = _word(battle)
    motions, rejected = _motions(record_data if _valid_pointer(manager_address) else None)
    return {
        "disc": DISC_ID, "guest_us": guest_us, "vblank": vblank,
        "mode": mode_value, "mode_flags": mode_flags,
        "battle_address": battle_address if _valid_pointer(battle_address) else None,
        "motion_manager": manager_address if _valid_pointer(manager_address) else None,
        "assist_roster": [int.from_bytes(value, "little") if value is not None else None for value in supports],
        "actor_candidates": _actors(actor_data) if _valid_pointer(battle_address) else [],
        "motion_candidates": motions, "motion_rejected_slots": rejected,
    }


def sample_snapshot(path: Path) -> dict:
    ram = _snapshot_ram(path)
    _verify(ram)

    def read_paths(paths):
        return tuple(_read_path(ram, *request) for request in paths)

    frame = unpack_frame(read_paths(_PATHS))
    slots = _attachment_slots(read_paths(_ATTACHMENT_DIRECTORY_PATHS), frame["actor_candidates"])
    frame["attachment_candidates"] = _attachments(read_paths, slots)
    return {"source": str(path), **frame}


def sample_live(client: PPSSPPClient, *, attachments: bool = False, attachment_slots: bool = False) -> dict:
    paths = _PATHS + _ATTACHMENT_DIRECTORY_PATHS if attachments or attachment_slots else _PATHS
    batch = client.read_batch(paths)
    if batch is None or attachments:
        before = client.request("cpu.status")
        if not before["stepping"]:
            raise PPSSPPError("Legacy debugger and attachment probes require an already paused guest")

        def read_paths(paths):
            return _paused_paths(client, paths)

        if batch is None or batch[0] != int(before["us"]):
            stamp, vblank, raw = int(before["us"]), None, read_paths(paths)
        else:
            stamp, vblank, raw = batch
        frame = unpack_frame(raw[:len(_PATHS)], guest_us=stamp, vblank=vblank)
        slots = _attachment_slots(raw[len(_PATHS):], frame["actor_candidates"])
        if attachments:
            frame["attachment_candidates"] = _attachments(read_paths, slots)
        if attachment_slots:
            frame["attachment_slot_candidates"] = slots
        after = client.request("cpu.status")
        if not after["stepping"] or before["us"] != after["us"]:
            raise PPSSPPError("The guest advanced during the paused probe")
        return frame
    stamp, vblank, raw = batch
    frame = unpack_frame(raw[:len(_PATHS)], guest_us=stamp, vblank=vblank)
    if attachment_slots:
        frame["attachment_slot_candidates"] = _attachment_slots(raw[len(_PATHS):], frame["actor_candidates"])
    return frame


def _print(frame: dict) -> None:
    print(json.dumps(frame, ensure_ascii=False, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", nargs="+", type=Path, help="One or more PPSSPP save states")
    source.add_argument("--port", type=int, help="Debugger port of the already running isolated guest")
    parser.add_argument("--pid", type=int, help="Required expected emulator PID for --port")
    parser.add_argument("--samples", type=int, default=1, help="Number of live samples")
    parser.add_argument("--interval", type=float, default=0.016, help="Wall-clock seconds between live samples")
    parser.add_argument("--attachments", action="store_true", help="Read attached objects from an already paused live guest")
    parser.add_argument("--attachment-slots", action="store_true", help="Include registrations in the same live batch")
    args = parser.parse_args()
    if args.snapshot:
        for path in args.snapshot:
            _print(sample_snapshot(path))
        return
    if not args.pid or args.pid < 1 or not 1 <= args.port <= 65535:
        parser.error("A positive expected PID and valid port are required for the live probe")
    if args.samples < 1 or not isfinite(args.interval) or args.interval < 0:
        parser.error("Use at least one sample and a nonnegative finite interval")
    with PPSSPPClient(args.port) as client:
        if client.version().get("pid") != args.pid:
            raise PPSSPPError("The debugger belongs to a different emulator process")
        if (client.status().get("game") or {}).get("id") != DISC_ID:
            raise PPSSPPError(f"The guest disc must be {DISC_ID}")
        _verify(client)
        for index in range(args.samples):
            if index and args.interval:
                time.sleep(args.interval)
            _print(sample_live(client, attachments=args.attachments, attachment_slots=args.attachment_slots))


if __name__ == "__main__":
    main()
