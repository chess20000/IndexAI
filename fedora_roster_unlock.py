"""Set the game's native roster flags in the isolated training profiles."""

from __future__ import annotations

import struct

_ROSTER = set(range(1, 17))
_STORY_UNLOCKS = {12, 13, 14}


def flag_base(client):
    # Resolve the data pointer from the relocated story unlock routine.
    upper, lower, read = struct.unpack("<III", client.read_bytes(0x08905AF8, 12))
    if upper >> 16 != 0x3C10 or lower >> 16 != 0x2603 or read != 0x906206C8:
        raise RuntimeError("Unexpected native story unlock routine")
    lower_half = (lower & 0xFFFF) - (0x10000 if lower & 0x8000 else 0)
    address = ((upper & 0xFFFF) << 16) + lower_half + 0x6C8 - 12
    if not 0x08800000 <= address <= 0x09FFFFEF:
        raise RuntimeError("The relocated roster array is outside PSP memory")
    return address


def available(client):
    flags = client.read_bytes(flag_base(client) + 1, len(_ROSTER))
    return {index for index, flag in enumerate(flags, 1) if flag & 1}


def reveal(client):
    address = flag_base(client)
    flags = client.read_bytes(address + 1, len(_ROSTER))
    missing = {index for index, flag in enumerate(flags, 1) if not flag & 1}
    if not missing <= _STORY_UNLOCKS:
        raise RuntimeError(f"Unexpected native roster flags at {address:#x}, locked IDs: {sorted(missing)}")
    # These bits are the ones the original story's character-grant routine sets.
    for index in sorted(missing):
        value = flags[index - 1] | 1
        reply = client.request("memory.write_u8", address=address + index, value=value)
        if reply.get("value") != value:
            raise RuntimeError("The native character unlock bit was not retained")
    verify(client)
    return sorted(missing)


def verify(client):
    if available(client) != _ROSTER:
        raise RuntimeError("The full roster is unavailable in a local training profile")
