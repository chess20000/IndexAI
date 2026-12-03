"""Verify the currently submitted Itsuwa HUD glyph using native quad geometry."""

from __future__ import annotations

import struct

from fedora_arena_hud_extra import decode_itsuwa_hud
from game_state import _valid_pointer


_ITSUWA_RENDER_TAIL_SIZE = 0x2000
ITSUWA_RENDER_PATHS = (
    (0x08A646CC, (), 0x18),
    (0x08A646DC, (-_ITSUWA_RENDER_TAIL_SIZE,), _ITSUWA_RENDER_TAIL_SIZE),
)
ITSUWA_RENDER_SIGNATURES = (
    # Element-specific atlas selection in the persistent sprite callback.
    (0x088650D4, bytes.fromhex(
        "7c 13 50 8e 00 11 04 00 80 29 04 00 23 28 a2 00 74 13 51 8e "
        "21 28 05 02 d0 ff a5 24 c2 f4 20 0e 21 20 c0 02",
    )),
    # Reset the write cursor and limit to the current arena.
    (0x0891B900, bytes.fromhex(
        "20 00 03 8e 50 00 07 8e 24 00 05 8e 4c 00 06 8e 34 00 23 ae "
        "23 20 a3 00 23 10 e6 00 64 00 22 ae 3c 00 24 ae f8 18 20 ae "
        "30 00 23 ae 38 00 25 ae 5c 00 26 ae 60 00 27 ae",
    )),
    (0x0891BA2C, bytes.fromhex(
        "a6 08 02 3c 80 46 48 24 a5 08 03 3c c0 4e 62 8c 5c 00 06 8d "
        "60 00 03 8d c0 48 04 00 21 10 c2 00 2b 10 43 00",
    )),
    # Commit the 0x70-byte quad and its 0x0080019F packet tag.
    (0x0891FB24, bytes.fromhex(
        "04 00 02 96 00 04 42 30 10 00 40 14 a6 08 04 3c 80 46 84 24 "
        "5c 00 82 8c 64 00 83 8c 70 00 25 26 23 10 52 00 21 18 62 00 "
        "a0 ff 63 24 64 00 83 ac 80 00 02 3c 9f 01 42 34 06 00 03 96 "
        "5c 00 85 ac 04 00 23 a6 bd 7e 24 0a 00 00 22 ae",
    )),
)
_ITSUWA_QUAD_HEADER = bytes.fromhex("9f 01 80 00 8c 00 01 00 a1 01 01")
_ITSUWA_QUAD_SIZE = 0x70
_ITSUWA_UV_ORIGINS = ((42, 56), (64, 32), (96, 32), (64, 64), (96, 64))
_ITSUWA_ICON_CENTERS = (155, 325)
_QUAD_VERTEX = struct.Struct("<2fI3f")


def _square_corners(x: int, y: int, size: int) -> frozenset[tuple[int, int]]:
    return frozenset(((x, y), (x, y + size), (x + size, y), (x + size, y + size)))


_ITSUWA_ELEMENTS_BY_UV = {
    _square_corners(x, y, 32 if element else 22): element
    for element, (x, y) in enumerate(_ITSUWA_UV_ORIGINS)
}


def decode_itsuwa_render_elements(
    hud_header: bytes | None,
    hud_seats: tuple[bytes | None, ...],
    render_fields: tuple[bytes | None, ...],
) -> tuple[int | None, int | None]:
    """Match stable native HUD submissions for actor-validated seats in an atomic sample."""
    unknown = (None, None)
    if len(render_fields) != len(ITSUWA_RENDER_PATHS):
        return unknown
    bounds, tail = render_fields
    if bounds is None or len(bounds) != 0x18 or tail is None or len(tail) != _ITSUWA_RENDER_TAIL_SIZE:
        return unknown
    first_start, first_end, second_start, second_end, cursor, limit = struct.unpack("<6I", bounds)
    if (
        not all(_valid_pointer(address) and address % 16 == 0
                for address in (first_start, first_end, second_start, second_end, cursor, limit))
        or not first_start < first_end <= second_start < second_end
        or limit not in (first_end, second_end)
    ):
        return unknown
    start = first_start if limit == first_end else second_start
    if not start <= cursor <= limit:
        return unknown

    marks = decode_itsuwa_hud(hud_header, hud_seats)
    expected = [None, None]
    for slot, (raw, mark) in enumerate(zip(hud_seats, marks)):
        if mark is not None and raw is not None:
            element, _, base_handle, transition_handle = struct.unpack_from("<4i", raw, 0x30)
            if base_handle >= 0 and transition_handle == -1:
                expected[slot] = element
    if expected == [None, None]:
        return unknown

    found = [set(), set()]
    first_offset = max(0, start - (cursor - len(tail)))
    for offset in range(first_offset, len(tail) - _ITSUWA_QUAD_SIZE + 1, 16):
        if not tail.startswith(_ITSUWA_QUAD_HEADER, offset):
            continue
        vertices = tuple(_QUAD_VERTEX.unpack_from(tail, offset + 0x10 + index * _QUAD_VERTEX.size)
                         for index in range(4))
        if not all(vertex[2] >> 24 == 0x80 and vertex[5] == 100_000.0 for vertex in vertices):
            continue
        element = _ITSUWA_ELEMENTS_BY_UV.get(frozenset(vertex[:2] for vertex in vertices))
        if element is None:
            continue
        size = 32 if element else 22
        corners = frozenset(vertex[3:5] for vertex in vertices)
        for slot, center in enumerate(_ITSUWA_ICON_CENTERS):
            if expected[slot] is not None and corners == _square_corners(center - size // 2, 43 - size // 2, size):
                found[slot].add(element)

    return tuple(element if candidates == {element} else None
                 for element, candidates in zip(expected, found, strict=True))
