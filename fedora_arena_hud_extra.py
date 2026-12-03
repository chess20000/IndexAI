"""Decode public information from the native battle HUD draw state."""

from __future__ import annotations

import struct
from typing import NamedTuple

from game_state import _valid_pointer


_HUD_ROOT = 0x08A465A8
_BATTLE_RULES_ROOT = 0x08A4657C
_TIMER_UNITS_PER_SECOND = 1920
_QUAD_UV_OFFSET = 0x20
_TENS_QUAD, _ONES_QUAD, _CENTER_QUAD, _UNLIMITED_QUAD = (0x4D8, 0x518, 0x598, 0x558)

TIMER_PATHS = (
    (_BATTLE_RULES_ROOT, (0x4, 0x8), 4),
    *((_HUD_ROOT, (quad + _QUAD_UV_OFFSET,), 16)
      for quad in (_TENS_QUAD, _ONES_QUAD, _CENTER_QUAD, _UNLIMITED_QUAD)),
)

# Battle rules and HUD pointers, countdown conversion, and the unlimited mark draw.
TIMER_SIGNATURES = (
    (0x08865E9C, bytes.fromhex("a4 08 02 3c a4 08 03 3c 7c 65 55 8c 71 0d 21 0e a8 65 72 8c")),
    (0x08865EC4, bytes.fromhex("b6 5a 21 0e 21 20 a0 02 21 28 40 00 ff ff 02 24 92 00 a2 10")),
    (0x08856A4C, bytes.fromhex("04 00 83 8c 08 00 62 8c 01 00 42 24 08 00 e0 03 01 00 42 2c")),
    (0x08856AF4, bytes.fromhex(
        "04 00 03 8e 88 88 02 3c 89 88 42 34 08 00 64 8c 18 00 82 00 "
        "c3 1f 04 00 10 10 00 00 21 10 44 00 83 12 02 00 23 20 43 00",
    )),
    (0x08866120, bytes.fromhex("69 7e 24 0e 58 05 44 26 cf 97 21 0a 98 03 44 26")),
)


def _quad_uv(left: int, right: int, top: int) -> bytes:
    bottom = 0x440
    return struct.pack("<8H", left, top, left, bottom, right, bottom, right, top)


_DIGIT_UVS = tuple(_quad_uv(digit * 0x100, (digit + 1) * 0x100, 0x2E0) for digit in range(10))
_UNLIMITED_UVS = _quad_uv(0xA00, 0xC00, 0x300)


def decode_timer_hud(hud_header: bytes | None,
                     timer_fields: tuple[bytes | None, ...]) -> int | None:
    """Decode one active HUD batch. An observed unlimited mark is represented by -1."""
    if not hud_header or not hud_header[0] or len(timer_fields) != len(TIMER_PATHS):
        return None
    scalar, tens, ones, center, unlimited = timer_fields
    if scalar is None or len(scalar) != 4:
        return None
    remaining, = struct.unpack("<i", scalar)
    if remaining == -1:
        return -1 if unlimited == _UNLIMITED_UVS else None
    if remaining < 0:
        return None
    seconds = remaining // _TIMER_UNITS_PER_SECOND
    if seconds < 10:
        return seconds if center == _DIGIT_UVS[seconds] else None
    if seconds <= 99:
        first, second = divmod(seconds, 10)
        if tens == _DIGIT_UVS[first] and ones == _DIGIT_UVS[second]:
            return seconds
    return None


GAUGE_PATHS = (
    (_HUD_ROOT, (0x20,), 0x50),
    (_HUD_ROOT, (0x1290,), 0x3C),
)

GAUGE_SIGNATURES = (
    (0x08867C30, bytes.fromhex("70 04 63 86 a4 12 02 8e 06 00 62 10 2a 10 43 00")),
    (0x08867C60, bytes.fromhex("21 88 d2 02 6e 04 70 86 ac 12 22 8e 31 02 02 52 68 00 26 8e")),
    (0x0886400C, bytes.fromhex("b0 00 11 8e 80 19 02 00 00 11 02 00 23 18 62 00 90 12 07 8e 08 00 c6 84")),
    (0x08863E20, bytes.fromhex(
        "21 10 52 00 b0 00 44 8c 00 19 05 00 80 11 05 00 23 10 43 00 "
        "21 80 82 00 00 00 12 86 02 00 16 86",
    )),
    (0x08865A30, bytes.fromhex("0c 00 13 26 4c 00 04 26 07 00 40 10 01 00 94 26 9e f4 20 0e c4 12 4c c6")),
)

_ENERGY_CAPS = (500, 800, 1000)
_ENERGY_WIDTHS = (52, 32, 22)
_ASSIST_DIM = 0x3E19999A
_ASSIST_LIT = 0x3F800000


class PublicFighterGauge(NamedTuple):
    """Visible per-side gauge state in native PSP HUD pixels."""

    od_segments: int | None
    heat_level: int | None
    energy_pixels: int | None
    assist_lit: bool | None


def _single_float(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _gauge_fill_pixels(energy: int, od_segments: int) -> int:
    pixels = 0
    lower = 0
    for cap, width in zip(_ENERGY_CAPS[:od_segments], _ENERGY_WIDTHS[:od_segments], strict=True):
        if energy < cap:
            proportion = _single_float((energy - lower) / (cap - lower))
            cropped = _single_float(width * _single_float(1.0 - proportion))
            return pixels + width - int(cropped)
        pixels += width
        lower = cap
    return pixels


def decode_gauge_hud(hud_header: bytes | None, gauge_fields: tuple[bytes | None, ...]
                     ) -> tuple[PublicFighterGauge | None, PublicFighterGauge | None]:
    """Read both HUD gauges after the caller has validated their actor order."""
    if not hud_header or len(hud_header) < 0x1C or not hud_header[0] or len(gauge_fields) != len(GAUGE_PATHS):
        return None, None
    handles, resources = gauge_fields
    if handles is None or resources is None or len(handles) != 0x50 or len(resources) != 0x3C:
        return None, None

    widths = struct.unpack_from("<3f", hud_header, 0x10)
    energies = struct.unpack_from("<2i", resources)
    caps = struct.unpack_from("<3i", resources, 0x8)
    od_frames = struct.unpack_from("<2i", resources, 0x14)
    heat_levels = struct.unpack_from("<2i", resources, 0x1C)
    assist_alphas = struct.unpack_from("<2I", resources, 0x34)
    assist_actors = struct.unpack_from("<3I", handles)[::2]
    frame_handles = struct.unpack_from("<2i", handles, 0x18)
    heat_handles = struct.unpack_from("<2i", handles, 0x48)
    gauges = []
    for seat in range(2):
        segments = heat = pixels = assist_lit = None
        # The alternate overdrive overlay has its own artwork and bar behavior.
        if resources[0x2E + seat] == 0:
            if frame_handles[seat] >= 0 and 1 <= od_frames[seat] <= 3:
                segments = od_frames[seat]
                energy = energies[seat]
                if widths == _ENERGY_WIDTHS and caps == _ENERGY_CAPS and 0 <= energy <= caps[segments - 1]:
                    pixels = _gauge_fill_pixels(energy, segments)
            level = heat_levels[seat]
            if 0 <= level <= 3 and (level > 0) == (heat_handles[seat] >= 0):
                heat = level
        if _valid_pointer(assist_actors[seat]) and assist_alphas[seat] in (_ASSIST_DIM, _ASSIST_LIT):
            assist_lit = assist_alphas[seat] == _ASSIST_LIT
        gauge = PublicFighterGauge(segments, heat, pixels, assist_lit)
        gauges.append(gauge if any(value is not None for value in gauge) else None)
    return gauges[0], gauges[1]


_HUD_SPRITE_HANDLE_LIMIT = 0x48
_CHARACTER_HUD_DISPATCH = (0x08867D68, bytes.fromhex("08 00 02 24 5e 02 a2 10 0b 00 02 24 fa 01 a2 10"))

# Character dispatch, initialization of the base sprite, and the persistent
# and temporary indicator paths.
ITSUWA_SIGNATURES = (
    _CHARACTER_HUD_DISPATCH,
    (0x088644C8, bytes.fromhex(
        "21 28 40 00 f8 46 04 8e 38 00 22 ae 36 ce 20 0e 21 30 00 00 "
        "ff ff 02 24 3c 91 21 0a 3c 00 22 ae",
    )),
    (0x088650BC, bytes.fromhex(
        "30 00 24 8e 39 ff 80 10 ff ff 02 24 3c 00 23 8e 37 ff 62 14 "
        "1c 00 bf 8f 7c 13 50 8e",
    )),
    (0x08868560, bytes.fromhex(
        "82 9b 22 0e 00 00 00 00 30 00 34 8e 21 98 40 00 21 10 d2 02 f3 00 74 12 74 13 50 8c",
    )),
    (0x088685CC, bytes.fromhex(
        "a4 08 03 3c f8 46 64 8c 3c 00 22 ae 21 28 40 00 36 ce 20 0e "
        "01 00 06 24 34 00 33 ae 5f 9f 21 0a 30 00 33 ae",
    )),
    (0x088688EC, bytes.fromhex("34 00 34 ae 5f 9f 21 0a 30 00 33 ae")),
)

# Character dispatch, the persistent base sprite and its per-icon transition
# checks, and the rendered mask saved in the seat's HUD cache.
TSUCHIMIKADO_SIGNATURES = (
    _CHARACTER_HUD_DISPATCH,
    (0x088645AC, bytes.fromhex(
        "21 28 40 00 f8 46 04 8e 1c 00 22 ae 36 ce 20 0e 21 30 00 00 "
        "21 20 20 02 21 10 00 00 ff ff 05 24 04 00 03 24 01 00 42 24 "
        "20 00 85 ac fd ff 43 14 04 00 84 24",
    )),
    (0x08865008, bytes.fromhex(
        "18 00 22 8e 24 10 82 00 06 00 40 10 80 10 03 00 21 10 51 00 "
        "20 00 44 8c ff ff 03 24 60 ff 83 50 21 50 00 00",
    )),
    (0x08868714, bytes.fromhex(
        "08 00 a3 8f 04 00 a6 8f 01 00 05 24 21 10 72 00 60 13 43 8c 04 20 a5 02 24 10 c4 00",
    )),
    (0x08868794, bytes.fromhex(
        "a4 08 03 3c f8 46 64 8c 20 00 62 ae 21 28 40 00 36 ce 20 0e 01 00 06 24",
    )),
    (0x088687C4, bytes.fromhex("04 00 a3 8f 01 00 f7 26 60 9f 21 0a 18 00 23 ae")),
)


def decode_itsuwa_hud(hud_header: bytes | None, hud_seats: tuple[bytes | None, ...]
                      ) -> tuple[int | None, int | None]:
    """Return whether the mark indicator is lit for each Itsuwa seat."""
    if not hud_header or not hud_header[0] or len(hud_seats) != 2:
        return None, None
    marks = []
    for raw in hud_seats:
        mark = None
        if raw is not None and len(raw) >= 0x40 and struct.unpack_from("<I", raw)[0] == 11:
            element, _, base_handle, transition_handle = struct.unpack_from("<4i", raw, 0x30)
            # The transition sprite expires, then the base sprite draws the mark.
            if (0 <= element <= 4 and -1 <= base_handle < _HUD_SPRITE_HANDLE_LIMIT
                    and -1 <= transition_handle < _HUD_SPRITE_HANDLE_LIMIT
                    and (base_handle >= 0 or transition_handle >= 0)):
                mark = int(element != 0)
        marks.append(mark)
    return marks[0], marks[1]


def decode_tsuchimikado_hud(hud_header: bytes | None, hud_seats: tuple[bytes | None, ...]
                            ) -> tuple[int | None, int | None]:
    """Return visible origami bits in north, west, south and east order."""
    if not hud_header or not hud_header[0] or len(hud_seats) != 2:
        return None, None
    masks = []
    for raw in hud_seats:
        mask = None
        if raw is not None and len(raw) >= 0x30 and struct.unpack_from("<I", raw)[0] == 8:
            candidate, base_handle, *transitions = struct.unpack_from("<6i", raw, 0x18)
            # Each active icon remains in the base sprite after its transition ends.
            if (0 <= candidate < 16 and 0 <= base_handle < _HUD_SPRITE_HANDLE_LIMIT
                    and all(-1 <= handle < _HUD_SPRITE_HANDLE_LIMIT for handle in transitions)):
                mask = candidate
        masks.append(mask)
    return masks[0], masks[1]
