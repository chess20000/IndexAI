"""Conservative visibility certificate for the Vulkan GE v6 canary."""

from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
from math import ceil, floor, isfinite
import struct

import zstandard


_HEADER = struct.Struct("<8sI9s3xII")
_COMMAND = struct.Struct("<BII")
_SIDE = 8
_WIDTH = 480
_HEIGHT = 272
_STRIDE = 512
_COLOR_BYTES = _STRIDE * _HEIGHT * 4
_VRAM_BASE = 0x04000000
_VRAM_SIZE = 0x200000
_DRAW_BASES = frozenset((0, _COLOR_BYTES))
_RASTER_OPS_WITHOUT_BOUNDS = frozenset((0x05, 0x06, 0xEA, 0xF7))
_FLOAT32_PRECISION = 2.0 ** -23


class UncertifiableFrame(ValueError):
    """The trace lacks enough evidence to expose a world observation."""


@dataclass(frozen=True, slots=True)
class NativePrimitiveSignature:
    vblank: int
    ambient_alpha: int
    view: tuple[int, ...]
    projection: tuple[int, ...]
    bones: frozenset[tuple[int, ...]]
    vertex_range: tuple[int, int, int] | None = None
    world: tuple[int, ...] | None = None
    allow_non_blended: bool = False

    @classmethod
    def from_parameters(cls, parameters):
        try:
            vblank, alpha = parameters["vblank"], parameters["ambientAlpha"]
            allow_non_blended = parameters.get("allowNonBlended", False)
            range_fields = ("vertexAddressStart", "vertexAddressEnd", "vertexAddressStride")
            vertex_range = tuple(parameters[key] for key in range_fields) if any(key in parameters for key in range_fields) else None
            if vertex_range is not None:
                start, end, stride = vertex_range
                if (any(type(value) is not int for value in vertex_range) or not 0 < start < end <= 0x10000000
                        or not 0 < stride <= end - start):
                    raise UncertifiableFrame("invalid native vertex address range")
            if type(allow_non_blended) is not bool or (vertex_range is None and (allow_non_blended or "geWorld" in parameters)):
                raise UncertifiableFrame("nonblended or rigid drawing requires a native vertex address range")
            world = _decode_float24_words(parameters["geWorld"], 12, 12) if "geWorld" in parameters else None
            words = _decode_float24_words(parameters["geState"], 28 if world is not None else 40, 988)
            if ((len(words) - 28) % 12 or type(vblank) is not int or not 0 <= vblank < 2**32
                    or type(alpha) is not int or not 0 <= alpha <= 255):
                raise UncertifiableFrame("invalid native model signature")
            bones = frozenset(words[index:index + 12] for index in range(28, len(words), 12))
            return cls(vblank, alpha, words[:12], words[12:28], bones, vertex_range, world, allow_non_blended)
        except (KeyError, TypeError, ValueError, struct.error) as error:
            if isinstance(error, UncertifiableFrame):
                raise
            raise UncertifiableFrame("malformed native model signature") from error

    def bone_origins(self):
        matrices = self.bones or ((self.world,) if self.world is not None else ())
        return (tuple(_from_float24(value) for value in bone[9:]) for bone in matrices)


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    def meets(self, other):
        return (self.left <= other.right and other.left <= self.right
                and self.top <= other.bottom and other.top <= self.bottom)


@dataclass(frozen=True, slots=True)
class LocalRegionCertificate:
    submission_vblank: int
    display_vblank: int
    framebuffer: int
    region: tuple[int, int, int, int]
    changed_rgb_pixels: int
    surviving_rgb_pixels: int
    primitive_range: tuple[int, int]
    visible_pixel_center: tuple[float, float]


def _from_float24(value):
    return struct.unpack("<f", struct.pack("<I", value << 8))[0]


def _decode_float24_words(encoded, minimum, maximum):
    raw = b64decode(encoded, validate=True)
    count = len(raw) // 4
    if len(raw) % 4 or not minimum <= count <= maximum:
        raise UncertifiableFrame("invalid native model signature length")
    words = struct.unpack(f"<{count}I", raw)
    if any(word > 0xFFFFFF for word in words):
        raise UncertifiableFrame("invalid native model signature word")
    return words


def _read_dump(data):
    try:
        magic, version, title, count, buffer_size = _HEADER.unpack_from(data)
        if ((magic, version, title) != (b"PPSSPPGE", 6, b"ULJS00329")
                or not 10 <= count <= 80000 or not 1 <= buffer_size <= 16 * 1024 * 1024
                or len(data) > 16 * 1024 * 1024):
            raise UncertifiableFrame("unsupported GE dump")
        pieces = []
        offset = _HEADER.size
        for size in (count * _COMMAND.size, buffer_size):
            length, = struct.unpack_from("<I", data, offset)
            offset += 4
            section = data[offset:offset + length]
            decoded = zstandard.ZstdDecompressor().decompress(section, max_output_size=size)
            if len(decoded) != size:
                raise UncertifiableFrame("invalid section size")
            pieces.append(decoded)
            offset += length
        if offset != len(data):
            raise UncertifiableFrame("extra or truncated GE data")
    except (struct.error, zstandard.ZstdError) as error:
        raise UncertifiableFrame("invalid compressed GE dump") from error
    table, payload = pieces
    for kind, size, offset in _COMMAND.iter_unpack(table):
        if offset + size > len(payload):
            raise UncertifiableFrame("invalid GE command pointer")
        yield kind, memoryview(payload)[offset:offset + size]


class _RenderState:
    def __init__(self):
        self.reg = [0] * 256
        self.mat = {0x2A: [0] * 96, 0x3A: [0] * 12, 0x3C: [0] * 12, 0x3E: [0] * 16}
        self.offset = {code: 0 for code in self.mat}

    def update(self, opcode, value):
        self.reg[opcode] = value
        if opcode in self.mat:
            self.offset[opcode] = value & 0x7F
        elif opcode - 1 in self.mat:
            register = opcode - 1
            index = self.offset[register]
            if index < len(self.mat[register]):
                self.mat[register][index] = value
            self.offset[register] += 1

    def set_initial_registers(self, data):
        if len(data) != 512 * 4:
            raise UncertifiableFrame("unsupported initial GE register layout")
        for word, in struct.iter_unpack("<I", data[17 * 4:]):
            opcode = word >> 24
            if opcode == 0x0C:
                return
            self.update(opcode, word & 0xFFFFFF)
        raise UncertifiableFrame("initial GE registers have no terminator")

    def matches(self, signature, primitive):
        vtype = self.reg[0x12]
        if (not (primitive & 0xFFFF) or vtype & 0x800000
                or (not signature.allow_non_blended and not self.reg[0x21] & 1)
                or self.reg[0x5D] & 255 != signature.ambient_alpha
                or self.mat[0x3C] != list(signature.view) or self.mat[0x3E] != list(signature.projection)):
            return False
        if signature.vertex_range is not None and (vtype & 0x1C1800 or not vtype & 0x180):
            return False
        if signature.world is not None and tuple(self.mat[0x3A]) != signature.world:
            return False
        if not vtype & 0x600:
            return signature.world is not None and signature.vertex_range is not None
        bone_count = (vtype >> 14 & 7) + 1
        return all(tuple(self.mat[0x2A][column:column + 12]) in signature.bones
                   for column in range(0, bone_count * 12, 12))

    def require_direct_color_target(self, base):
        if (self.reg[0x9C] & 0x1FFFF0 != base or self.reg[0x9D] != _STRIDE
                or self.reg[0xD2] & 3 != 3 or self.reg[0xD3] & 1):
            raise UncertifiableFrame("drawing may alter another target or perform a clear")

    def require_disjoint_depth(self, base):
        clear = self.reg[0xD3]
        writes_depth = (bool(clear & 0x400) if clear & 1
                        else bool(self.reg[0x23] & 1) and not self.reg[0xE7] & 1)
        if writes_depth and not self._surface_disjoint(base, self.reg[0x9E], self.reg[0x9F] & 0x7FC, 2):
            raise UncertifiableFrame("depth write might alias the witness buffer")

    def draw_disjoint(self, base):
        pixel_bytes = 4 if self.reg[0xD2] & 3 == 3 else 2
        return self._surface_disjoint(base, self.reg[0x9C], self.reg[0x9D] & 0x7FC, pixel_bytes)

    def _surface_disjoint(self, base, address, stride, pixel_bytes):
        scissor, region = self.reg[0xD5], self.reg[0x16]
        width = min(scissor & 0x3FF, region & 0x3FF) + 1
        height = min(scissor >> 10 & 0x3FF, region >> 10 & 0x3FF) + 1
        return width <= stride and _memory_write_disjoint(base, address & 0x1FFFF0, stride * height * pixel_bytes)


def _transform(point, error, matrix, rows):
    values = []
    errors = []
    for row in range(rows):
        weights = (matrix[row], matrix[rows + row], matrix[2 * rows + row])
        translation = matrix[3 * rows + row]
        terms = tuple(weight * value for weight, value in zip(weights, point, strict=True))
        incoming = sum(abs(weight) * uncertainty for weight, uncertainty in zip(weights, error, strict=True))
        scale = sum(abs(term) for term in terms) + abs(translation) + incoming
        result = sum(terms) + translation
        if not isfinite(result) or not isfinite(scale) or scale > 32768:
            raise UncertifiableFrame("unbounded geometry transform")
        values.append(result)
        errors.append(incoming + 8 * _FLOAT32_PRECISION * max(1.0, scale))
    return tuple(values), tuple(errors)


def _screen_interval(value, uncertainty, w, w_error, scale, center, offset):
    if not w - w_error > 0.25 or abs(scale) > 512 or abs(center) > 4096:
        raise UncertifiableFrame(
            f"unsupported clip/viewport bounds: w={w:.6g}, w_error={w_error:.6g}, "
            f"scale={scale:.6g}, center={center:.6g}, offset={offset:.6g}"
        )
    extremes = [(numerator / denominator) * scale + center - offset
                for numerator in (value - uncertainty, value + uncertainty)
                for denominator in (w - w_error, w + w_error)]
    if any(not isfinite(item) for item in extremes):
        raise UncertifiableFrame("non-finite projection")
    return min(extremes), max(extremes)


def _vertex_layout(vtype, value, raw_vertices):
    # GE packs weights, UV, color, normal and position in that order. Each
    # component starts at its own alignment and the final stride is padded.
    through = bool(vtype & 0x800000)
    count, primitive = value & 0xFFFF, value >> 16
    texture, color, normal, position, weights = (
        vtype & 3, vtype >> 2 & 7, vtype >> 5 & 3, vtype >> 7 & 3, vtype >> 9 & 3,
    )
    bone_count = (vtype >> 14 & 7) + 1
    if (not 3 <= primitive <= 6 or (primitive == 6 and not through) or not 1 <= count <= 4096
            or vtype & ~0x9DDFFF or vtype & 0x1C1800 or not position or 1 <= color <= 3
            or weights not in (0, 1) or (through and position == 1)):
        raise UncertifiableFrame(f"unsupported suffix vertex layout: PRIM={value:#08x}, VTYPE={vtype:#08x}, "
                                 f"vertices={len(raw_vertices) if raw_vertices is not None else 0}")
    widths = (0, 1, 2, 4)
    fields = ((bone_count, widths[weights]), (2, widths[texture]),
              (1, (0, 0, 0, 0, 2, 2, 2, 4)[color]), (3, widths[normal]), (3, widths[position]))
    offset, stride, alignment = 0, 0, 1
    for components, width in fields:
        if width:
            offset = (stride + width - 1) & -width
            stride = offset + components * width
            alignment = max(alignment, width)
    stride = (stride + alignment - 1) & -alignment
    if raw_vertices is None or len(raw_vertices) != count * stride:
        raise UncertifiableFrame(f"suffix vertex size mismatch: PRIM={value:#08x}, VTYPE={vtype:#08x}, "
                                 f"expected={count * stride}, found={len(raw_vertices) if raw_vertices is not None else 0}")
    return through, position, bone_count if weights else 0, offset, stride


def _skinned_position(point, raw_weights, matrices):
    # Bound both weight-before-transform and transform-before-weight renderers.
    terms = [(weight / 128.0, _transform(point, (0.0, 0.0, 0.0), matrices[index * 12:(index + 1) * 12], 3))
             for index, weight in enumerate(raw_weights) if weight]
    position = tuple(sum(weight * value[i] for weight, (value, _) in terms) for i in range(3))
    error = tuple(4 * sum(weight * uncertainty[i] for weight, (_, uncertainty) in terms)
                  + 32 * _FLOAT32_PRECISION * max(1.0, sum(weight * abs(value[i]) for weight, (value, _) in terms))
                  for i in range(3))
    return position, error


def _primitive_bounds(state, value, raw_vertices):
    through, position, bone_count, offset, stride = _vertex_layout(state.reg[0x12], value, raw_vertices)
    matrices = {code: tuple(map(_from_float24, state.mat[code])) for code in state.mat} if not through else {}
    position_format = (None, "<3b", "<3h", "<3f")[position]
    scale = (1.0, 128.0, 32768.0, 1.0)[position]
    intervals = []
    for start in range(0, len(raw_vertices), stride):
        point = struct.unpack_from(position_format, raw_vertices, start + offset)
        spatial_coordinates = point[:2] if through else point
        if any(not isfinite(coordinate) or abs(coordinate) > 4096 * (1.0 if through else scale)
               for coordinate in spatial_coordinates):
            raise UncertifiableFrame("non-finite or unbounded vertex")
        if through:
            intervals.append((point[0], point[0], point[1], point[1]))
            continue
        point = tuple(coordinate / scale for coordinate in point)
        error = (0.0, 0.0, 0.0)
        if bone_count:
            point, error = _skinned_position(point, raw_vertices[start:start + bone_count], matrices[0x2A])
        point, error = _transform(point, error, matrices[0x3A], 3)
        point, error = _transform(point, error, matrices[0x3C], 3)
        coordinates, uncertainty = _transform(point, error, matrices[0x3E], 4)
        rectangle = []
        for row in range(2):
            rectangle.extend(_screen_interval(
                coordinates[row], uncertainty[row], coordinates[3], uncertainty[3],
                _from_float24(state.reg[0x42 + row]), _from_float24(state.reg[0x45 + row]),
                (state.reg[0x4C + row] & 0xFFFF) / 16.0,
            ))
        intervals.append(rectangle)
    # Include PSP subpixel rounding, clip rounding, and the full pixel sample footprint.
    return Rect(floor(min(r[0] for r in intervals)) - 4, floor(min(r[2] for r in intervals)) - 4,
                ceil(max(r[1] for r in intervals)) + 4, ceil(max(r[3] for r in intervals)) + 4)


def _memory_write_disjoint(base, address, size):
    start = address & (_VRAM_SIZE - 1)
    end = start + size
    return 0 < size <= _VRAM_SIZE and end <= _VRAM_SIZE and (end <= base or start >= base + _COLOR_BYTES)


def _projection_proof(data, signature, first, last, total, base, region, *, continued=False, address_matches=None):
    state = _RenderState()
    ordinal = 0
    target = _VRAM_BASE | base
    have_init = False
    have_initial_display = False
    displayed = False
    vertices = None
    copy_target = None
    occupied = set()
    for kind, payload in _read_dump(data):
        if displayed:
            raise UncertifiableFrame("dump has commands after the presentation")
        if kind == 0:
            if have_init:
                raise UncertifiableFrame("multiple initial register blocks")
            state.set_initial_registers(payload)
            have_init = True
            continue
        if not have_init:
            raise UncertifiableFrame("missing initial register block")
        if kind == 2:
            vertices = payload
        elif kind == 1:
            for word, in struct.iter_unpack("<I", payload):
                opcode, value = word >> 24, word & 0xFFFFFF
                state.update(opcode, value)
                if ordinal >= first - 1 and opcode in _RASTER_OPS_WITHOUT_BOUNDS:
                    if opcode == 0xEA or not state.draw_disjoint(base):
                        raise UncertifiableFrame("unbounded direct raster write")
                    state.require_disjoint_depth(base)
                if opcode != 4:
                    continue
                ordinal += 1
                if ordinal >= first:
                    state.require_disjoint_depth(base)
                    if ordinal > last and state.draw_disjoint(base):
                        vertices = None
                        continue
                    state.require_direct_color_target(base)
                if first <= ordinal <= last:
                    if not state.matches(signature, value):
                        raise UncertifiableFrame("probe draw does not match native model matrices")
                    if address_matches is not None:
                        match = address_matches.get(ordinal)
                        if (match is None or not match["accepted"] or vertices is None or len(vertices) != match["bytes"]
                                or bool(state.reg[0x21] & 1) != match["blendingEnabled"]):
                            raise UncertifiableFrame("probe draw does not match its native vertex address receipt")
                        _vertex_layout(state.reg[0x12], value, vertices)
                if ordinal > last:
                    try:
                        bounds = _primitive_bounds(state, value, vertices)
                    except UncertifiableFrame as error:
                        raise UncertifiableFrame(f"suffix primitive {ordinal}: {error}") from error
                    if bounds.meets(region):
                        occupied.update((x, y)
                                        for y in range(max(region.top, bounds.top), min(region.bottom, bounds.bottom) + 1)
                                        for x in range(max(region.left, bounds.left), min(region.right, bounds.right) + 1))
                vertices = None
        elif kind == 9:
            address, stride, color = struct.unpack("<III", payload)
            if ordinal == 0 and not have_initial_display:
                if (stride, color) != (_STRIDE, 3) or address - _VRAM_BASE not in _DRAW_BASES:
                    raise UncertifiableFrame("unsupported initial display")
                have_initial_display = True
                continue
            complete = ordinal > total if continued else ordinal == total
            if (address, stride, color) != (target, _STRIDE, 3) or not complete:
                raise UncertifiableFrame("selected target was not the final front buffer")
            displayed = True
        elif ordinal >= first - 1:
            if kind == 7:
                copy_target, = struct.unpack("<I", payload)
            elif kind == 8:
                if copy_target is None or not _memory_write_disjoint(base, copy_target, len(payload)):
                    raise UncertifiableFrame("CPU copy might alias the witness buffer")
                copy_target = None
            elif kind == 6:
                address, _, size = struct.unpack("<III", payload)
                if not _memory_write_disjoint(base, address, size):
                    raise UncertifiableFrame("CPU memset might alias the witness buffer")
            elif kind not in (3, 4, 10, *range(0x10, 0x20)):
                raise UncertifiableFrame("unknown GE command might mutate the witness buffer")
    if not (have_initial_display and displayed) or copy_target is not None or not 1 <= first <= last <= total:
        raise UncertifiableFrame("incomplete render timeline")
    return occupied


def _verified_address_matches(trace, signature, total):
    vertex_range = signature.vertex_range
    if vertex_range is None:
        if (signature.allow_non_blended or signature.world is not None
                or "vertexAddressRange" in trace or "vertexAddressMatches" in trace):
            raise UncertifiableFrame("unexpected native vertex address receipt")
        return None

    start, end, stride = vertex_range
    expected = {"start": start, "end": end, "stride": stride, "allowNonBlended": signature.allow_non_blended,
                "compareWorldMatrix": signature.world is not None}
    echoed, matches = trace.get("vertexAddressRange"), trace.get("vertexAddressMatches")
    if (not isinstance(echoed, dict) or any(type(echoed.get(key)) is not type(value) or echoed[key] != value
                                           for key, value in expected.items())
            or not isinstance(matches, list) or len(matches) > 512 or len(matches) != trace.get("matchedPrimitives")):
        raise UncertifiableFrame("native vertex address receipt does not match the requested filter")

    preceding = 0
    ranges = []
    checked = {}
    accepted_count = 0
    for match in matches:
        ordinal, address, size = (match[key] for key in ("primitive", "address", "bytes"))
        blended, accepted = match["blendingEnabled"], match["accepted"]
        if (any(type(value) is not int for value in (ordinal, address, size))
                or not preceding < ordinal <= total or not start <= address < end
                or (address - start) % stride or not 0 < size <= end - address
                or type(blended) is not bool or type(accepted) is not bool
                or (not signature.allow_non_blended and not blended)):
            raise UncertifiableFrame("invalid native vertex address match")
        if ranges and preceding + 1 == ordinal:
            ranges[-1][1] = ordinal
        else:
            ranges.append([ordinal, ordinal])
        preceding = ordinal
        accepted_count += accepted
        checked[ordinal] = match
    if ranges != trace.get("ranges") or accepted_count != trace.get("acceptedByDrawEngine"):
        raise UncertifiableFrame("incomplete native vertex address matches")
    return checked


def certify_region(data, dump_ticket, trace, signature, framebuffer, xy, display_vblank, displayed_rgb, *,
                   region_side=_SIDE):
    """Use an independently rendered 480×272 local frame and no supplied draw ordinals.

    Caller must verify the display snapshot and both tickets came from the same
    local emulator, with native-size output, no postprocessing, and no overlay.
    """
    try:
        submitted = signature.vblank
        completed = trace["completedVBlank"]
        presented = dump_ticket["recordingCompletedVBlank"]
        total = trace["observedPrimitives"]
        spans = dump_ticket["primitiveVBlankSpans"]
        continued = spans == [[1, submitted], [total + 1, submitted + 1]]
        present_boundary = (dump_ticket["completion"] == "display-buffer"
                            or (dump_ticket["completion"] == trace.get("completion") == "frame-boundary"
                                and completed == submitted + 1))
        lagged_latch = completed == submitted + 1 and presented == submitted + 2 and display_vblank == presented
        original_latch = completed == presented and presented <= display_vblank <= submitted + 3
        if (trace.get("truncated") or trace.get("regionRunsTruncated")
                or trace["armedVBlank"] != submitted or dump_ticket["recordingStartedVBlank"] != submitted
                or not (spans == [[1, submitted]] or (lagged_latch and continued))
                or not present_boundary or not (original_latch or lagged_latch)
                or len(displayed_rgb) != _WIDTH * _HEIGHT * 3):
            raise UncertifiableFrame("probe and displayed buffer have incompatible frame clocks")
        address_matches = _verified_address_matches(trace, signature, total)
        x, y = xy
        if not (_SIDE <= region_side <= 64 and 0 <= x <= _WIDTH - region_side and 0 <= y <= _HEIGHT - region_side):
            raise UncertifiableFrame("unsupported render crop")
        crop = Rect(x, y, x + region_side - 1, y + region_side - 1)
        projection_error = None
        for run in reversed(trace.get("regionRuns", ())):
            first, last = run["first"], run["last"]
            if not (1 <= first <= last <= total and run["accepted"] == last - first + 1
                    and [first, last] in trace["ranges"]):
                continue
            address = run.get("beforeFramebufferAddress", framebuffer)
            base = address - _VRAM_BASE
            if (base not in _DRAW_BASES or run.get("afterFramebufferAddress", framebuffer) != address
                    or (framebuffer and address != framebuffer)):
                continue
            before = b64decode(run.get("beforeRGBA", ""), validate=True)
            after = b64decode(run.get("afterRGBA", ""), validate=True)
            if len(before) != region_side * region_side * 4 or len(after) != len(before):
                continue
            tiles = list(_matching_tiles(before, after, displayed_rgb, x, y, region_side))
            if not tiles:
                continue
            try:
                occupied = _projection_proof(data, signature, first, last, total, base, crop, continued=continued,
                                             address_matches=address_matches)
            except UncertifiableFrame as error:
                projection_error = error
                continue
            for left, top, changed in tiles:
                surviving = [pixel for pixel in changed if pixel not in occupied]
                if not surviving:
                    continue
                xs, ys = zip(*surviving, strict=True)
                pixel_center = (sum(xs) / len(xs), sum(ys) / len(ys))
                return LocalRegionCertificate(signature.vblank, display_vblank, address,
                                              (left, top, _SIDE, _SIDE), len(changed), len(surviving),
                                              (first, last), pixel_center)
        if projection_error is not None:
            raise projection_error
    except (KeyError, TypeError, struct.error, ValueError) as error:
        if isinstance(error, UncertifiableFrame):
            raise
        raise UncertifiableFrame("malformed sample") from error
    raise UncertifiableFrame("no changed model pixel is proven on the local display")


def _matching_tiles(before, after, displayed, left, top, side):
    changed = set()
    different_from_display = set()
    for row in range(side):
        for column in range(side):
            sampled = (row * side + column) * 4
            screen = ((top + row) * _WIDTH + left + column) * 3
            point = (left + column, top + row)
            if _rgb_differs(before, after, sampled):
                changed.add(point)
            if after[sampled:sampled + 3] != displayed[screen:screen + 3]:
                different_from_display.add(point)
    if not changed:
        return
    for y in range(top, top + side - _SIDE + 1, _SIDE // 2):
        for x in range(left, left + side - _SIDE + 1, _SIDE // 2):
            pixels = {(px, py) for py in range(y, y + _SIDE) for px in range(x, x + _SIDE)}
            changed_in_tile = pixels & changed
            if changed_in_tile and pixels.isdisjoint(different_from_display):
                yield x, y, changed_in_tile


def region_probe_diagnostics(data, trace):
    presented = None
    try:
        for kind, payload in _read_dump(data):
            if kind == 9:
                presented = struct.unpack("<III", payload)[0]
    except (UncertifiableFrame, struct.error):
        pass
    runs = []
    for run in trace.get("regionRuns", ()):
        before = b64decode(run.get("beforeRGBA", ""), validate=True)
        after = b64decode(run.get("afterRGBA", ""), validate=True)
        changes = None
        if len(before) == len(after) and before:
            changes = sum(_rgb_differs(before, after, offset) for offset in range(0, len(before) - 3, 4))
        runs.append({"first": run["first"], "last": run["last"], "accepted": run["accepted"],
                     "beforeFramebuffer": run.get("beforeFramebufferAddress"),
                     "afterFramebuffer": run.get("afterFramebufferAddress"),
                     "beforeBytes": len(before), "afterBytes": len(after), "changedPixels": changes})
    return {"presentedFramebuffer": presented, "runs": runs}


def _rgb_differs(before, after, offset):
    return any(abs(before[offset + channel] - after[offset + channel]) > 3 for channel in range(3))
