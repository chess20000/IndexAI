"""Read verified vertex address ranges for native attachment assets."""

from dataclasses import dataclass
import struct

from fedora_arena_entities import (
    WorldObjectCandidate, _ATTACHMENT_TYPES, _AUXILIARY_ROLE, _CLONE_CHARACTERS, _ENTRY, _OWNER_COUNT,
    _OWNER_IDENTITIES, _OWNER_POINTER_OFFSET, _OWNER_STRIDE, _attachment_tag_matches,
)
from game_state import (
    _BATTLE_CONTROL, _BATTLE_TABLE, _MODE, _SUPPORT_ID_OFFSETS, _SURVIVAL_DISPATCH, _SURVIVAL_FIGHT,
    _SURVIVAL_TASK, _valid_pointer,
)


@dataclass(frozen=True, slots=True)
class AttachmentVertexRange:
    identity: tuple[int, int, int, int, int]
    vblank: int
    start: int
    end: int
    step: int

    def matches_address(self, address: int) -> bool:
        return self.start <= address < self.end and (address - self.start) % self.step == 0


@dataclass(frozen=True, slots=True)
class _Layout:
    family: int
    asset: bytes
    setup_offset: int
    header_offset: int
    next_header_delta: int | None
    strip_count: int
    end_offset: int
    step: int


_GEOMETRY = {
    # Some rune vertex payloads are identical within the resource. The address
    # range is independent of that ambiguity, including the nonblended pass.
    9: _Layout(0x51, b"EF03_CARD_M00", 0x6D0, 0x80, 0xB0, 1, 0x1130, 4),
    22: _Layout(0x68, b"EF06_BULLET_M00", 0x1E0, 0xC0, None, 8, 0x38 + 8 * 0x70, 0x70),
}


def capture_attachment_vertex_range(
    client, candidate: WorldObjectCandidate, *, expected_vblank: int,
) -> AttachmentVertexRange | None:
    """Resolve an asset address filter, without claiming instance visibility."""
    spec = _GEOMETRY.get(candidate.native_kind)
    descriptor = candidate.descriptor
    setup = candidate.model_local_setup
    if (type(expected_vblank) is not int or expected_vblank < 0
            or type(candidate.generation) is not int or candidate.generation <= 0
            or spec is None or candidate.family != spec.family or candidate.asset != spec.asset.decode("ascii")
            or any(type(address) is not int or not _valid_pointer(address)
                   for address in (candidate.address, candidate.model, descriptor, setup))
            or setup != descriptor + spec.setup_offset):
        return None
    header = setup + spec.header_offset
    end = header + spec.end_offset
    if not _valid_pointer(end - 4):
        return None
    read = getattr(client, "read_batch", None)
    if read is None:
        return None
    paths = (
        (candidate.address, (), 0x14),
        (candidate.model + 0x24, (), 0x18),
        (descriptor, (), 0x48),
        (descriptor + 0x44, (0,), len(spec.asset) + 1),
        (header, (), 0x1C),
    )
    batch = read(paths)
    if batch is None or batch[1] != expected_vblank:
        return None
    fields = batch[2]
    if len(fields) != len(paths) or any(
        raw is None or len(raw) != size for raw, (_, _, size) in zip(fields, paths, strict=True)
    ):
        return None
    attachment, model, resource, name, mesh = fields
    family, = struct.unpack_from("<H", attachment)
    generation, _, model_address = struct.unpack_from("<3I", attachment, 8)
    descriptor_address, = struct.unpack_from("<I", model)
    setup_address, = struct.unpack_from("<I", model, 0x14)
    setup_offset, name_address = struct.unpack_from("<2I", resource, 0x40)
    next_header, vertex, index, reserved, vertex_count, vertex_type, strips = struct.unpack("<7I", mesh)
    expected_next = 0xFFFFFFFF if spec.next_header_delta is None else header + spec.next_header_delta
    if ((family, generation, model_address) != (spec.family, candidate.generation, candidate.model)
            or (descriptor_address, setup_address) != (descriptor, setup)
            or resource[:4] != b"PSC6" or setup_offset != spec.setup_offset or not _valid_pointer(name_address)
            or name != spec.asset + b"\x00" or (next_header, vertex) != (expected_next, header + 0x38)
            or (index, reserved, vertex_count, vertex_type, strips) != (0, 0, 4, 0x19F, spec.strip_count)):
        return None
    return AttachmentVertexRange(candidate.identity, expected_vblank, vertex, end, spec.step)


@dataclass(frozen=True, slots=True)
class _MeshLayout:
    setup_offset: int
    vertex_end: int
    nodes: int
    strips: int


# All offsets are relative to the relocated descriptor or setup. The counts
# and end enforce complete primary chains without assuming fixed addresses.
_PSC6_LAYOUTS = {
    (18, 0x60): _MeshLayout(0x7F0, 0x7B18, 99, 123),
    (25, 0x6A): _MeshLayout(0x470, 0xBD8, 2, 29),
    (30, 0x72): _MeshLayout(0x1400, 0x1A38, 18, 39),
    (30, 0x73): _MeshLayout(0x1FB0, 0x3478, 36, 78),
    (33, 0x81): _MeshLayout(0x320, 0xF80, 9, 30),
    (33, 0x82): _MeshLayout(0x320, 0xE10, 7, 28),
    (33, 0x83): _MeshLayout(0x320, 0xE10, 7, 28),
    (33, 0x84): _MeshLayout(0x320, 0xE10, 7, 28),
}
ATTACHMENT_GEOMETRY_KINDS = frozenset(_GEOMETRY) | frozenset(kind for kind, _ in _PSC6_LAYOUTS)
_PSC6_PREFIX_LIMIT = 0x2000
_PSC6_GEOMETRY_LIMIT = 0x8000
_PSC6_NODE_LIMIT = 128
_PSC6_NODE_HEADER = 0x38
_PSC6_NODE = struct.Struct("<7I")
_CHAIN_END = 0xFFFFFFFF
_ONLINE_PHASE_PATH = (_BATTLE_CONTROL, (0x102A4,), 2)
_SURVIVAL_PHASE_PATH = (_SURVIVAL_TASK, (8, 0), 8)


def _paused_guest_time(request):
    status = request("cpu.status")
    stamp = status.get("us")
    if (status.get("stepping") is True and type(stamp) in (int, float)
            and 0 <= stamp <= 2**53 - 1 and int(stamp) == stamp):
        return int(stamp)
    return None


def _psc6_batch(read, paths, guest_us, vblank):
    batch = read(paths)
    if batch is None or batch[:2] != (guest_us, vblank) or len(batch[2]) != len(paths):
        return None
    for path, data in zip(paths, batch[2], strict=True):
        if path in (_ONLINE_PHASE_PATH, _SURVIVAL_PHASE_PATH) and data is None:
            continue
        if data is None or len(data) != path[2]:
            return None
    return batch[2]


def _psc6_roots(resource: bytes) -> tuple[int, ...]:
    """Resolve only the primary chain heads installed by the native loader."""
    manifest_count = resource[5]
    table_end = 0x48 + 4 * manifest_count
    if not manifest_count or table_end > len(resource):
        return ()
    manifests = struct.unpack_from(f"<{manifest_count}I", resource, 0x48)
    roots = []
    prior_end = table_end
    for offset in sorted(manifests):
        if offset % 4 or offset < prior_end or offset + 0x48 > len(resource):
            return ()
        prior_end = offset + 0x48
    for offset in manifests:
        roots.extend(head for head in struct.unpack_from("<4I", resource, offset + 0x38) if head != 0)
    return tuple(roots)


def _psc6_vertex_ranges(candidate, vblank, layout, roots, geometry):
    setup = candidate.model_local_setup
    geometry_end = setup + len(geometry)
    visited = set()
    nodes = []
    strip_total = 0
    for node in roots:
        if node == _CHAIN_END:
            return ()
        while node != _CHAIN_END:
            offset = node - setup
            if (offset % 4 or not 0 <= offset <= len(geometry) - _PSC6_NODE_HEADER
                    or node in visited or len(visited) >= layout.nodes):
                return ()
            next_node, vertex, index, auxiliary, count, vertex_type, strips = _PSC6_NODE.unpack_from(geometry, offset)
            if (vertex != node + _PSC6_NODE_HEADER or index != 0 or vertex_type != 0x19F
                    or count not in (3, 4) or not 1 <= strips <= layout.strips - strip_total):
                return ()
            step = 28 * count
            end = vertex + step * strips
            if end > geometry_end or (next_node != _CHAIN_END and next_node < end):
                return ()
            if auxiliary and (
                not _valid_pointer(auxiliary) or not _valid_pointer(auxiliary + _PSC6_NODE_HEADER - 4)
                or not end <= auxiliary <= setup + _PSC6_GEOMETRY_LIMIT - _PSC6_NODE_HEADER
            ):
                return ()
            visited.add(node)
            vertex_range = AttachmentVertexRange(candidate.identity, vblank, vertex, end, step)
            nodes.append((node, vertex_range, auxiliary))
            strip_total += strips
            node = next_node
    if len(nodes) != layout.nodes or strip_total != layout.strips:
        return ()
    ordered = sorted(nodes)
    if ordered[-1][1].end != geometry_end or any(
        max(current.end, auxiliary + _PSC6_NODE_HEADER) > following
        for (_, current, auxiliary), (following, _, _) in zip(ordered, ordered[1:])
    ):
        return ()
    return tuple(vertex_range for _, vertex_range, _ in nodes)


def capture_attachment_vertex_ranges(
    client, candidate: WorldObjectCandidate, *, expected_vblank: int,
) -> tuple[AttachmentVertexRange, ...]:
    """Verify an audited PSC6 mesh chain on a paused guest."""
    if any(type(value) is not int for value in (
        expected_vblank, candidate.native_kind, candidate.family, candidate.generation, candidate.owner_slot,
        candidate.fighter_slot, candidate.owner_role, candidate.owner_character, candidate.registry_slot,
        candidate.registration_tag,
    )):
        return ()
    layout = _PSC6_LAYOUTS.get((candidate.native_kind, candidate.family))
    if (layout is None or not 0 <= expected_vblank < 2**32 or not 0 < candidate.generation < 2**32
            or not 0 <= candidate.registration_tag < 2**32 or not 0 <= candidate.owner_slot < _OWNER_COUNT
            or any(type(address) is not int or not _valid_pointer(address)
                   for address in (candidate.address, candidate.model, candidate.descriptor,
                                   candidate.model_local_setup))):
        return ()
    spec = _ATTACHMENT_TYPES[candidate.native_kind]
    seat, role = divmod(candidate.owner_slot, 3)
    asset = spec.assets[candidate.family]
    descriptor, setup = candidate.descriptor, candidate.model_local_setup
    if ((candidate.fighter_slot, candidate.owner_role, candidate.owner_character) != (seat, role, spec.character)
            or (role == _AUXILIARY_ROLE and spec.character not in _CLONE_CHARACTERS)
            or candidate.registry_slot not in spec.slots or not _attachment_tag_matches(candidate.registration_tag, spec)
            or candidate.asset != asset.decode("ascii")
            or not 0x48 <= layout.setup_offset <= _PSC6_PREFIX_LIMIT or setup != descriptor + layout.setup_offset
            or not 0 < layout.vertex_end <= _PSC6_GEOMETRY_LIMIT or not _valid_pointer(setup + layout.vertex_end - 4)
            or not 0 < layout.nodes <= _PSC6_NODE_LIMIT):
        return ()

    owner_offset = _OWNER_POINTER_OFFSET + candidate.owner_slot * _OWNER_STRIDE
    entry_offset = owner_offset + 8 + candidate.registry_slot * _ENTRY.size
    paths = (
        (_BATTLE_TABLE, (), 4), (_MODE, (), 4), _ONLINE_PHASE_PATH, _SURVIVAL_PHASE_PATH,
        (_BATTLE_TABLE, (owner_offset,), 4), _OWNER_IDENTITIES[candidate.owner_slot],
        (_BATTLE_TABLE, (entry_offset,), _ENTRY.size), (candidate.address, (), 0x14),
        (candidate.model + 0x24, (), 0x18), (descriptor, (), layout.setup_offset),
        (descriptor + 0x44, (0,), len(asset) + 1),
    )
    if role == 1:
        paths += ((_BATTLE_TABLE, (_SUPPORT_ID_OFFSETS[seat],), 2),)
    elif role == _AUXILIARY_ROLE:
        paths += (_OWNER_IDENTITIES[seat * 3],)
    request, read = getattr(client, "request", None), getattr(client, "read_batch", None)
    if not callable(request) or not callable(read):
        return ()
    guest_us = _paused_guest_time(request)
    if guest_us is None:
        return ()
    fields = _psc6_batch(read, paths, guest_us, expected_vblank)
    if fields is None:
        return ()
    battle, mode_raw, online, survival, owner, identity, entry, header, model, resource, name, *role_fields = fields
    mode, flags = struct.unpack("<HH", mode_raw)
    if mode == 1:
        active = online == b"\x02\x00"
    else:
        active = mode == 0 and bool(flags & 0x40) and survival == struct.pack("<II", _SURVIVAL_DISPATCH, _SURVIVAL_FIGHT)
    if (not active or any(not _valid_pointer(int.from_bytes(raw, "little")) for raw in (battle, owner))
            or struct.unpack("<4H", identity) != (candidate.owner_slot, spec.character, seat, role)
            or _ENTRY.unpack(entry) != (candidate.registry_slot, candidate.native_kind, candidate.registration_tag,
                                        candidate.address, candidate.generation)
            or struct.unpack_from("<H", header)[0] != candidate.family
            or struct.unpack_from("<I4xI", header, 8) != (candidate.generation, candidate.model)
            or struct.unpack_from("<I16xI", model) != (descriptor, setup)
            or resource[:4] != b"PSC6" or struct.unpack_from("<I", resource, 0x40)[0] != layout.setup_offset
            or not _valid_pointer(struct.unpack_from("<I", resource, 0x44)[0]) or name != asset + b"\x00"):
        return ()
    if role == 1 and struct.unpack("<H", role_fields[0])[0] != spec.character:
        return ()
    if role == _AUXILIARY_ROLE and struct.unpack("<4H", role_fields[0]) != (seat * 3, spec.character, seat, 0):
        return ()
    roots = _psc6_roots(resource)
    if not roots or len(roots) > layout.nodes:
        return ()

    details = _psc6_batch(read, (*paths, (setup, (), layout.vertex_end)), guest_us, expected_vblank)
    if details is None or details[:-1] != fields or _paused_guest_time(request) != guest_us:
        return ()
    return _psc6_vertex_ranges(candidate, expected_vblank, layout, roots, details[-1])
