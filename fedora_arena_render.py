"""Read native model pose signatures for the local PPSSPP Vulkan trace."""

from base64 import b64encode
import struct

from fedora_arena_entities import CAMERA_PATH, WorldObjectCandidate, decode_fight_camera
from fedora_arena_geometry import ATTACHMENT_GEOMETRY_KINDS, AttachmentVertexRange
from game_state import _valid_pointer


_POSE_POOL = 0x08A54E54
_MAX_LINKS = 4096
_POSE_STRIDE = 0x10C
_WORLD_MATRIX = 0x8C
_MATRIX_BYTES = 64
_GE_AFFINE = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
_MAX_PALETTE = 80


def _affine_words(matrix: bytes) -> tuple[int, ...]:
    native = struct.unpack("<16I", matrix)
    return tuple(native[index] >> 8 for index in _GE_AFFINE)


def _encode_words(words) -> str:
    return b64encode(struct.pack(f"<{len(words)}I", *words)).decode("ascii")


def encode_primitive_trace(camera: bytes, palette: tuple[bytes, ...], *, vblank: int, alpha_override: int,
                           vertex_range: AttachmentVertexRange | None = None, world_matrix: bytes | None = None,
                           allow_non_blended: bool = False) -> dict | None:
    """Prepare the exact float24 signature consumed by gpu.record.tracePrimitives."""
    if (decode_fight_camera(camera) is None or len(palette) > _MAX_PALETTE or (not palette and world_matrix is None)
            or any(len(matrix) != _MATRIX_BYTES for matrix in palette)
            or (world_matrix is not None and len(world_matrix) != _MATRIX_BYTES)
            or type(allow_non_blended) is not bool
            or ((world_matrix is not None or allow_non_blended) and vertex_range is None)
            or not (alpha_override == 0 or 4 <= alpha_override <= 128)):
        return None
    if vertex_range is not None and (
        not isinstance(vertex_range, AttachmentVertexRange) or vertex_range.vblank != vblank
        or not all(type(value) is int for value in (vertex_range.start, vertex_range.end, vertex_range.step))
        or not _valid_pointer(vertex_range.start) or not _valid_pointer(vertex_range.end - 4)
        or not 0 < vertex_range.step <= vertex_range.end - vertex_range.start
    ):
        return None
    projection = struct.unpack_from("<16I", camera)
    words = [*_affine_words(camera[64:128]), *(value >> 8 for value in projection)]
    for matrix in palette:
        words.extend(_affine_words(matrix))
    parameters = {"vblank": vblank, "ambientAlpha": min(255, alpha_override * 2) if alpha_override else 255,
                  "geState": _encode_words(words)}
    if vertex_range is not None:
        parameters.update(vertexAddressStart=vertex_range.start, vertexAddressEnd=vertex_range.end,
                          vertexAddressStride=vertex_range.step, allowNonBlended=allow_non_blended)
    if world_matrix is not None:
        parameters["geWorld"] = _encode_words(_affine_words(world_matrix))
    return parameters


def _pose_chain(links: bytes, root: int) -> tuple[int, ...]:
    indices = []
    seen = set()
    while root < _MAX_LINKS:
        if root in seen or len(indices) == _MAX_PALETTE:
            return ()
        indices.append(root)
        seen.add(root)
        root, = struct.unpack_from("<H", links, root * 2)
    return tuple(indices)


def _capture_pose(client, pose_index: int, *, vblank: int, anchors=()):
    if type(pose_index) is not int or not 0 <= pose_index < _MAX_LINKS:
        return None
    links_path = (_POSE_POOL + 4, (0,), _MAX_LINKS * 2)
    paths = (CAMERA_PATH, (_POSE_POOL, (), 8), links_path, *anchors)
    discovery = client.read_batch(paths)
    if (discovery is None or discovery[1] != vblank or len(discovery[2]) != len(paths)
            or any(raw is None or len(raw) != size for raw, (_, _, size) in zip(discovery[2], paths, strict=True))):
        return None
    camera, pointers, links, *anchor_fields = discovery[2]
    poses, link_base = struct.unpack("<2I", pointers)
    if not _valid_pointer(poses) or not _valid_pointer(link_base):
        return None
    chain = _pose_chain(links, pose_index)
    if not chain:
        return None
    first, last = min(chain), max(chain)
    span = (last - first) * _POSE_STRIDE + _MATRIX_BYTES
    if span + sum(map(len, discovery[2])) > 65536:
        return None
    matrices_start = poses + first * _POSE_STRIDE + _WORLD_MATRIX
    detail = client.read_batch((*paths, (matrices_start, (), span)))
    if (detail is None or detail[1] != vblank or (anchors and detail[0] != discovery[0])
            or detail[2][:-1] != discovery[2] or detail[2][-1] is None or len(detail[2][-1]) != span):
        return None
    matrices = detail[2][-1]
    palette = tuple(matrices[(index - first) * _POSE_STRIDE:(index - first) * _POSE_STRIDE + _MATRIX_BYTES]
                    for index in chain)
    return camera, palette, anchor_fields


def capture_primitive_trace(client, pose_index: int, *, vblank: int, alpha_override: int) -> dict | None:
    """Read one pose and camera. Reject disjoint or changing guest snapshots."""
    captured = _capture_pose(client, pose_index, vblank=vblank)
    if captured is None:
        return None
    camera, palette, _ = captured
    return encode_primitive_trace(camera, palette, vblank=vblank, alpha_override=alpha_override)


def capture_attachment_primitive_trace(client, candidate: WorldObjectCandidate, vertex_range: AttachmentVertexRange, *,
                                       vblank: int, allow_non_blended: bool = False, rigid_world: bool = False) -> dict | None:
    """Bind the ranged trace to a paused attachment's palette or its rigid root pose."""
    if (not isinstance(vertex_range, AttachmentVertexRange) or vertex_range.identity != candidate.identity
            or vertex_range.vblank != vblank or candidate.native_kind not in ATTACHMENT_GEOMETRY_KINDS
            or type(rigid_world) is not bool
            or any(type(address) is not int or not _valid_pointer(address)
                   for address in (candidate.address, candidate.model))):
        return None
    anchors = ((candidate.address, (), 0x14), (candidate.model, (), 0x74))
    captured = _capture_pose(client, candidate.pose_index, vblank=vblank, anchors=anchors)
    if captured is None:
        return None
    camera, palette, (header, model) = captured
    family, = struct.unpack_from("<H", header)
    generation, _, model_address = struct.unpack_from("<3I", header, 8)
    descriptor, = struct.unpack_from("<I", model, 0x24)
    setup, = struct.unpack_from("<I", model, 0x38)
    pose, = struct.unpack_from("<h", model, 0x70)
    flags, = struct.unpack_from("<H", model, 2)
    if ((family, generation, model_address) != (candidate.family, candidate.generation, candidate.model)
            or (descriptor, setup, pose, model[0x73], flags) != (candidate.descriptor, candidate.model_local_setup,
                                                                candidate.pose_index, candidate.alpha_override,
                                                                candidate.model_flags)):
        return None
    return encode_primitive_trace(camera, () if rigid_world else palette, vblank=vblank, alpha_override=model[0x73],
                                  vertex_range=vertex_range, world_matrix=palette[0] if rigid_world else None,
                                  allow_non_blended=allow_non_blended)
