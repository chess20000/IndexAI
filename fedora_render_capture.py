"""Queue a seat-local GE debugger capture and choose its display region."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from math import isfinite
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from websocket import WebSocketException

from ppsspp import PPSSPPError

if TYPE_CHECKING:
    from fedora_arena_attachment import AttachmentScreenReceipt
    from fedora_arena_entities import VisibleSecondaryActor
    from fedora_ge_region_proof import LocalRegionCertificate
    from game_state import BattleState
    from ppsspp import PPSSPPClient


_FRAME_US = 16683
_FRAMEBUFFERS = (0x04000000, 0x04088000)
_EXACT_REGION_SIDE = 64


class _OneShot:
    """Arm a deferred debugger operation and wait for its queued version barrier."""

    def __init__(self, client, event, parameters):
        self.client = client
        self.event = event
        self.ticket = uuid4().hex
        self.queued = deque()
        barrier = uuid4().hex
        socket = client._ws
        socket.settimeout(3.0)
        socket.send(json.dumps({**parameters, "event": event, "ticket": self.ticket}))
        socket.send(json.dumps({"event": "version", "ticket": barrier, "name": "IndexAI visibility fixture",
                                "version": "1"}))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            message = self._read()
            if message.get("ticket") == self.ticket:
                self._check(message)
                self.queued.append(message)
            if message.get("ticket") == barrier and message.get("event") == "version":
                return
        raise PPSSPPError(f"Did not arm {event}")

    def _check(self, message):
        if message.get("event") == "error":
            raise PPSSPPError(f"{self.event}: {message.get('message', 'unknown debugger error')}")

    def _read(self):
        try:
            message = json.loads(self.client._ws.recv())
        except (OSError, ValueError, WebSocketException) as error:
            raise PPSSPPError(f"{self.event}: {error}") from error
        if not isinstance(message, dict):
            raise PPSSPPError(f"{self.event}: invalid debugger message")
        return message

    def take(self):
        for _ in range(32):
            message = self.queued.popleft() if self.queued else self._read()
            if message.get("ticket") == self.ticket:
                self._check(message)
                if message.get("event") == self.event:
                    return message
        raise PPSSPPError(f"No ticketed result for {self.event}")


def _regions(camera, signature):
    points = []
    matrix = camera["view_projection"]
    for world in signature.bone_origins():
        clip = tuple(sum(matrix[4 * index + row] * value for index, value in enumerate((*world, 1.0)))
                     for row in range(4))
        x, y, _, depth = clip
        if not all(map(isfinite, clip)) or depth <= 0.25:
            continue
        px = round(240 * (1 + x / depth)) - 4
        py = round(136 * (1 - y / depth)) - 4
        if -24 <= px <= 496 and 54 <= py <= 246:
            points.append((min(472, max(0, px)), py))
    regions = []
    for px, py in sorted(points, key=lambda item: (item[1], abs(item[0] - 240))):
        if all(abs(px - other_x) + abs(py - other_y) >= 8 for other_x, other_y in regions):
            regions.append((px, py))
    return tuple(regions)


def _region_and_target(camera, signature, attempt, *, exact_ge):
    regions = _regions(camera, signature)
    if not regions:
        return None
    x, y = regions[(attempt // 2) % len(regions)]
    if exact_ge:
        margin = (_EXACT_REGION_SIDE - 8) // 2
        return ((min(480 - _EXACT_REGION_SIDE, max(0, x - margin)),
                 min(272 - _EXACT_REGION_SIDE, max(0, y - margin))), 0)
    return (x, y), _FRAMEBUFFERS[(signature.vblank + attempt // 2) % len(_FRAMEBUFFERS)]


@dataclass(frozen=True, slots=True)
class RenderedArenaFrame:
    """Evidence supplied by a local exact-frame renderer adapter."""

    client: PPSSPPClient
    battle: BattleState
    supports: tuple[int, int]
    guest_us: int
    vblank: int
    actors: tuple[tuple[VisibleSecondaryActor, LocalRegionCertificate], ...] = ()
    attachments: tuple[tuple[AttachmentScreenReceipt, LocalRegionCertificate], ...] = ()

    def certified_inputs(self, client, battle, supports, stamp):
        from fedora_arena_attachment import AttachmentScreenReceipt
        from fedora_arena_entities import VisibleSecondaryActor, _CLONE_CHARACTERS
        from fedora_arena_observation import visible_attachment_entity
        from fedora_ge_region_proof import LocalRegionCertificate

        if (self.client is not client or self.battle != battle or self.supports != supports
                or (self.guest_us, self.vblank) != stamp or not battle.survival or not battle.active):
            return (), ()

        def belongs_to_display(proof, pixels):
            return (isinstance(proof, LocalRegionCertificate) and proof.surviving_rgb_pixels > 0
                    and (proof.submission_vblank, proof.display_vblank) == (self.vblank - 2, self.vblank)
                    and pixels == proof.visible_pixel_center)

        actors = []
        for actor, proof in self.actors:
            if (not isinstance(actor, VisibleSecondaryActor) or actor.fighter_slot not in (0, 1)
                    or actor.position is not None or not belongs_to_display(proof, actor.screen_position)):
                continue
            if ((actor.role == 1 and actor.character == supports[actor.fighter_slot] and actor.character > 0)
                    or (actor.role == 2 and actor.character in _CLONE_CHARACTERS
                        and actor.character == battle.fighters[actor.fighter_slot].character)):
                actors.append(actor)
        attachments = []
        for receipt, proof in self.attachments:
            if (isinstance(receipt, AttachmentScreenReceipt) and (receipt.seat, receipt.slot) == (0, 0)
                    and receipt.guest_us == self.guest_us
                    and (receipt.submission_vblank, receipt.display_vblank) == (self.vblank - 2, self.vblank)
                    and belongs_to_display(proof, receipt.pixel_center)):
                entity = visible_attachment_entity(receipt)
                if entity is not None:
                    attachments.append(entity)
        return tuple(actors), tuple(attachments)
