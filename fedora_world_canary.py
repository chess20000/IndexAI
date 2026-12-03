"""Certify seat-local secondary actors in private self-play render frames."""

from __future__ import annotations

from base64 import b64decode
from contextlib import contextmanager
from dataclasses import asdict, replace
from io import BytesIO
import json
import os
from pathlib import Path
import time

from PIL import Image

from fedora_arena_assist import (
    capture_ordinary_assist_display, capture_ordinary_assist_target, certify_ordinary_assist,
)
from fedora_arena_entities import ArenaVisibilitySample, VisibleSecondaryActor
from fedora_arena_observation import ArenaInputHistory
from fedora_arena_render import capture_primitive_trace
from fedora_ge_region_proof import NativePrimitiveSignature, UncertifiableFrame, certify_region, region_probe_diagnostics
from fedora_render_capture import _EXACT_REGION_SIDE, _FRAME_US, _OneShot, _region_and_target
from ppsspp import PPSSPPClient, PPSSPPError
from survival_bench import _step_clock


@contextmanager
def _paused_driver(driver):
    host_pid = driver.version()["pid"]
    already_paused = driver.request("cpu.status")["stepping"]
    driver.set_stepping(True)
    try:
        yield host_pid
    finally:
        if not already_paused:
            driver.set_stepping(False)


def _candidate(actors, team):
    for actor in actors:
        if (actor["team"] != team or actor["character"] != 6 or actor["native_role"] != 2
                or actor["action"] not in (56, 120) or actor["address"] != actor["model_linked_actor"]
                or actor["model_flags"] is None or actor["model_flags"] & 0x3001 != 0x3000
                or actor["transform_flags"] is None or actor["transform_flags"] & 0x10
                or actor["model_pose_index"] is None or actor["model_pose_index"] < 0
                or actor["model_alpha_override"] not in (0, *range(4, 128))):
            continue
        return actor
    return None


def _scene_packet(battle, seat_slot, actor, guest_us, proof):
    history = ArenaInputHistory(seat_slot)
    history.observe(battle, guest_us, secondary_actors=(actor,))
    categories, _, present = history.tensors()
    return {"history_steps": len(categories), "visible_entities": categories[-1][present[-1]].tolist(),
            "actor": asdict(actor), "submission_vblank": proof.submission_vblank,
            "display_vblank": proof.display_vblank}


def live_visibility_receipt(sample, emulator_pid, *, client=None, supports=None):
    if not sample.matches(sample.seat, sample.slot, sample.battle, sample.guest_us, sample.display_vblank,
                          client=client, supports=supports):
        raise UncertifiableFrame("failed exact runtime observation validation")
    scene = _scene_packet(sample.battle, sample.slot, sample.actor, sample.guest_us, sample.proof)
    return {"seat": sample.seat, "emulator_pid": emulator_pid, "evidence": asdict(sample.proof),
            "scene": scene, "runtime_type": type(sample).__name__}


def _align_vblank(client, read_clock, guard):
    original = read_clock(client)
    for _ in range(12):
        guard()
        _step_clock(client, 1600)
        if read_clock(client) > original:
            return
    raise UncertifiableFrame("guest clock did not reach a fresh vblank")


def _align_capture_vblank(client, guard):
    initial = client.request("gpu.record.frameClock")
    clock = initial
    for _ in range(4):
        elapsed = int(clock["elapsedUs"])
        guard()
        _step_clock(client, max(24, _FRAME_US - elapsed + 24))
        clock = client.request("gpu.record.frameClock")
        if clock["vblank"] > initial["vblank"] and 0 <= clock["elapsedUs"] <= 64:
            return int(clock["elapsedUs"])
    raise UncertifiableFrame(f"cannot reach the start of a drawable VBlank: {clock}")


def _save_failed_capture(seat, port, xy, framebuffer, render_params, region_side, ge, dump, trace, screens, details):
    output = os.getenv("INDEXAI_FAILED_REGION_DIR")
    if not output or not screens or not any(run["changedPixels"] for run in details["pixels"]["runs"]):
        return
    directory = Path(output)
    try:
        directory.mkdir()
    except FileExistsError:
        return
    (directory / "capture.ppdmp").write_bytes(ge)
    for clock, (pixels, _, _, _) in screens.items():
        Image.frombytes("RGB", (480, 272), pixels).save(directory / f"screen-{clock}.png")
    (directory / "probe.json").write_text(json.dumps({
        "seat": seat.number, "port": port, "regionXY": xy, "regionSide": region_side, "framebuffer": framebuffer,
        "signature": render_params, "dump": dump, "trace": trace, "diagnostic": details,
    }, separators=(",", ":")), encoding="utf-8")


def _sample_once(seat, host_pid, port, battle, seat_slot, clone, submitted_us, xy, framebuffer, signature,
                 render_params, read_clock, guard, *, live, exact_ge, capture_phase, assist_target=None):
    driver = seat.client
    region_side = _EXACT_REGION_SIDE if exact_ge else 8
    with PPSSPPClient(port) as render_peer, PPSSPPClient(port) as ge_peer:
        if render_peer.version()["pid"] != host_pid or ge_peer.version()["pid"] != host_pid:
            raise PPSSPPError("Graphics receivers are from another emulator")
        trace_options = dict(render_params, regionDynamic=True, regionX=xy[0], regionY=xy[1],
                             regionFramebufferAddress=framebuffer)
        if exact_ge:
            trace_options["regionSide"] = region_side
        trace = _OneShot(render_peer, "gpu.record.tracePrimitives", trace_options)
        record_options = {"exactVBlank": signature.vblank, "exactDisplayVBlank": signature.vblank + 2} if exact_ge else {}
        capture = _OneShot(ge_peer, "gpu.record.dumpMemory", record_options)
        screens = {}
        assist_displays = {}
        for _ in range(4):
            guard()
            _step_clock(driver, _FRAME_US)
            now = read_clock(driver)
            if not signature.vblank < now <= signature.vblank + 4:
                break
            if assist_target is not None and now != signature.vblank + 2:
                continue
            with Image.open(BytesIO(driver.screenshot())) as screenshot:
                if screenshot.size == (480, 272) and read_clock(driver) == now:
                    image = screenshot.convert("RGB").tobytes()
                else:
                    continue
            if live:
                displayed_battle, ok = seat.sample()
                if (not ok or displayed_battle is None or not displayed_battle.active
                        or seat.reader.sample_vblank != now or seat.reader.sample_us is None):
                    continue
                if assist_target is not None:
                    displayed_assist = capture_ordinary_assist_display(
                        driver, assist_target, displayed_battle, seat.reader.sample_supports,
                        seat=seat.number, slot=seat_slot, expected_vblank=now,
                    )
                    if displayed_assist is None or displayed_assist.guest_us != seat.reader.sample_us:
                        continue
                    assist_displays[now] = displayed_assist
                screens[now] = (image, displayed_battle, seat.reader.sample_us,
                                getattr(seat.reader, "sample_arena", None))
            else:
                screens[now] = (image, battle, submitted_us, None)
        dynamic = trace.take()
        dump = capture.take()
    prefix = "data:application/octet-stream;base64,"
    uri = dump.pop("uri")
    if not uri.startswith(prefix):
        raise UncertifiableFrame("invalid GE dump response")
    ge = b64decode(uri[len(prefix):], validate=True)
    rejections = {}
    for clock, (image, displayed_battle, guest_us, public) in screens.items():
        assist_display = assist_displays.get(clock)
        try:
            if assist_target is None:
                proof = certify_region(ge, dump, dynamic, signature, framebuffer, xy, clock, image, region_side=region_side)
                visible = replace(clone, screen_position=proof.visible_pixel_center)
            else:
                visible, proof = certify_ordinary_assist(assist_target, assist_display, ge, dump, dynamic,
                                                        framebuffer, xy, image, region_side=region_side)
        except UncertifiableFrame as error:
            rejections[clock] = str(error)
            continue
        if live:
            return ArenaVisibilitySample(seat.number, seat_slot, displayed_battle, guest_us, clock,
                                         visible, proof, public, assist_display=assist_display)
        scene = _scene_packet(battle, seat_slot, visible, submitted_us, proof)
        return {"seat": seat.number, "emulator_pid": host_pid, "evidence": asdict(proof), "scene": scene}
    diagnostic = {
        "capturePhaseUs": capture_phase,
        "trace": {key: dynamic.get(key) for key in
                  ("armedVBlank", "completedVBlank", "observedPrimitives", "matchedPrimitives",
                   "acceptedByDrawEngine", "completion", "truncated", "regionRunsTruncated")},
        "dump": {key: dump.get(key) for key in
                 ("recordingStartedVBlank", "recordingCompletedVBlank", "primitiveVBlankSpans", "completion")},
        "pixels": region_probe_diagnostics(ge, dynamic),
        "screens": list(screens),
        "rejections": rejections,
    }
    _save_failed_capture(seat, port, xy, framebuffer, render_params, region_side, ge, dump, dynamic, screens, diagnostic)
    raise UncertifiableFrame(json.dumps(diagnostic, separators=(",", ":")))


def sample_clone_visibility(seat, port, seat_slot, clone_team, capture_native, read_clock, guard, *,
                            tries=4, live=False, exact_ge=False, on_rejection=None):
    """Try actual local frames, choosing actor pose and ROI from each native snapshot."""
    driver = seat.client
    with _paused_driver(driver) as host_pid:
        if not exact_ge:
            _align_vblank(driver, read_clock, guard)
        for attempt in range(tries):
            guard()
            phase = _align_capture_vblank(driver, guard) if exact_ge else None
            native = capture_native(driver)
            submitted_us, vblank, actors, camera = native
            actor = _candidate(actors, clone_team)
            if actor is None or camera is None:
                if on_rejection is not None:
                    on_rejection(vblank, None, None, "native clone candidate missing after pausing" if actor is None
                                 else "native fight camera unavailable")
                if not exact_ge:
                    _step_clock(driver, _FRAME_US)
                continue
            render_params = capture_primitive_trace(driver, actor["model_pose_index"], vblank=vblank,
                                                    alpha_override=actor["model_alpha_override"])
            if render_params is None:
                if on_rejection is not None:
                    on_rejection(vblank, None, None, "native pose signature unavailable")
                if not exact_ge:
                    _step_clock(driver, _FRAME_US)
                continue
            signature = NativePrimitiveSignature.from_parameters(render_params)
            region = _region_and_target(camera, signature, attempt, exact_ge=exact_ge)
            if region is None:
                if on_rejection is not None:
                    on_rejection(vblank, None, None, "no projected model region inside the display")
                if not exact_ge:
                    _step_clock(driver, _FRAME_US)
                continue
            battle, ok = seat.sample()
            if not ok or battle is None or not battle.active or seat.reader.sample_vblank != vblank:
                raise UncertifiableFrame("battle and pose inputs are from different frames")
            xy, framebuffer = region
            clone = VisibleSecondaryActor(actor["team"], actor["character"], actor["native_role"], None)
            try:
                visible = _sample_once(seat, host_pid, port, battle, seat_slot, clone, submitted_us, xy, framebuffer,
                                       signature, render_params, read_clock, guard, live=live, exact_ge=exact_ge,
                                       capture_phase=phase)
            except (PPSSPPError, UncertifiableFrame) as error:
                if on_rejection is not None:
                    on_rejection(vblank, xy, framebuffer, str(error))
                if not exact_ge and attempt + 1 < tries:
                    _step_clock(driver, _FRAME_US)
                continue
            if visible is not None:
                return visible
        return None


def sample_assist_visibility(seat, port, seat_slot, team, read_clock, guard, *, tries=4, on_rejection=None):
    """Verify a rostered role-1 actor on this seat's final displayed frame."""
    driver = seat.client
    with _paused_driver(driver) as host_pid:
        for attempt in range(tries):
            guard()
            phase = _align_capture_vblank(driver, guard)
            battle, ok = seat.sample()
            vblank = seat.reader.sample_vblank
            if not ok or battle is None or not battle.active or vblank is None:
                raise UncertifiableFrame("active battle unavailable at assist submission")
            target = capture_ordinary_assist_target(
                driver, battle, seat.reader.sample_supports, seat=seat.number, slot=seat_slot,
                team=team, expected_vblank=vblank,
            )
            if target is None or target.guest_us != seat.reader.sample_us:
                if on_rejection is not None:
                    on_rejection(vblank, None, None, "ordinary assist has no same-frame rostered pose")
                continue
            region = _region_and_target({"view_projection": target.view_projection}, target.signature,
                                        attempt, exact_ge=True)
            if region is None:
                if on_rejection is not None:
                    on_rejection(vblank, None, None, "no projected assist region inside the display")
                continue
            xy, framebuffer = region
            try:
                visible = _sample_once(
                    seat, host_pid, port, battle, seat_slot, None, target.guest_us, xy, framebuffer,
                    target.signature, target.render_params, read_clock, guard, live=True, exact_ge=True,
                    capture_phase=phase, assist_target=target,
                )
            except (PPSSPPError, UncertifiableFrame) as error:
                if on_rejection is not None:
                    on_rejection(vblank, xy, framebuffer, str(error))
                continue
            if visible is not None:
                return visible
        return None
