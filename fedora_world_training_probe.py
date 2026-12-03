"""Sample renderer-certified secondary actors in native self-play."""

import time

import fedora_roster_probe as roster
import fedora_selfplay as pair
from fedora_arena_entities import SECONDARY_RENDER_PATHS, decode_secondary_render_candidates
from fedora_ge_region_proof import UncertifiableFrame
from fedora_world_canary import _candidate, sample_clone_visibility
from ppsspp import PPSSPPError
from record_private_arena_fixture import LINEUP, FixtureHostGuard, FixtureSeat, sample_native_actors
from survival_bench import _guest_vblank


_ASSIST_ROLE = 1
_CLONE_ROLE = 2
_SCAN_INTERVAL_US = 50_000
_CAPTURE_INTERVAL_US = 350_000
_CAPTURES_PER_ROLE = 4


class WorldTrainingProbe:
    def __init__(self, *, exact_ge=False, fixture=False, assist=False, collect_assists=False):
        if (assist or collect_assists) and not exact_ge:
            raise ValueError("The ordinary assist probe requires exact renderer timing")
        if collect_assists and (fixture or assist):
            raise ValueError("Combined collection requires native random rosters without a prelude")
        self.guard = FixtureHostGuard()
        self.exact_ge = exact_ge
        self.assist = assist
        self.fixture = fixture
        self.collect_assists = collect_assists
        self.certified_roles = ((_ASSIST_ROLE, _CLONE_ROLE) if collect_assists else
                                (_ASSIST_ROLE,) if assist else (_CLONE_ROLE,))
        self.begin_bout()
        self.roster_selection = "native_random"
        self.prepare_bout = None
        if fixture:
            self.roster_selection = "visible_assist_fixture" if assist else "visible_clone_fixture"
            if exact_ge:
                self.prepare_bout = self._prepare_assist_bout if assist else self._prepare_bout

    def begin_bout(self):
        """Reset scan clocks and the GPU capture budget without changing game inputs."""
        self.next_sample_us = [0, 0]
        self._next_scan_us = [0, 0]
        self._next_role_capture_us = [dict.fromkeys(self.certified_roles, 0) for _ in range(2)]
        self._scan_context = [None, None]
        self._remaining_captures = dict.fromkeys(self.certified_roles, _CAPTURES_PER_ROLE)

    def configure_roster(self, *, lineup=LINEUP):
        """Select the verified teams for a private native fixture."""
        roster.fast = True
        roster.planned = lineup
        roster.targets = [{}, {}]
        roster.guard = self.guard
        pair.Seat = FixtureSeat
        pair.emit("arena_world_canary_roster", attackers=tuple(team["attacker"] for team in lineup),
                  supports=tuple(team["partner"] for team in lineup))

    def _wait_frames(self, seat, count):
        target = _guest_vblank(seat.client) + count
        deadline = time.monotonic() + 5
        while _guest_vblank(seat.client) < target:
            self.guard.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("Private prelude lost the guest frame clock")
            time.sleep(0.02)

    def _wait_neutral(self, seat):
        stable_at = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.guard.check()
            battle, ok = seat.sample()
            if ok and battle is not None and battle.active and all(f.action_id == 2 for f in battle.fighters):
                vblank = seat.reader.sample_vblank
                if vblank is not None:
                    if stable_at is None:
                        stable_at = vblank
                    if vblank - stable_at >= 8:
                        return
            else:
                stable_at = None
            time.sleep(0.02)
        raise RuntimeError("Private clone prelude did not reach both fighters' neutral stance")

    def _wait_clone_candidate(self, seat, team):
        deadline = time.monotonic() + 2
        limit = _guest_vblank(seat.client) + 54
        while time.monotonic() < deadline:
            self.guard.check()
            _, vblank, actors, camera = sample_native_actors(seat.client)
            if camera is not None and _candidate(actors, team) is not None:
                return vblank
            if vblank >= limit:
                break
            time.sleep(0.018)
        return None

    def _prepare_bout(self, seats, slots, battles):
        """Create a fresh visible-clone situation before policy sampling starts."""
        opponent, sister = seats
        if (battles[1].fighters[slots[1]].character != 6
                or battles[0].fighters[1 - slots[0]].character != 6):
            raise RuntimeError("The private clone preset selected the wrong fighter")
        for seat in seats:
            seat.control_history = None
        self.next_sample_us = [0, 0]
        self._wait_neutral(opponent)
        sister.action(("down", "triangle"), time.monotonic())
        try:
            self._wait_frames(sister, 18)
        finally:
            sister.action((), time.monotonic())
        visible_candidate_vblank = self._wait_clone_candidate(opponent, 1 - slots[0])
        pair.emit("arena_world_canary_prelude", actor=sister.number, observer=opponent.number,
                  hold_frames=18, action=["down", "triangle"], included_in_rollout=False,
                  clone_candidate_vblank=visible_candidate_vblank)

    def _wait_assist_ready(self, seat, slot, character):
        stable_at = None
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            self.guard.check()
            battle, ok = seat.sample()
            public = getattr(seat.reader, "sample_arena", None)
            vblank = seat.reader.sample_vblank
            supports = seat.reader.sample_supports
            if (ok and battle is not None and battle.active and battle.mode == 1
                    and supports is not None and supports[slot] == character
                    and all(f.action_id == 2 for f in battle.fighters)
                    and vblank is not None and public is not None and public.vblank == vblank
                    and public.gauges[slot] is not None and public.gauges[slot].assist_lit is True):
                if stable_at is None:
                    stable_at = vblank
                elif vblank - stable_at >= 8:
                    return
            else:
                stable_at = None
            time.sleep(0.02)
        raise RuntimeError("The private assist did not reach stable neutral with its public gauge ready")

    def _assist_target(self, seat, battle, slot):
        supports = seat.reader.sample_supports
        if supports is None or seat.reader.sample_vblank is None or not battle.active or battle.mode != 1:
            return None
        batch = seat.client.read_batch(SECONDARY_RENDER_PATHS)
        if batch is None or batch[1] != seat.reader.sample_vblank:
            return None
        teams = (slot if seat.number == 1 else 1 - slot,) if self.fixture else (1 - slot, slot)
        candidates = decode_secondary_render_candidates(battle, batch[2])
        for team in teams:
            if any(candidate.actor.role == 1 and candidate.actor.fighter_slot == team
                   and candidate.actor.character == supports[team] for candidate in candidates):
                return team, batch[1]
        return None

    def _wait_assist_candidate(self, seat, slot):
        deadline = time.monotonic() + 2
        limit = _guest_vblank(seat.client) + 54
        while time.monotonic() < deadline:
            self.guard.check()
            battle, ok = seat.sample()
            if ok and battle is not None:
                target = self._assist_target(seat, battle, slot)
                if target is not None:
                    return target[1]
            if _guest_vblank(seat.client) >= limit:
                break
            time.sleep(0.018)
        return None

    def _prepare_assist_bout(self, seats, slots, battles):
        """Call Touma with ordinary assist input before PPO records a decision."""
        opponent, sister = seats
        for index, (seat, slot, battle) in enumerate(zip(seats, slots, battles, strict=True)):
            supports = seat.reader.sample_supports
            if (seat.number != index or slot not in (0, 1) or not battle.active or battle.mode != 1
                    or supports is None or any(
                (battle.fighters[team].character, supports[team])
                != (LINEUP[expected]["attacker"], LINEUP[expected]["partner"])
                for team, expected in ((slot, index), (1 - slot, 1 - index))
            )):
                raise RuntimeError("The private assist preset selected a different native roster")
        for seat in seats:
            seat.control_history = None
        self.next_sample_us = [0, 0]
        self._wait_assist_ready(sister, slots[1], LINEUP[1]["partner"])
        sister.action(("ltrigger",), time.monotonic())
        try:
            self._wait_frames(sister, 12)
        finally:
            sister.action((), time.monotonic())
        visible_candidate_vblank = self._wait_assist_candidate(opponent, slots[0])
        pair.emit("arena_world_canary_prelude", actor=sister.number, observer=opponent.number,
                  hold_frames=12, action=["ltrigger"], included_in_rollout=False,
                  assist_candidate_vblank=visible_candidate_vblank)

    def _probe_assist(self, seat, battle, slot):
        now = seat.reader.sample_us
        if now is None or now < self.next_sample_us[seat.number]:
            return None
        target = self._assist_target(seat, battle, slot)
        if target is None:
            return None
        team, vblank = target
        self.next_sample_us[seat.number] = now + _CAPTURE_INTERVAL_US
        return self._capture(seat, slot, _ASSIST_ROLE, team, vblank, tries=4)

    def _probe_clone(self, seat, battle, slot):
        now = seat.reader.sample_us
        if (now is None or now < self.next_sample_us[seat.number]
                or not any(fighter.character == 6 for fighter in battle.fighters)):
            return None
        _, vblank, actors, camera = sample_native_actors(seat.client)
        if camera is None:
            return None
        team = next((team for team in (1 - slot, slot) if _candidate(actors, team) is not None), None)
        if team is None:
            return None
        self.next_sample_us[seat.number] = now + _CAPTURE_INTERVAL_US
        return self._capture(seat, slot, _CLONE_ROLE, team, vblank, tries=4)

    def _combined_target(self, seat, battle, slot, roles):
        supports = seat.reader.sample_supports
        now, vblank = seat.reader.sample_us, seat.reader.sample_vblank
        if now is None or vblank is None or not battle.active or battle.mode != 1:
            return None
        number = seat.number
        characters = tuple(f.character for f in battle.fighters)
        context = (id(seat.client), slot, battle.stage, characters, supports)
        previous = self._scan_context[number]
        if previous is None or context != previous[0] or now < previous[1] or vblank < previous[2]:
            self._next_scan_us[number] = 0
            self._next_role_capture_us[number] = dict.fromkeys(self.certified_roles, 0)
        self._scan_context[number] = (context, now, vblank)
        if now < self._next_scan_us[number]:
            return None
        eligible = {role for role in self.certified_roles if role in roles and self._remaining_captures[role] > 0
                    and now >= self._next_role_capture_us[number][role]}
        has_clone = _CLONE_ROLE in eligible and 6 in characters
        has_assist = (_ASSIST_ROLE in eligible
                      and isinstance(supports, tuple) and len(supports) == 2
                      and any(type(support) is int and 1 <= support <= 16 for support in supports))
        if not (has_clone or has_assist):
            return None
        self._next_scan_us[number] = now + _SCAN_INTERVAL_US
        batch = seat.client.read_batch(SECONDARY_RENDER_PATHS)
        if batch is None or batch[1] != vblank:
            return None
        candidates = decode_secondary_render_candidates(battle, batch[2])
        for team in (1 - slot, slot):
            if has_clone and any(
                (candidate.actor.role, candidate.actor.fighter_slot, candidate.actor.character) == (_CLONE_ROLE, team, 6)
                and candidate.action in (56, 120) for candidate in candidates
            ):
                return _CLONE_ROLE, team, vblank
        for team in (1 - slot, slot):
            if has_assist and any(
                (candidate.actor.role, candidate.actor.fighter_slot, candidate.actor.character)
                == (_ASSIST_ROLE, team, supports[team]) for candidate in candidates
            ):
                return _ASSIST_ROLE, team, vblank
        return None

    def _probe_combined(self, seat, battle, slot, roles):
        target = self._combined_target(seat, battle, slot, roles)
        if target is None:
            return None
        role, team, vblank = target
        self._next_role_capture_us[seat.number][role] = seat.reader.sample_us + _CAPTURE_INTERVAL_US
        self._remaining_captures[role] -= 1
        return self._capture(seat, slot, role, team, vblank, tries=1)

    def _capture(self, seat, slot, role, team, vblank, *, tries):
        self.guard.check()
        team_field = "assist_team" if role == _ASSIST_ROLE else "clone_team"
        pair.emit("arena_world_probe_started", seat=seat.number, vblank=vblank, **{team_field: team})

        def rejected(submission, region, framebuffer, reason):
            pair.emit("arena_world_probe_rejected", seat=seat.number, submission_vblank=submission,
                      region=region, framebuffer=framebuffer, reason=reason)

        if role == _ASSIST_ROLE:
            from fedora_world_canary import sample_assist_visibility

            return sample_assist_visibility(seat, pair.SEAT_PORTS[seat.number], slot, team,
                                            _guest_vblank, self.guard.check, tries=tries, on_rejection=rejected)
        return sample_clone_visibility(seat, pair.SEAT_PORTS[seat.number], slot, team, sample_native_actors,
                                       _guest_vblank, self.guard.check, tries=tries, live=True,
                                       on_rejection=rejected, exact_ge=self.exact_ge)

    def __call__(self, seat, battle, slot, *, remaining_roles=None):
        roles = self.certified_roles if remaining_roles is None else remaining_roles
        try:
            if self.collect_assists:
                return self._probe_combined(seat, battle, slot, roles)
            if self.assist:
                return self._probe_assist(seat, battle, slot) if _ASSIST_ROLE in roles else None
            return self._probe_clone(seat, battle, slot) if _CLONE_ROLE in roles else None
        except (PPSSPPError, UncertifiableFrame) as error:
            pair.emit("arena_world_probe_unavailable", seat=seat.number, reason=str(error))
            return None
