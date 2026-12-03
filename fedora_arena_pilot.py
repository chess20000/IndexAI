"""Verify the structured arena policy end to end in one private Ad Hoc pair."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from pickle import UnpicklingError
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import torch

from fedora_arena_entities import ArenaVisibilitySample
from fedora_arena_observation import ArenaInputHistory, ControlHistory, public_hud_entities, visible_attachment_entity
from fedora_arena_policy import ArenaKind, ArenaVisibility
from fedora_arena_reader import FedoraArenaReader
from fedora_arena_round_memory import ArenaRoundMemory
from fedora_arena_training import ArenaLearner, ArenaRollout, ArenaTerminal, fixed_arena_history
from fedora_online_reader import OnlineGameStateReader
from fedora_selfplay import BACKENDS, emit, run_pair
from fedora_selfplay_policy import (
    ARENA_CONTROL_ACTIONS, ARENA_CONTROL_VERSION, LEGACY_CONTROL_VERSION, ArenaControlIntent, SelfPlayBout,
)


_CERTIFIED_CLONE_KINDS = (ArenaKind.CLONE, ArenaKind.CLONE_SCREEN_POSITION)
_CERTIFIED_ASSIST_KINDS = (ArenaKind.ASSIST, ArenaKind.ASSIST_SCREEN_POSITION)
_ACTOR_PROBE_KINDS = {1: _CERTIFIED_ASSIST_KINDS, 2: _CERTIFIED_CLONE_KINDS}
_APPROVED_HISTORY_SCHEMA = "indexai-approved-exploratory-history-v1"


class _ExplorationBout(SelfPlayBout):
    def __init__(self, *args, recorder, queue_training=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = recorder
        self.queue_training = queue_training

    def archive(self, *, winner, terminal, slots, elapsed_guest_seconds, outcome):
        try:
            report = self.recorder.finalize(winner=winner, terminal=terminal, slots=slots,
                                            elapsed_guest_seconds=elapsed_guest_seconds, outcome=outcome)
        except (OSError, ValueError) as error:
            emit("arena_exploration_archive_failed", generation=self.generation, reason=str(error))
        else:
            emit("arena_exploration_finished", generation=self.generation, receipt=report)


class ArenaPilot:
    """Exercise whole rounds without mixing experimental and existing training data."""

    def __init__(self, learner: ArenaLearner, *, fighters_only: bool, queue: Path | None,
                 secondary_actors=False, itsuwa_render=False, world_observer=None, with_audio=False,
                 world_canary=None, low_health=None, opponent_style_archive: Path | None = None,
                 explore_directory: Path | None = None, explore_temperature: float = 1.5,
                 approved_opponents: Path | None = None, approved_opponent_percent: int = 10,
                 league_champion: Path | None = None, league_history: Path | None = None):
        self.learner = learner
        self.queue = queue
        self.fighters_only = fighters_only
        self.world_canary = world_canary
        self.roster_selection = getattr(world_canary, "roster_selection", "native_random")
        self.low_health = low_health
        self.prepare_bout = (low_health.prepare_bout if low_health is not None else
                             getattr(world_canary, "prepare_bout", None))
        assist = getattr(world_canary, "assist", False)
        self.certified_role = 1 if assist else 2
        combined = getattr(world_canary, "collect_assists", False) is True
        self.collect_actor_roles = frozenset(world_canary.certified_roles) if combined else frozenset()
        self.attachment_kinds = getattr(world_canary, "certified_kinds", ())
        self.certified_kinds = self.attachment_kinds or _ACTOR_PROBE_KINDS[self.certified_role]
        self.native_arena = not fighters_only and world_canary is None and world_observer is None
        self.league_enabled = league_champion is not None and league_history is not None
        if (league_champion is None) != (league_history is None) or (self.league_enabled and explore_directory is None):
            raise ValueError("The league requires an earlier champion, checkpoint history and exploration archive")
        self.league_champion, self.league_history = league_champion, league_history
        if explore_directory is not None and (
            not self.native_arena or queue is None or learner.training
            or explore_directory.resolve() == queue.resolve()
            or (approved_opponents is not None and not self.league_enabled)
            or type(explore_temperature) not in (float, int) or not isfinite(explore_temperature)
            or explore_temperature <= 1.0
        ):
            raise ValueError("Exploration requires private native collection, a separate archive and temperature > 1")
        if approved_opponents is not None and (
            not self.native_arena or queue is None or learner.training
            or type(approved_opponent_percent) is not int or not 0 <= approved_opponent_percent <= 100
        ):
            raise ValueError("Approved opponents require private native collection and an integer draw percentage")
        self.explore_directory = explore_directory
        self.explore_temperature = explore_temperature
        self._explore_source = learner.checkpoint if explore_directory is not None else None
        self._explore_files = TemporaryDirectory(prefix="indexai-exploration-") if explore_directory else None
        self._explore_stamp = None
        self._explore_checkpoint_sha256 = None
        self._next_exploratory_seat = None
        self.approved_opponents = approved_opponents
        self.approved_opponent_percent = approved_opponent_percent
        if opponent_style_archive is not None and (
            not self.native_arena or queue is None or opponent_style_archive.resolve() == queue.resolve()
        ):
            raise ValueError("Private style capture requires native collection and a distinct archive directory")
        self.opponent_style_archive = opponent_style_archive
        self.reader_type = (OnlineGameStateReader if fighters_only else partial(
            FedoraArenaReader, secondary_actors=secondary_actors,
            itsuwa_render=itsuwa_render and not self.native_arena,
            world_observer=world_observer, native_arena=self.native_arena,
        ))
        self.scope = ("fighters_controls_and_contacts" if fighters_only
                      else "fighters_hud_moves_controls_and_contacts")
        if secondary_actors:
            self.scope += "_with_secondary_actor_probe"
        if self.native_arena:
            self.scope += "_with_native_actors_and_attachments"
        if itsuwa_render and not self.native_arena:
            self.scope += "_with_rendered_itsuwa_elements"
        if world_observer is not None:
            self.scope += "_with_displayed_world_objects"
        if world_canary is not None:
            suffix = "assist_and_clone" if self.collect_actor_roles else self.certified_kinds[0].name.lower()
            self.scope += f"_with_certified_visible_{suffix}"
        if with_audio:
            self.scope += "_with_local_audio"
        self.audio = {} if with_audio else None
        self.histories = [None, None]
        self.recorded = [[], []]
        self.round_memories = None
        self.recorded_round_memory: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
        self.style_memories = None
        self.style_round = None
        self.certified_decisions = 0
        self.observed_roles: set[int] = set()
        self.completed = False

    @property
    def generation(self):
        return self.learner.generation

    def refresh(self):
        if self._explore_source is None:
            return self.learner.refresh()
        with self._explore_source.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            stamp = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if stamp == self._explore_stamp:
                return False
            payload = stream.read()
            end = os.fstat(stream.fileno())
        if (end.st_mtime_ns, end.st_size, len(payload)) != (stat.st_mtime_ns, stat.st_size, stat.st_size):
            raise OSError("Exploration source was modified in place during checkpoint pinning")
        pinned = Path(self._explore_files.name) / f"checkpoint-{uuid4().hex}.pt"
        with pinned.open("xb") as stream:
            stream.write(payload)
        try:
            learner = ArenaLearner(pinned, training=False, device=self.learner.device,
                                   action_version=self.learner.action_version)
            if (learner.lineage, learner.parent_sha256, learner.base_generation, learner.round_memory_version) != (
                self.learner.lineage, self.learner.parent_sha256, self.learner.base_generation,
                self.learner.round_memory_version,
            ):
                raise ValueError("Exploration checkpoint changed lineage or architecture")
        except Exception:
            pinned.unlink(missing_ok=True)
            raise
        if self._explore_stamp is not None:
            self.learner.checkpoint.unlink(missing_ok=True)
        self.learner = learner
        self._explore_stamp = stamp
        self._explore_checkpoint_sha256 = sha256(payload).hexdigest()
        return True

    def open_audio(self, stack, seat, directory):
        if self.audio is None:
            return None
        from fedora_arena_audio import WINDOW_SAMPLES
        from fedora_scene_audio import AudioCapture

        path = directory / "game-audio.fifo"
        self.audio[seat] = stack.enter_context(AudioCapture(path, samples=WINDOW_SAMPLES))
        return path

    def _compatible_history_opponent(self, opponent):
        return (
            self.native_arena and self.queue is not None
            and isinstance(opponent, ArenaLearner) and not opponent.training
            and opponent.action_version == self.learner.action_version == ARENA_CONTROL_VERSION
            and getattr(opponent.model, "uses_round_memory", False)
                == getattr(self.learner.model, "uses_round_memory", False)
            and getattr(opponent.model, "uses_opponent_style", False)
                == getattr(self.learner.model, "uses_opponent_style", False)
            and opponent.lineage == self.learner.lineage
            and opponent.parent_sha256 == self.learner.parent_sha256
            and opponent.base_generation == self.learner.base_generation
            and self.learner.base_generation <= opponent.generation < self.generation
        )

    def load_history_opponent(self, path, *, behavior_temperature=1.0):
        if (type(behavior_temperature) not in (float, int) or not isfinite(behavior_temperature)
                or behavior_temperature <= 0):
            raise ValueError("A historical opponent requires a positive finite temperature")
        opponent = ArenaLearner(path, device="cpu", training=False, action_version=ARENA_CONTROL_VERSION)
        if not self._compatible_history_opponent(opponent):
            raise ValueError("Historical checkpoint does not match the learner's V2 lineage")
        opponent.behavior_temperature = behavior_temperature
        return opponent

    def draw_approved_history_opponent(self, rng, *, percent=None):
        percent = self.approved_opponent_percent if percent is None else percent
        if self.approved_opponents is None or percent == 0:
            return None
        try:
            manifest = json.loads(self.approved_opponents.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            emit("arena_approved_manifest_unavailable", reason=str(error))
            return None
        if (not isinstance(manifest, dict) or manifest.get("schema") != _APPROVED_HISTORY_SCHEMA
                or not isinstance(manifest.get("opponents"), list)):
            emit("arena_approved_manifest_unavailable", reason="Invalid approved exploration manifest")
            return None
        rows = manifest["opponents"]
        if not rows or rng.randrange(100) >= percent:
            return None
        for row in rng.sample(rows, len(rows)):
            try:
                if not isinstance(row, dict) or not row.get("tactics"):
                    raise ValueError("Approved opponent lacks retested tactics")
                path = Path(row["checkpoint"])
                generation, temperature = row["generation"], row["behavior_temperature"]
                if (not path.is_absolute() or type(generation) is not int
                        or not self.learner.base_generation <= generation < self.generation
                        or type(temperature) not in (float, int) or not isfinite(temperature) or temperature <= 1.0):
                    raise ValueError("Approved opponent has invalid path, generation or temperature")
                payload = path.read_bytes()
                digest = sha256(payload).hexdigest()
                if digest != row["checkpoint_sha256"]:
                    raise ValueError("Approved opponent checkpoint SHA-256 differs from its retest")
                with TemporaryDirectory(prefix="indexai-approved-") as temporary:
                    pinned = Path(temporary) / path.name
                    pinned.write_bytes(payload)
                    opponent = self.load_history_opponent(pinned, behavior_temperature=temperature)
                if opponent.generation != generation:
                    raise ValueError("Approved opponent generation differs from its retest")
                opponent.checkpoint = path
                opponent.approved_checkpoint_sha256 = digest
                return opponent
            except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, UnpicklingError) as error:
                emit("arena_approved_opponent_unavailable", reason=str(error))
        return None

    def draw_league_opponent(self, rng):
        if not self.league_enabled:
            return None
        draw = rng.randrange(100)
        pools = ("champion", "history") if draw < 40 else ("history", "champion")
        if draw >= 80:
            pools = ("approved", *(pools if rng.randrange(2) else pools[::-1]))
        else:
            pools += ("approved",)
        for pool in pools:
            if pool == "approved":
                opponent = self.draw_approved_history_opponent(rng, percent=100)
                if opponent is not None:
                    opponent.opponent_pool = pool
                    return opponent
                continue
            paths = [self.league_champion]
            if pool == "history":
                paths = sorted(self.league_history.glob("generation-*.pt"))
                rng.shuffle(paths)
            for path in paths:
                suffix = path.stem.removeprefix("generation-")
                generation = int(suffix) if pool == "history" and suffix.isascii() and suffix.isdecimal() else None
                if pool == "history" and (
                    generation is None or not self.learner.base_generation <= generation < self.generation
                ):
                    continue
                try:
                    opponent = self.load_history_opponent(path, behavior_temperature=0.9 if pool == "history" else 1.0)
                    if generation is not None and opponent.generation != generation:
                        raise ValueError("Historical filename and checkpoint generation do not agree")
                except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, UnpicklingError) as error:
                    emit("arena_league_opponent_unavailable", pool=pool, checkpoint=str(path), reason=str(error))
                    continue
                opponent.opponent_pool = pool
                return opponent
        return None

    def new_bout(self, *, seed, opponent=None, opponent_seat=None):
        if (opponent is None) != (opponent_seat is None) or (
            opponent is not None and (type(opponent_seat) is not int or opponent_seat not in (0, 1)
                                      or not self._compatible_history_opponent(opponent))
        ):
            raise ValueError("A historical opponent requires one seat and a frozen earlier checkpoint of the same V2 lineage")
        exploring = self.explore_directory is not None
        if self.league_enabled and opponent is None:
            raise ValueError("League rounds require an earlier same-lineage frozen defender")
        if exploring and not self.league_enabled and opponent is not None:
            raise ValueError("An exploration round uses the same pinned checkpoint on both seats")
        if exploring and self._explore_stamp is None:
            self.refresh()
        self.histories = [None, None]
        self.recorded = [[], []]
        self.round_memories = ((ArenaRoundMemory(), ArenaRoundMemory())
                               if getattr(self.learner.model, "uses_round_memory", False) else None)
        self.recorded_round_memory = ([], [])
        self.style_memories, self.style_round = None, None
        use_style = getattr(self.learner.model, "uses_opponent_style", False) is True
        style_archive = self.opponent_style_archive is not None and not exploring
        index = None
        if use_style or style_archive:
            from fedora_opponent_style import ArenaStyleMemory, style_index_from_env

            index = style_index_from_env() if use_style else None
            self.style_memories = (ArenaStyleMemory(index), ArenaStyleMemory(index))
        if style_archive:
            from fedora_opponent_style_corpus import PrivateStyleRound

            self.style_round = PrivateStyleRound()
        self.certified_decisions = 0
        self.observed_roles.clear()
        if self.collect_actor_roles:
            self.world_canary.begin_bout()
        temperatures = [1.0, 1.0]
        if opponent is not None:
            temperatures[opponent_seat] = getattr(opponent, "behavior_temperature", 1.0)
        options = {}
        bout_class = SelfPlayBout
        if exploring:
            from fedora_arena_exploration import ExplorationRecorder

            if self.league_enabled:
                seat = 1 - opponent_seat
            else:
                seat = self._next_exploratory_seat if self._next_exploratory_seat is not None else seed % 2
                self._next_exploratory_seat = 1 - seat
            temperatures[seat] = self.explore_temperature
            recorder = ExplorationRecorder(self.explore_directory, style_index=index)
            recorder.begin(exploratory_seat=seat, generation=self.generation, checkpoint=self.learner.checkpoint,
                           checkpoint_sha256=self._explore_checkpoint_sha256,
                           behavior_temperature=temperatures[seat], opponent_temperature=temperatures[1 - seat],
                           seed=seed)
            options["recorder"] = recorder
            options["queue_training"] = self.league_enabled
            bout_class = _ExplorationBout
            emit("arena_exploration_started", generation=self.generation, exploratory_seat=seat,
                 seat_temperatures=temperatures, checkpoint_sha256=self._explore_checkpoint_sha256)
        if temperatures != [1.0, 1.0]:
            options["sampling_temperatures"] = tuple(temperatures)
        return bout_class(
            self.learner.model, torch.device("cpu"), self.generation, seed, training=True,
            action_version=getattr(self.learner, "action_version", LEGACY_CONTROL_VERSION),
            opponent_model=opponent.model if opponent is not None else None,
            opponent_seat=opponent_seat, opponent_generation=opponent.generation if opponent is not None else None,
            **options,
        )

    def act(self, bout, battle, slot, supports, seat):
        number = seat.number
        history = self.histories[number]
        if history is None:
            history = ArenaInputHistory(slot)
            self.histories[number] = history
            seat.control_history = ControlHistory()
            seat.control_history.record(seat.held, seat.reader.sample_us)
        sample_us, vblank = seat.reader.sample_us, seat.reader.sample_vblank
        public = getattr(seat.reader, "sample_arena", None)
        certified_actor = ()
        certified_attachment = None
        proof = None
        remaining_roles = self.collect_actor_roles - self.observed_roles
        probe_pending = bool(remaining_roles) if self.collect_actor_roles else self.certified_decisions == 0
        if self.world_canary is not None and probe_pending and sample_us is not None and vblank is not None:
            if self.collect_actor_roles:
                sample = self.world_canary(seat, battle, slot, remaining_roles=remaining_roles)
            else:
                sample = self.world_canary(seat, battle, slot)
            if self.attachment_kinds and sample is not None:
                from fedora_attachment_training_probe import AttachmentBehaviorSample

                if (isinstance(sample, AttachmentBehaviorSample) and sample.receipt.kind in self.attachment_kinds
                        and sample.matches(number, slot, battle, sample_us, vblank, client=seat.client,
                                           supports=supports)):
                    certified_attachment = visible_attachment_entity(sample.receipt)
                    if certified_attachment is not None:
                        battle, sample_us, public = sample.battle, sample.receipt.guest_us, sample.public
                        proof = sample.proof
                if proof is None:
                    emit("arena_world_sample_mismatch", seat=number, slot=slot, vblank=vblank,
                         kind=self.certified_kinds[0].name)
            elif isinstance(sample, ArenaVisibilitySample):
                allowed_roles = remaining_roles if self.collect_actor_roles else (self.certified_role,)
                if (sample.actor.role in allowed_roles
                        and sample.matches(number, slot, battle, sample_us, vblank, client=seat.client,
                                           supports=supports)):
                    battle, sample_us, public = sample.battle, sample.guest_us, sample.public
                    certified_actor = (sample.actor,)
                    proof = sample.proof
                else:
                    emit("arena_world_sample_mismatch", seat=number, slot=slot, vblank=vblank,
                         sampled_seat=sample.seat, sampled_slot=sample.slot, sampled_vblank=sample.display_vblank,
                         delta_guest_us=sample.guest_us - sample_us)
        entities = () if self.fighters_only else public_hud_entities(battle, slot, public)
        if certified_attachment is not None:
            entities += (certified_attachment,)
        own_controls = seat.control_history.entities(sample_us)
        if self.audio is not None:
            from fedora_arena_audio import MAX_WINDOW_AGE, audio_entities

            entities += audio_entities(self.audio[number].snapshot(max_age=MAX_WINDOW_AGE))
        secondary = public.secondary_actors if public is not None else ()
        objects = public.world_objects if public is not None else ()
        if self.native_arena:
            objects = seat.reader.native_world_objects(battle)
        history.observe(battle, sample_us, (*entities, *own_controls),
                        secondary_actors=certified_actor or secondary,
                        world_objects=objects, native_objects=self.native_arena)
        inputs = fixed_arena_history(history.tensors())
        before = len(bout._decisions[number])
        round_memory = None
        if self.round_memories is not None:
            round_memory = self.round_memories[number].observe(battle, slot, sample_us)
        if self.style_memories is not None:
            style = self.style_memories[number].observe(battle, slot, supports, sample_us)
            if getattr(self.learner.model, "uses_opponent_style", False) is True:
                round_memory = torch.cat((round_memory, style))
        if round_memory is None:
            buttons = bout.act(battle, slot, supports, seat=number, arena=inputs)
        else:
            buttons = bout.act(battle, slot, supports, seat=number, arena=inputs, round_memory=round_memory)
        if isinstance(bout, _ExplorationBout):
            if type(sample_us) is int and len(bout._decisions[number]) == before + 1:
                bout.recorder.observe(seat=number, slot=slot, battle=battle, guest_us=sample_us, supports=supports,
                                      action=bout._decisions[number][-1].action,
                                      temperature=bout.sampling_temperatures[number])
            if not bout.queue_training:
                return buttons
        if len(bout._decisions[number]) == before + 1:
            self.recorded[number].append(inputs)
            if round_memory is not None:
                self.recorded_round_memory[number].append(round_memory)
            if self.style_round is not None and type(sample_us) is int:
                query = self.style_memories[number].latest_query
                if query is not None:
                    self.style_round.add(query, bout._decisions[number][-1].action, number, sample_us)
            if proof is not None:
                self.certified_decisions += 1
                kind = self.certified_kinds[0]
                if certified_actor:
                    role = certified_actor[0].role
                    self.observed_roles.add(role)
                    kind = _ACTOR_PROBE_KINDS[role][0]
                emit("arena_world_behavior_decision", generation=bout.generation, seat=number, slot=slot,
                     decision=before, buttons=asdict(buttons) if isinstance(buttons, ArenaControlIntent) else buttons,
                     kind=kind.name,
                     evidence=asdict(proof))
        return buttons

    def update(self, bout, rollout, terminal, slots, seconds):
        if isinstance(bout, _ExplorationBout) and not bout.queue_training:
            return
        if seconds is None:
            emit("arena_update_skipped", reason="No verified guest duration")
            return
        result = ArenaTerminal.from_battles(terminal, slots, seconds)
        if self.low_health is not None:
            self.low_health.verify_rollout(rollout, terminal, slots, result)
        observations = self.recorded[0] + self.recorded[1]
        if self.world_canary is not None and not self.collect_actor_roles and not self.certified_decisions:
            emit("arena_update_skipped", reason="No renderer-certified behavior decision", generation=bout.generation)
            return
        rollout_options = {}
        if self.round_memories is not None:
            rollout_options["round_memory"] = tuple(torch.stack(frames) for frames in self.recorded_round_memory)
        arena_rollout = ArenaRollout.from_histories(rollout, observations, result, lineage=self.learner.lineage,
                                                   **rollout_options)
        if self.style_round is not None:
            try:
                path = self.style_round.save(self.opponent_style_archive, terminal=result)
                if path is not None:
                    emit("arena_style_round_archived", generation=bout.generation, path=str(path))
            except (OSError, ValueError) as error:
                emit("arena_style_round_archive_failed", generation=bout.generation, reason=str(error))
        if self.queue is not None:
            path = self.queue / f"arena-{uuid4().hex}.pt"
            arena_rollout.save(path)
            training_slice = rollout.training_slice
            categories = arena_rollout.arena_categories[training_slice, -1]
            features = arena_rollout.arena_features[training_slice, -1]
            kinds = categories[..., 0]
            present = arena_rollout.arena_present[training_slice, -1]
            visible = present & (categories[..., 3] == ArenaVisibility.VISIBLE)
            native = present & (categories[..., 3] == ArenaVisibility.UNKNOWN)
            native_attachments = native & (
                (kinds == ArenaKind.RUNE) | (kinds == ArenaKind.PROJECTILE)
                | ((kinds >= ArenaKind.MIKOTO_HOLD) & (kinds <= ArenaKind.LAST_ORDER_SURROUND))
            )
            native_positions = torch.isfinite(features[..., :3]).all(dim=-1)
            quantities = features[..., -1]
            known = present & torch.isfinite(quantities)
            itsuwa = known & (kinds == ArenaKind.ITSUWA_MARK_ACTIVE)
            elements = present & (kinds >= ArenaKind.ITSUWA_FIRE_MARK) & (kinds <= ArenaKind.ITSUWA_EARTH_MARK)
            origami = known & (kinds >= ArenaKind.ORIGAMI_NORTH) & (kinds <= ArenaKind.ORIGAMI_EAST)
            sound = known & (kinds >= ArenaKind.AUDIO_BAND_FIRST) & (kinds <= ArenaKind.AUDIO_BAND_LAST)
            control_commands = {}
            if bout.action_version == ARENA_CONTROL_VERSION:
                actions = rollout.actions[training_slice]
                latches = [i for i, intent in enumerate(ARENA_CONTROL_ACTIONS) if intent.press]
                releases = [i for i, intent in enumerate(ARENA_CONTROL_ACTIONS) if intent.release]
                control_commands = {
                    "latch_commands": int(torch.isin(actions, actions.new_tensor(latches)).sum()),
                    "release_commands": int(torch.isin(actions, actions.new_tensor(releases)).sum()),
                }
            emit("arena_rollout_queued", observation_scope=self.scope, rollout=path.name,
                 samples=arena_rollout.training_samples,
                 generation=self.generation, winner=result.winner,
                 **({"learning_seat": rollout.learning_seat, "opponent_generation": rollout.opponent_generation}
                    if rollout.learning_seat is not None else {}),
                 **({"learning_temperature": rollout.learning_temperature}
                    if rollout.learning_temperature != 1.0 else {}),
                 stiyl_hud_samples=int((known & (kinds == ArenaKind.RUNE_COUNTER)).any(dim=-1).sum()),
                 sister_hud_samples=int((known & (kinds == ArenaKind.SISTER_NETWORK_LEVEL)).any(dim=-1).sum()),
                 timer_samples=int((known & (kinds == ArenaKind.ROUND_TIME)).any(dim=-1).sum()),
                 gauge_samples=int((known & (kinds >= ArenaKind.OD_SEGMENTS)
                                    & (kinds <= ArenaKind.ASSIST_READY)).any(dim=-1).sum()),
                 itsuwa_hud_samples=int(itsuwa.any(dim=-1).sum()),
                 itsuwa_mark_active_samples=int((itsuwa & (quantities > 0)).any(dim=-1).sum()),
                 itsuwa_element_samples=int(elements.any(dim=-1).sum()),
                 origami_hud_samples=int(origami.any(dim=-1).sum()),
                 origami_active_samples=int((origami & (quantities > 0)).any(dim=-1).sum()),
                 visible_clone_samples=int((visible & (kinds == ArenaKind.CLONE)).any(dim=-1).sum()),
                 visible_clone_position_samples=int((visible & (kinds == ArenaKind.CLONE_SCREEN_POSITION))
                                                    .any(dim=-1).sum()),
                 visible_assist_samples=int((visible & (kinds == ArenaKind.ASSIST)).any(dim=-1).sum()),
                 visible_assist_position_samples=int((visible & (kinds == ArenaKind.ASSIST_SCREEN_POSITION))
                                                     .any(dim=-1).sum()),
                 visible_projectile_samples=int((visible & (kinds == ArenaKind.PROJECTILE)).any(dim=-1).sum()),
                 visible_rune_samples=int((visible & (kinds == ArenaKind.RUNE)).any(dim=-1).sum()),
                 native_clone_samples=int((native & native_positions & (kinds == ArenaKind.CLONE)).any(dim=-1).sum()),
                 native_assist_samples=int((native & native_positions & (kinds == ArenaKind.ASSIST)).any(dim=-1).sum()),
                 native_attachment_samples=int((native_attachments & native_positions).any(dim=-1).sum()),
                 action_version=bout.action_version,
                 audio_samples=int(sound.any(dim=-1).sum()),
                 audible_samples=int((sound & (quantities > 0)).any(dim=-1).sum()),
                 control_samples=int((present & (kinds >= ArenaKind.CONTROL_UP)
                                      & (kinds <= ArenaKind.CONTROL_R)).any(dim=-1).sum()),
                 hp_change_samples=int((known & (kinds == ArenaKind.FIGHTER_HP_CHANGE)).any(dim=-1).sum()),
                 guard_samples=int((present & (kinds == ArenaKind.GUARD_CONTACT)).any(dim=-1).sum()),
                 **control_commands)
            return
        started = time.monotonic()
        probe_kinds = self.certified_kinds if self.world_canary is not None else ()
        report = self.learner.update([arena_rollout], probe_kinds=probe_kinds)
        emit("arena_update", observation_scope=self.scope,
             update_wall_seconds=round(time.monotonic() - started, 2), **report)
        if self.world_canary is not None:
            self.completed = report["updated"] and all(
                audit["visible_decisions"] > 0 and audit["gradient_max"] > 0
                for audit in report["entity_probes"].values()
            )
            if self.completed:
                receipt_path = self.learner.checkpoint.with_name("world-canary-rollout.pt")
                arena_rollout.save(receipt_path)
                emit("arena_world_canary_complete", checkpoint=str(self.learner.checkpoint), lineage=arena_rollout.lineage,
                     rollout=str(receipt_path), certified_decisions=self.certified_decisions,
                     behavior_generation=bout.generation, **report)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "iso", "save-template", "directory"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("parent", "checkpoint", "queue", "continue-from"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--collect", action="store_true", help="Publish verified rounds to the arena learner")
    parser.add_argument("--fighters-only", action="store_true", help="Disable supplemental HUD telemetry for comparison")
    parser.add_argument("--secondary-actors", action="store_true", help="Probe secondary actor telemetry in a private run")
    parser.add_argument("--itsuwa-render", action=argparse.BooleanOptionalAction,
                        help="Verify Itsuwa elements against submitted HUD geometry")
    parser.add_argument("--audio", action="store_true", help="Include per-client audible frequency bands")
    parser.add_argument("--world-canary", action="store_true",
                        help="Train an isolated copy only after a live renderer-certified scene decision")
    parser.add_argument("--world-canary-exact-ge", action="store_true",
                        help="Use the PPSSPP debugger's exact-VBlank GE recording option")
    parser.add_argument("--assist", action="store_true", help="Verify an ordinary L assist in the exact world canary")
    collector = parser.add_mutually_exclusive_group()
    collector.add_argument("--world-clone-collector", action="store_true",
                           help="Collect private random bouts only when the local display certifies a clone")
    collector.add_argument("--world-actor-collector", action="store_true",
                           help="Collect private random bouts with locally certified clones and ordinary assists")
    parser.add_argument("--backend", default="VULKAN_CPU", choices=BACKENDS)
    parser.add_argument("--parallel-native-controls", action=argparse.BooleanOptionalAction,
                        help="Overlap the two native NULL combat streams")
    parser.add_argument("--opponent-history", type=Path)
    parser.add_argument("--opponent-style-archive", type=Path,
                        help="Archive past-only decisions from completed private native rounds")
    parser.add_argument("--explore-directory", type=Path, help="Retain qualified native exploration clips separately")
    parser.add_argument("--explore-temperature", type=float, default=1.5,
                        help="Sampling temperature of the alternating exploration seat")
    parser.add_argument("--approved-opponents", type=Path, help="Manifest of retested exploratory opponents")
    parser.add_argument("--approved-opponent-percent", type=int, choices=range(101), default=10, metavar="0..100")
    parser.add_argument("--league-champion", type=Path, help="Pinned earlier same-lineage league champion")
    parser.add_argument("--league-history", type=Path, help="Earlier same-lineage league checkpoint directory")
    parser.add_argument("--opponent-history-percent", type=int, choices=range(101), default=0, metavar="0..100",
                        help="Share of native V2 sets with a frozen opponent drawn from training checkpoints")
    parser.add_argument("--low-health-percent", type=int, choices=range(101), default=0, metavar="0..100",
                        help="Sample one reduced opening HP in this share of private native V2 rounds")
    parser.add_argument("--bouts", type=int)
    parser.add_argument("--seed", default=9919, type=int)
    parser.add_argument("--render-skip", default=2, type=int, choices=range(9))
    parser.add_argument("--second-slot", default=0, type=int, choices=(0, 1))
    args = parser.parse_args()
    native_controls = args.backend == "NULL" and args.collect and not (
        args.fighters_only or args.secondary_actors or args.itsuwa_render or args.audio or args.world_canary
    )
    if args.parallel_native_controls is None:
        args.parallel_native_controls = native_controls
    elif args.parallel_native_controls and not native_controls:
        parser.error("--parallel-native-controls requires private native --collect with --backend NULL")
    if args.opponent_history_percent and (not native_controls or args.opponent_history is None):
        parser.error("Historical V2 opponents require native NULL --collect and --opponent-history")
    if args.low_health_percent and not native_controls:
        parser.error("Reduced opening HP requires private native NULL --collect")
    if args.opponent_history is not None:
        args.opponent_history = args.opponent_history.resolve()
        if not args.opponent_history.is_dir():
            parser.error("--opponent-history must point to a directory of training checkpoints")
    if args.fighters_only and (args.secondary_actors or args.itsuwa_render):
        parser.error("Structured telemetry requires the arena reader")
    if args.itsuwa_render is None:
        args.itsuwa_render = args.world_canary and not args.fighters_only
    canary_backend = args.backend == "VULKAN" or (args.assist and args.backend == "VULKAN_CPU")
    if args.world_canary and (args.collect or args.fighters_only or args.continue_from is None
                              or not canary_backend or args.render_skip != 0):
        parser.error("The world canary requires a standalone --continue-from run with Vulkan and --render-skip 0")
    if args.world_canary_exact_ge and not args.world_canary:
        parser.error("Exact GE recording is available only in the isolated world canary")
    if args.assist and (not args.world_canary_exact_ge or args.audio):
        parser.error("Run --assist with --world-canary --world-canary-exact-ge")
    collect_world_actors = args.world_clone_collector or args.world_actor_collector
    if collect_world_actors or (args.collect and args.itsuwa_render):
        parser.error("Arena collectors use native actors and attachments")
    if args.collect and (args.checkpoint is None or args.queue is None or args.parent is not None):
        parser.error("Collection requires --checkpoint and --queue")
    if args.collect and args.continue_from is not None:
        parser.error("Collection cannot start a separate checkpoint copy")
    league = args.league_champion is not None and args.league_history is not None
    if (args.league_champion is None) != (args.league_history is None) or (league and args.explore_directory is None):
        parser.error("The league requires --league-champion, --league-history and --explore-directory")
    if args.explore_directory is not None and (
        not native_controls or args.explore_directory.resolve() == args.queue.resolve()
        or args.opponent_history_percent or (args.approved_opponents is not None and not league)
        or not isfinite(args.explore_temperature) or args.explore_temperature <= 1.0
    ):
        parser.error("Exploration requires native NULL collection, one shared model, a distinct archive and temperature > 1")
    if args.approved_opponents is not None and not native_controls:
        parser.error("Approved opponents require native NULL collection")
    if args.opponent_style_archive is not None and (
        not args.collect or args.fighters_only or args.opponent_style_archive.resolve() == args.queue.resolve()
    ):
        parser.error("--opponent-style-archive requires native --collect and a separate directory from --queue")
    if not args.collect and ((args.parent is None) == (args.continue_from is None)
                             or args.checkpoint is not None or args.queue is not None):
        parser.error("Standalone mode requires exactly one of --parent and --continue-from")
    for name in ("exe", "iso", "save_template", "parent", "directory", "queue", "checkpoint", "continue_from"):
        if getattr(args, name) is None:
            continue
        setattr(args, name, getattr(args, name).resolve())
    root = args.directory
    if not args.collect:
        root.mkdir(parents=True, exist_ok=True)
        args.checkpoint = root / "model.pt"
        args.directory = root / f"clients-{time.time_ns()}"
    args.directory.mkdir(parents=True)
    args.menu_timeout, args.fight_timeout = 100, 210
    args.guest_combat_clock = False
    args.opponent_history_max_age = 1000
    args.bouts = args.bouts if args.bouts is not None else (0 if args.collect or args.world_canary else 1)
    torch.set_num_threads(1)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    if args.collect:
        low_health = None
        if args.low_health_percent:
            from fedora_low_health_selfplay import LowHealthCurriculum

            low_health = LowHealthCurriculum(args.low_health_percent, seed=args.seed)
        version = ARENA_CONTROL_VERSION if args.opponent_history_percent or low_health is not None else None
        learner = ArenaLearner(args.checkpoint, training=False, device="cpu", action_version=version)
        run_pair(args, policy_pilot=ArenaPilot(learner, fighters_only=args.fighters_only, queue=args.queue,
                                             secondary_actors=args.secondary_actors, itsuwa_render=args.itsuwa_render,
                                             with_audio=args.audio, low_health=low_health,
                                             opponent_style_archive=args.opponent_style_archive,
                                             explore_directory=args.explore_directory,
                                             explore_temperature=args.explore_temperature,
                                             approved_opponents=args.approved_opponents,
                                             approved_opponent_percent=args.approved_opponent_percent,
                                             league_champion=args.league_champion,
                                             league_history=args.league_history))
        return
    with (root / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.continue_from is not None:
            if args.checkpoint.exists():
                raise FileExistsError("Use a fresh output directory when continuing from a checkpoint")
            shutil.copyfile(args.continue_from, args.checkpoint)
        world_canary = None
        if args.world_canary:
            from fedora_world_training_probe import WorldTrainingProbe

            world_canary = WorldTrainingProbe(exact_ge=args.world_canary_exact_ge, fixture=True, assist=args.assist)
            world_canary.configure_roster()
        learner = ArenaLearner(args.checkpoint, initial_checkpoint=args.parent, seed=args.seed, device="cpu")
        run_pair(args, policy_pilot=ArenaPilot(learner, fighters_only=args.fighters_only, queue=None,
                                             secondary_actors=args.secondary_actors, itsuwa_render=args.itsuwa_render,
                                             with_audio=args.audio, world_canary=world_canary))


if __name__ == "__main__":
    main()
