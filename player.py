"""Run the fighting policy on an isolated PPSSPP instance."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
from threading import Thread
import time

from accel_policy import NATIVE_ASSIST_STYLES, TEACHER_STYLES
from game_state import DISC_ID, GameStateReader
from learning import SurvivalLearner
from policy import ATTACK_BUTTONS, CombatPolicy, InputAction, Observation
from ppsspp import CVN_PLAY_SERVER, PPSSPPClient, PPSSPPError, launch


PSP_FIGHTERS = {
    1: "touma",
    2: "mikoto",
    3: "stiyl",
    4: "kanzaki",
    5: "accelerator",
    6: "misaka_sister",
    7: "kuroko",
    8: "tsuchimikado",
    9: "sasha",
    10: "oriana",
    11: "itsuwa",
    12: "kazakiri",
    13: "acqua",
    14: "mugino",
}
NEURAL_TEAM = (5, 8)  # Accelerator, Tsuchimikado Motoharu.
FIGHT_BUTTONS = (
    "up", "down", "left", "right", "square", "triangle", "circle", "cross", "ltrigger", "rtrigger",
)
PROJECT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = PROJECT_DIR.parent / "windows-ppsspp" / "package"
MODEL_PATH = PROJECT_DIR / "data" / "survival-model.json"
NETPLAY_MODEL_PATH = PROJECT_DIR / "data" / "cvn-model.json"
LOCAL_PACKAGES = PROJECT_DIR / ".deps"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))


class FighterController:
    def __init__(
        self, client, *, slot, forced_character=None, seed=None, learner=None, neural=None,
        teacher_style=None, native_assist=False,
    ):
        self.client = client
        self.slot = slot
        self.forced_character = forced_character
        self.seed = seed
        self.learner = learner
        self.neural = neural
        self.teacher_style = teacher_style
        self.native_assist = native_assist or teacher_style in NATIVE_ASSIST_STYLES
        self.policy = None
        self.previous = None
        self.action = None
        self.analog = (0.0, 0.0)
        self.guard_until = 0.0
        self.clear()

    def clear(self):
        self.client.set_buttons(dict.fromkeys(FIGHT_BUTTONS, False))
        self.client.set_analog(0.0, 0.0)
        self.analog = (0.0, 0.0)
        self.action = None
        self.previous = None
        self.guard_until = 0.0
        if self.policy is not None:
            self.policy.reset()

    def step(self, battle, now):
        can_play = battle is not None and battle.active
        if can_play and self.learner is not None and self.learner.mode == "survival":
            can_play = battle.survival
        if not can_play:
            if self.learner is not None and self.previous is not None:
                winner = battle.knockout_winner if battle is not None else None
                self.learner.end_round(None if winner is None else winner == self.slot, now)
                if self.learner.mode == "survival":
                    self.learner.save()
            if self.action is not None:
                if self.neural is not None and not self.neural.training:
                    self.neural.abort_round()
                self.clear()
            return None

        player = battle.fighters[self.slot]
        opponent = battle.fighters[1 - self.slot]
        character = self.forced_character or PSP_FIGHTERS.get(player.character)
        if character is None:
            if self.action is not None:
                self.clear()
            return None
        if self.policy is None or self.policy.character != character:
            self.clear()
            if self.teacher_style is not None and character == "accelerator":
                from accel_policy import AcceleratorPolicy

                self.policy = AcceleratorPolicy(style=self.teacher_style, seed=self.seed)
            else:
                aggression = getattr(self.neural, "aggression", 0.0) if character == "accelerator" else 0.0
                self.policy = CombatPolicy(
                    character, seed=self.seed, attack_recovery_scale=1.0 - 0.30 * aggression,
                )

        distance = battle.distance
        support_timer = player.assist_cooldown if self.native_assist and character == "accelerator" else None
        hit_confirmed = self_hit_confirmed = False
        opponent_approaching = False
        if self.previous is not None and self.previous.stage == battle.stage and self.previous.mode == battle.mode:
            previous_player = self.previous.fighters[self.slot]
            previous_opponent = self.previous.fighters[1 - self.slot]
            if previous_player.character == player.character and previous_opponent.character == opponent.character:
                hit_confirmed = opponent.hit_confirmed_since(previous_opponent)
                self_hit_confirmed = player.hit_confirmed_since(previous_player)
                if self_hit_confirmed:
                    self.guard_until = now + 0.25
                if player.position and opponent.position and previous_opponent.position and distance:
                    movement = sum(
                        (opponent.position[axis] - previous_opponent.position[axis])
                        * (player.position[axis] - opponent.position[axis])
                        for axis in (0, 1)
                    )
                    opponent_approaching = movement > distance * 0.03
        observation = Observation(
            phase="battle",
            distance=min(distance / 2.7, 1.0) if distance is not None else None,
            self_hp=player.hp_fraction,
            opponent_hp=opponent.hp_fraction,
            powered_up=player.hp == 0 and player.overdrive_hp > 0,
            hit_confirmed=hit_confirmed,
            self_hit_confirmed=self_hit_confirmed,
            support_ready=support_timer is not None and support_timer <= 0,
            support_on_cooldown=support_timer is not None and support_timer > 0,
            # The ready icon can stay lit during an animation that ignores
            # the shoulder press. Use the verified idle state for this policy.
            support_locked=support_timer is not None and player.action_id != 2,
            opponent_approaching=opponent_approaching,
            incoming_threat="attack" if now < self.guard_until else "none",
        )
        self.previous = battle
        if self.learner is not None:
            self.learner.observe(observation, now)
        if self.teacher_style is not None and character == "accelerator":
            action = self.policy.choose(observation, now, battle=battle, slot=self.slot)
        else:
            action = self.policy.choose(observation, now)
        if self.learner is not None:
            action = self.learner.decide(observation, character, PSP_FIGHTERS.get(opponent.character), action, now)
        if self.neural is not None:
            action = self.neural.pick(battle, observation, action, self.slot, now)
        self.send(action)
        return action

    def send(self, action: InputAction):
        if action is self.action:
            return
        previous_buttons = set(self.action.buttons) if self.action else set()
        next_buttons = set(action.buttons)
        if previous_buttons != next_buttons:
            self.client.set_buttons(
                {button: button in next_buttons for button in previous_buttons | next_buttons}
            )
        target = (action.analog_x, action.analog_y)
        if target != self.analog:
            self.client.set_analog(*target)
            self.analog = target
        self.action = action


class SurvivalScreen:
    """Keep one battle active through brief cuts in the timer HUD."""

    def __init__(self):
        self._battle_frames = 0
        self._last_battle_frame = -math.inf
        self._active = False

    def update(self, screen, now):
        if screen == "battle":
            self._battle_frames += 1
            self._last_battle_frame = now
            self._active = self._active or self._battle_frames >= 2
        elif screen in {"unknown", None}:
            self._battle_frames = 0
            self._active = self._active and now - self._last_battle_frame <= 0.85
        else:
            self._battle_frames = 0
            self._active = False
        if self._active:
            return "battle"
        return "unknown" if screen == "battle" else screen


class TrainingSpeedCheck:
    """Keep a boost only while the active fight is measured ahead of real time."""

    def __init__(self, percent):
        self.min_rate = max(1.05, percent / 100 * 0.75)
        self.bad_windows = 0
        self.reset()

    def reset(self):
        self.start = None
        self.last_us = None
        self.steps = self.long_gaps = 0

    def observe(self, wall, guest_us):
        if self.start is None or guest_us < self.last_us:
            self.start = (wall, guest_us)
            self.last_us = guest_us
            return True
        self.steps += 1
        self.long_gaps += guest_us - self.last_us > 180_000
        self.last_us = guest_us
        elapsed = wall - self.start[0]
        if elapsed < 4:
            return True
        rate = (guest_us - self.start[1]) / (elapsed * 1_000_000)
        delayed = self.long_gaps * 5 > self.steps
        self.bad_windows = self.bad_windows + 1 if rate < self.min_rate or delayed else 0
        self.reset()
        return self.bad_windows < 2


class SurvivalNeuralRound:
    """Confirm Survival results before training on the collected decisions."""

    def __init__(self, neural, slot, *, hard_loss_drill=False, report_reward_metrics=False):
        self.neural = neural
        self.slot = slot
        self.hard_loss_drill = hard_loss_drill
        self.report_reward_metrics = report_reward_metrics
        self.completed = None
        self.reset()

    def reset(self):
        self.last = None
        self.first = None
        self.fight_start_guest_us = None
        self.last_battle_guest_us = None
        self.knockout_guest_us = None
        self.native_knockout_guest_us = None
        self.support_ids = [None, None]
        self.attack_presses = 0
        self.defense_presses = 0
        self.guard_presses = 0
        self.ukemi_presses = 0
        self.assist_presses = 0
        self.assist_presses_cooling = 0
        self.assist_cooldown_starts = 0
        self.assist_cooldown = None
        self.adapter_switches_at_start = None
        self.buttons = set()

    def note_input(self, action, battle=None):
        buttons = set(action.buttons) if action is not None else set()
        if self.last is not None:
            pressed = buttons - self.buttons
            self.attack_presses += not ATTACK_BUTTONS.isdisjoint(pressed)
            self.defense_presses += "cross" in pressed
            if buttons == {"cross"} and buttons != self.buttons:
                if action.name in {"ukemi", "accel_ukemi"}:
                    self.ukemi_presses += 1
                else:
                    self.guard_presses += 1
            if battle is not None and battle.active:
                cooldown = battle.fighters[self.slot].assist_cooldown
                if cooldown is not None and self.assist_cooldown is not None:
                    self.assist_cooldown_starts += self.assist_cooldown <= 0 < cooldown
                self.assist_cooldown = cooldown
                if pressed.intersection(("ltrigger", "rtrigger")):
                    self.assist_presses += 1
                    self.assist_presses_cooling += cooldown is not None and cooldown > 0
        self.buttons = buttons

    def summarize(self, won, final, update, total_score, guest_kill_us=None):
        ours, opponent = self.slot, 1 - self.slot
        start_us, start_them = self.first.fighters[ours], self.first.fighters[opponent]
        end_us, end_them = final.fighters[ours], final.fighters[opponent]
        dealt = (start_them.hp - end_them.hp) / start_them.max_hp
        taken = (start_us.hp - end_us.hp) / start_us.max_hp
        report = {
            "stage": final.stage + 1, "won": won,
            "opponent": PSP_FIGHTERS.get(end_them.character, str(end_them.character)),
            "self_id": start_us.character, "self_support_id": self.support_ids[ours],
            "opponent_id": start_them.character, "opponent_support_id": self.support_ids[opponent],
            "starting_hp": start_us.hp, "starting_overdrive": start_us.overdrive_hp,
            "max_hp": start_us.max_hp,
            "self_hp": end_us.hp, "self_overdrive": end_us.overdrive_hp,
            "opponent_hp": end_them.hp, "opponent_overdrive": end_them.overdrive_hp,
            "damage_dealt": round(dealt, 5), "damage_taken": round(taken, 5),
            "net_health": round(dealt - taken, 5),
            "attack_presses": self.attack_presses, "defense_presses": self.defense_presses,
            "guard_presses": self.guard_presses, "ukemi_presses": self.ukemi_presses,
            "assist_presses": self.assist_presses, "assist_presses_cooling": self.assist_presses_cooling,
            "assist_cooldown_starts": self.assist_cooldown_starts,
            "aggression": getattr(self.neural, "aggression", 0.0),
            "model_generation": getattr(self.neural, "updates", None),
            "decisions": update.samples if update is not None else 0,
            "combo_max": update.combo_max if update is not None else None,
            "carry_bonus": update.carry_bonus if update is not None else None,
            "total_score": total_score,
        }
        if self.adapter_switches_at_start is not None:
            report["decision_adapter_switches"] = self.neural.decision_adapter_switches - self.adapter_switches_at_start
        if self.hard_loss_drill:
            report["self_final_max_hp"] = end_us.max_hp
            report["opponent_final_max_hp"] = end_them.max_hp
            report["guest_kill_us"] = guest_kill_us
        if update is not None and (self.report_reward_metrics or getattr(update, "terminal_speed_bonus", 0.0)):
            report["training_shaping"] = {
                name: value for name, value in asdict(update).items()
                if name not in {"samples", "loss", "seconds", "updates", "combo_max", "combo_bonus", "carry_bonus"}
            }
        print("Round summary: " + json.dumps(report, separators=(",", ":")), flush=True)
        return report

    def _observe_knockout(self, battle, guest_us):
        if self.fight_start_guest_us is None or guest_us is None:
            return
        if guest_us < self.last_battle_guest_us:
            self.fight_start_guest_us = self.knockout_guest_us = self.native_knockout_guest_us = None
            return
        self.last_battle_guest_us = guest_us
        if battle is None or battle.stage != self.last.stage:
            return
        opponent_slot = 1 - self.slot
        own, opponent = battle.fighters[self.slot], battle.fighters[opponent_slot]
        prior = self.last.fighters[opponent_slot]
        if opponent.character != self.first.fighters[opponent_slot].character:
            self.fight_start_guest_us = self.knockout_guest_us = self.native_knockout_guest_us = None
            return
        if opponent.hp == 0 and opponent.overdrive_hp == 0:
            if self.knockout_guest_us is None:
                self.knockout_guest_us = guest_us
        else:
            self.knockout_guest_us = None
        if not battle.active or battle.survival_phase != 7:
            return
        if own.native_knockout or not opponent.native_knockout:
            self.native_knockout_guest_us = None
        elif self.last.active and self.last.survival_phase == 7 and not prior.native_knockout:
            self.native_knockout_guest_us = guest_us

    def step(self, battle, screen, *, read_score=None, read_support=None, guest_us=None, time_trial_bonus=None):
        self.completed = None
        current = battle if battle is not None and battle.survival else None
        finished = False
        if self.last is not None:
            stage = self.last.stage
            self._observe_knockout(current, guest_us)
            if current is not None and current.stage == stage:
                self.last = current
            advanced = current is not None and current.stage == stage + 1
            native_result = (
                current is not None and current.stage == stage
                and current.survival_phase == 0x1C and current.survival_winner in (0, 1)
            )
            visual_result = screen in {"results", "ranking", "retry"} and (
                current is None or current.survival_phase is None
            )
            if advanced or native_result or visual_result:
                final = self.last
                winner = final.survival_winner
                if winner is None:
                    winner = final.knockout_winner
                won = True if advanced else (winner == self.slot if winner is not None else None)
                if self.hard_loss_drill and not (advanced or native_result):
                    won = None
                elif won is None and stage < 29:
                    won = False
                guest_kill_us = None
                knockout_at = self.knockout_guest_us
                if self.native_knockout_guest_us is not None and (
                    knockout_at is None or self.native_knockout_guest_us < knockout_at
                ):
                    knockout_at = self.native_knockout_guest_us
                if (
                    won is True and (advanced or native_result)
                    and self.fight_start_guest_us is not None and knockout_at is not None
                    and knockout_at > self.fight_start_guest_us
                ):
                    guest_kill_us = knockout_at - self.fight_start_guest_us
                speed_bonus = (
                    time_trial_bonus(stage + 1, guest_kill_us)
                    if time_trial_bonus is not None and guest_kill_us is not None else 0.0
                )
                if speed_bonus:
                    update = self.neural.finish_round(won, final, terminal_speed_bonus=speed_bonus)
                else:
                    update = self.neural.finish_round(won, final)
                result = {True: "WIN", False: "LOSS", None: "UNKNOWN"}[won]
                print(f"Survival fight {stage + 1}: {result}", flush=True)
                total_score = None
                if native_result and read_score is not None:
                    try:
                        total_score = read_score(final)
                    except PPSSPPError as exc:
                        print(f"Survival score unavailable: {exc}", flush=True)
                report = self.summarize(won, final, update, total_score, guest_kill_us)
                source = "stage_advanced" if advanced else "survival_result" if native_result else "visual_result"
                self.completed = {**report, "source": source, "native_start": self.first.survival_phase == 7}
                if update is not None and update.loss is None:
                    print(f"Collected {update.samples} decisions for generation {update.updates}", flush=True)
                elif update is not None:
                    print(
                        f"Neural update {update.updates}: {update.samples} decisions, "
                        f"loss {update.loss:.4f}, {update.seconds:.4f} s including save, "
                        f"combo max {update.combo_max}, combo bonus {update.combo_bonus:.3f}",
                        flush=True,
                    )
                self.reset()
                finished = True
            elif screen in {"main", "challenge", "attacker", "partner", "ideal", "confirm"} or (
                current is not None and current.stage != stage
            ):
                self.neural.abort_round()
                self.reset()
        if current is not None and current.active:
            if self.first is None:
                self.first = current
                if getattr(self.neural, "decision_adapter", None) is not None:
                    self.adapter_switches_at_start = self.neural.decision_adapter_switches
                if self.hard_loss_drill and current.survival_phase == 7 and guest_us is not None:
                    own, opponent = current.fighters[self.slot], current.fighters[1 - self.slot]
                    if not (own.native_knockout or opponent.native_knockout) and (opponent.hp > 0 or opponent.overdrive_hp > 0):
                        self.fight_start_guest_us = self.last_battle_guest_us = guest_us
            if read_support is not None:
                for slot, prior in enumerate(self.support_ids):
                    if prior is not None:
                        continue
                    try:
                        support = read_support(slot)
                    except PPSSPPError:
                        continue
                    if type(support) is int and 0 <= support < 18:
                        self.support_ids[slot] = support
            self.last = current
        return finished


class FrozenSurvivalRun:
    """Record one fresh, sequential Survival attempt with native evidence."""

    def __init__(self, output, *, checkpoint_hash, generation, options, emulator):
        self.output = output
        self.run_id = secrets.token_hex(8)
        speed = getattr(options, "speed", None)
        self.metadata = {
            "checkpoint_sha256": checkpoint_hash, "model_generation": generation,
            "seed": options.seed, "speed_percent": 100 if speed is None else speed,
            "aggression": options.aggression, "teacher_style": options.teacher_style,
            "evaluation_temperature": getattr(options, "evaluation_temperature", None),
            "roster_source": "native_menu",
            "emulator_pid": emulator.get("pid"), "emulator_version": emulator.get("version"),
        }
        if getattr(options, "native_assist", False):
            self.metadata["native_assist"] = True
        self.wins = 0
        self.first_us = None
        self.last_us = None
        self.last_score = None
        self.status = "incomplete"
        self.reason = "stopped_before_a_confirmed_result"
        self.wall_start = time.monotonic()
        self._write("survival_run_started", **self.metadata)

    def _write(self, event, **fields):
        payload = {"event": event, "run_id": self.run_id, "at": time.time(), **fields}
        print(json.dumps(payload, separators=(",", ":")), file=self.output, flush=True)

    def clock(self, guest_us, active):
        if self.first_us is None:
            if not active:
                return True
            self.first_us = guest_us
        if self.last_us is not None and guest_us + 2 < self.last_us:
            self.status, self.reason = "unverified", "guest_clock_rewound"
            return False
        self.last_us = guest_us
        return True

    def stage(self, result):
        self._write("survival_stage_result", **result)
        stage = result["stage"]
        source = result["source"]
        if result["model_generation"] != self.metadata["model_generation"]:
            self.status, self.reason = "unverified", "policy_generation_changed"
            return False
        if stage != self.wins + 1 or not result["native_start"] or source == "visual_result":
            self.status, self.reason = "unverified", "missing_sequential_native_evidence"
            return False
        if source == "survival_result":
            self.last_score = result["total_score"]
            if result["won"] is False:
                self.status, self.reason = "loss", "native_result"
                return False
            if stage == 30 and result["won"] is True:
                self.wins = 30
                self.status, self.reason = "clear", "native_final_win"
                return False
        elif source == "stage_advanced" and stage < 30 and result["won"] is True:
            self.wins += 1
            return True
        self.status, self.reason = "unverified", "unexpected_native_result"
        return False

    def finish(self):
        result = {
            **self.metadata, "status": self.status, "reason": self.reason,
            "stages_won": self.wins, "total_score": self.last_score,
            "wall_seconds": round(time.monotonic() - self.wall_start, 3),
            "game_seconds": 0 if self.first_us is None else round((self.last_us - self.first_us) / 1_000_000, 3),
        }
        self._write("survival_run_finished", **result)
        print("Survival run: " + json.dumps(result, separators=(",", ":")), flush=True)


def _options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("play", "train", "inspect"))
    parser.add_argument("--port", type=int, default=49801)
    parser.add_argument("--slot", type=int, choices=(1, 2), default=1, help="Local player seat")
    parser.add_argument("--character", help="Override the character read from battle telemetry")
    parser.add_argument("--seconds", type=float, default=0, help="Stop after this duration (0 = until Ctrl+C)")
    parser.add_argument("--log", type=Path, help="Write battle telemetry and actions to a JSONL file")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", type=Path, help="Load or save learning at this path")
    parser.add_argument("--neural-model", type=Path, help="Train or load a GRU combat checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Neural policy device")
    parser.add_argument("--temperature", type=float, default=1.0, help="Neural training exploration temperature")
    parser.add_argument("--aggression", type=float, default=0.0, help="Accelerator attack preference from 0 to 1")
    parser.add_argument("--aggression-file", type=Path, help="Read an aggression JSON setting between training fights")
    parser.add_argument("--rollout-dir", type=Path, help="Send confirmed batches to a shared PPO learner")
    parser.add_argument("--online-data", type=Path, help="Record each CVN match in a separate dataset directory")
    parser.add_argument("--cvn-restart-after", type=int, default=0, metavar="SECONDS",
                        help="Restart a launched CVN client after this long without lobby or match activity (0 disables)")
    parser.add_argument("--teacher-style", choices=TEACHER_STYLES,
                        help="Use an Accelerator stock-input policy as the PPO baseline")
    parser.add_argument("--native-assist", action="store_true",
                        help="Expose the native support cooldown to the offline policy")
    parser.add_argument("--freeze-policy", action="store_true",
                        help="Evaluate a fixed Survival policy without optimizer updates")
    parser.add_argument("--evaluation-temperature", type=float,
                        help="Sample actions of a frozen policy with the supplied seed")
    parser.add_argument("--speed", type=int, help="Offline Survival speed percentage. 0 runs unthrottled.")
    parser.add_argument("--adaptive-speed", action="store_true",
                        help="Return boosted offline training to 100 percent if combat timing degrades")
    parser.add_argument("--run-report", type=Path, help="Append native evidence for one fresh frozen 30-fight attempt")
    parser.add_argument("--loss-opener-dir", type=Path, help="Archive the verified setup of one frozen native loss")
    parser.add_argument("--replay-trials", action="store_true", help="Keep a Survival update only if it improves in a same-start replay")
    parser.add_argument("--learn-after-match", action="store_true", help="Update once after each completed online match")
    parser.add_argument("--navigate", action="store_true", help="Navigate the game menu on this instance")
    parser.add_argument("--launch", action="store_true", help="Start an isolated bot emulator")
    parser.add_argument("--graphics-backend", choices=("DIRECT3D11", "VULKAN"),
                        help="Graphics backend for a launched emulator (default DIRECT3D11)")
    parser.add_argument("--evaluation-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--start-state", type=Path, help="Load a local Survival opener on a newly launched emulator")
    parser.add_argument("--repeat-start-state", action="store_true",
                        help="Reload the Survival opener after each native training result")
    parser.add_argument("--retry-losses", action="store_true",
                        help="Save each native opening and retry confirmed losses after local training")
    parser.add_argument("--hard-loss-drill-dir", type=Path,
                        help="Archive severe defeats and drill the exact opener through five wins and a time trial")
    parser.add_argument("--whiff-penalty", type=float, default=0.0)
    parser.add_argument("--quake-repeat-penalty", type=float, default=0.0)
    parser.add_argument("--defense-bonus", type=float, default=0.0)
    parser.add_argument("--guard-bonus", type=float, help="Override the defense bonus for confirmed guards")
    parser.add_argument("--failed-guard-penalty", type=float, default=0.0, help="Penalty for a failed guard")
    parser.add_argument("--damage-taken-penalty", type=float, default=0.0,
                        help="Additional fraction of the existing incoming damage penalty")
    parser.add_argument("--guard-exploration-bias", type=float,
                        help="Increase sampling of guard in existing defensive windows during local PPO")
    parser.add_argument("--blocked-attack-penalty", type=float, default=0.0)
    parser.add_argument("--tempo-reward", action="store_true")
    parser.add_argument("--bank-openers", type=Path, help="Save genuine stage 8+ openers before starting a training fight")
    parser.add_argument("--compact-window", action="store_true", help="Use a small window for a launched worker")
    parser.add_argument("--local-versus", action="store_true", help="Also start a separate human client")
    parser.add_argument("--iso", type=Path, default=PACKAGE_DIR / "game.iso")
    parser.add_argument("--exe", type=Path, default=PROJECT_DIR / ".runtime" / "IndexPSP-Loopback.exe")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--server", default="localhost")
    parser.add_argument("--host", action="store_true", help="Run the built-in Ad Hoc server")
    parser.add_argument("--nickname", default="IndexAI")
    return parser.parse_args()


def _read_aggression(path, previous):
    if path is None:
        return previous
    try:
        value = json.loads(path.read_text(encoding="utf-8"))["aggression"]
        if type(value) not in (float, int) or not 0.0 <= value <= 1.0:
            raise ValueError("aggression must be between 0 and 1")
        return float(value)
    except FileNotFoundError:
        return previous
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print(f"Aggression setting ignored: {exc}", flush=True)
        return previous


def _connect(port, process):
    if process is None:
        client = PPSSPPClient(port, timeout=1.0)
        try:
            return client, client.version()
        except PPSSPPError:
            client.close()
            raise
    deadline = time.monotonic() + 35
    while process.poll() is None:
        client = None
        try:
            client = PPSSPPClient(port, timeout=1.2)
            emulator = client.version()
            if emulator.get("pid") != process.pid:
                client.close()
                break
            client.timeout = 0.6
            return client, emulator
        except PPSSPPError:
            if client is not None:
                client.close()
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.2)
    if process.poll() is None:
        raise PPSSPPError("Debugger port belongs to a different process")
    raise PPSSPPError(f"PPSSPP exited with code {process.returncode} before connecting")


def _press_survival_button(client, button, frames):
    try:
        client.press(button, frames)
    except PPSSPPError as exc:
        if str(exc) != "Timed out waiting for input.buttons.press":
            raise
        # A pulse can reach the guest before its VBlank acknowledgment times out.
        # Release it and let the next screen sample determine the next input.
        client.set_buttons({button: False})
        print(f"Survival input acknowledgment timed out; released {button}", flush=True)


def _wait_window(pid):
    import win32gui
    import win32process

    def find(hwnd, windows):
        if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd):
            if win32process.GetWindowThreadProcessId(hwnd)[1] == pid:
                if win32gui.GetClassName(hwnd) in {"IndexPSPWnd", "PPSSPPWnd", "PPSSPPWindow"}:
                    windows.append(hwnd)

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        windows = []
        win32gui.EnumWindows(find, windows)
        if windows:
            return windows[0]
        time.sleep(0.2)
    raise PPSSPPError(f"No visible PPSSPP window for PID {pid}")


def _cleanup(process):
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=8)


def _prepare_local_human(process, port):
    """Enter the lobby in the launcher's second instance and hand off control."""
    from capture import WindowCapture
    from network import NetworkNavigator
    import win32con
    import win32gui

    try:
        client, _ = _connect(port, process)
        hwnd = _wait_window(process.pid)
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        navigator = NetworkNavigator()
        with client, WindowCapture(hwnd) as capture:
            deadline = time.monotonic() + 155
            while process.poll() is None and time.monotonic() < deadline:
                frame = capture.grab(timeout=0.3)
                if frame is None:
                    continue
                action = navigator.step(frame.bgr)
                if navigator.state == "lobby":
                    win32gui.SetWindowText(hwnd, "魔禁 PSP · 真人窗口")
                    print("真人窗口已进入大厅，可以邀请 IndexAI。", flush=True)
                    return
                if action is not None and action.state in {"autosave", "boot_movie", "title", "main", "main_vs_human"}:
                    client.press(action.button, action.frames)
        print("真人窗口可从主菜单的 vs HUMAN 手动进入大厅。", flush=True)
    except (OSError, ValueError, PPSSPPError, RuntimeError) as exc:
        print(f"真人窗口的大厅预备失败：{exc}", flush=True)


def _existing_local_human(exe: Path, profile: Path) -> int | None:
    import psutil

    config = os.path.normcase(f"--config={profile.resolve() / 'ppsspp.ini'}")
    for process in psutil.process_iter(("name", "cmdline")):
        if (process.info["name"] or "").casefold() != exe.name.casefold():
            continue
        if any(os.path.normcase(argument) == config for argument in process.info["cmdline"] or ()):
            return process.pid
    return None


def _check_accelerated_capacity():
    import psutil

    samples = []
    for _ in range(3):
        cpu = psutil.cpu_percent(interval=0.5)
        ram = psutil.virtual_memory().percent
        command = [
            "nvidia-smi", "--query-gpu=memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            output = subprocess.check_output(command, text=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
            total, free, gpu = (float(value) for value in output.splitlines()[0].split(","))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            raise PPSSPPError(f"Cannot measure GPU capacity for the accelerated launch: {exc}") from exc
        samples.append((cpu, ram, 100 * (total - free) / total, gpu))
    load = {
        key: round(sum(values) / len(values), 1)
        for key, values in zip(("cpu", "ram", "vram", "gpu"), zip(*samples))
    }
    print(f"Accelerated launch capacity: {json.dumps(load)}", flush=True)
    if max(load.values()) >= 80.0:
        raise PPSSPPError("Accelerated launch deferred: sampled host load reached 80%")


class _CVNRestart(Exception):
    """The CVN client must relaunch after owned resources have closed."""


def run(options, *, stop_at=None):
    if not math.isfinite(options.seconds) or options.seconds < 0:
        raise ValueError("--seconds must be finite and nonnegative")
    if stop_at is None:
        stop_at = time.monotonic() + options.seconds if options.seconds else math.inf
    speed = getattr(options, "speed", None)
    adaptive_speed = getattr(options, "adaptive_speed", False)
    run_report = getattr(options, "run_report", None)
    loss_opener_dir = getattr(options, "loss_opener_dir", None)
    evaluation_pid = getattr(options, "evaluation_pid", None)
    repeat_start_state = getattr(options, "repeat_start_state", False)
    retry_losses = getattr(options, "retry_losses", False)
    hard_loss_drill_dir = getattr(options, "hard_loss_drill_dir", None)
    reward_options = {
        name: amount
        for name in (
            "whiff_penalty", "quake_repeat_penalty", "defense_bonus", "blocked_attack_penalty",
            "failed_guard_penalty", "damage_taken_penalty",
        )
        if (amount := getattr(options, name, 0.0))
    }
    for name in ("guard_bonus", "guard_exploration_bias"):
        amount = getattr(options, name, None)
        if amount is not None:
            reward_options[name] = amount
    bank_openers = getattr(options, "bank_openers", None)
    online_data = getattr(options, "online_data", None)
    cvn_restart_after = getattr(options, "cvn_restart_after", 0)
    evaluation_temperature = getattr(options, "evaluation_temperature", None)
    guest_clock = speed is not None or run_report is not None or retry_losses
    controller = None
    observed = False
    if options.local_versus:
        options.launch = True
        options.host = True
        options.server = "localhost"
        if options.mode != "play":
            raise ValueError("--local-versus requires play mode")
    if options.host and options.mode != "play":
        raise ValueError("--host requires play mode")
    graphics_backend = getattr(options, "graphics_backend", None)
    if graphics_backend is not None and not options.launch:
        raise ValueError("--graphics-backend requires --launch")
    if cvn_restart_after < 0:
        raise ValueError("--cvn-restart-after must be nonnegative")
    if cvn_restart_after and (
        options.mode != "play" or not options.launch or options.host
        or options.server.lower().rstrip(".") != CVN_PLAY_SERVER
    ):
        raise ValueError("--cvn-restart-after requires launching an owned client for CVN-Play")
    if evaluation_pid is not None and (
        evaluation_pid <= 0 or options.launch or run_report is None or not options.freeze_policy
    ):
        raise ValueError("An attached evaluation requires a frozen native run report")
    if retry_losses and (
        options.mode != "train" or not options.launch or options.slot != 1
        or options.neural_model is None or not options.neural_model.is_file()
        or options.start_state is not None or options.freeze_policy or options.replay_trials
        or options.rollout_dir is not None or run_report is not None
    ):
        raise ValueError("--retry-losses requires a fresh local neural training instance and its own checkpoint")
    if hard_loss_drill_dir is not None and not retry_losses:
        raise ValueError("--hard-loss-drill-dir requires --retry-losses")
    for name, amount in reward_options.items():
        if name in {"damage_taken_penalty", "guard_exploration_bias"}:
            if not math.isfinite(amount) or amount < 0.0:
                raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")
        elif not 0.0 <= amount <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and between 0 and 1")
    if getattr(options, "tempo_reward", False):
        reward_options["tempo_reward"] = True
    if reward_options and (
        options.mode != "train" or options.neural_model is None or options.freeze_policy or options.replay_trials
        or options.rollout_dir is not None or run_report is not None
    ):
        raise ValueError("Training reward adjustments require an independent offline neural trainer")
    if repeat_start_state and (
        options.mode != "train" or not options.launch or options.start_state is None or options.neural_model is None
        or options.freeze_policy or options.replay_trials or run_report is not None
    ):
        raise ValueError(
            "--repeat-start-state requires train --launch --start-state --neural-model "
            "without --freeze-policy, --replay-trials or --run-report"
        )
    if options.start_state is not None:
        if options.mode != "train" or not options.launch:
            raise ValueError("--start-state requires train mode and --launch")
        options.start_state = options.start_state.resolve(strict=True)
        if options.start_state.suffix.lower() != ".ppst" or not options.start_state.is_file():
            raise ValueError("Expected a PPSSPP opener snapshot")
    if options.learn_after_match:
        if options.mode != "play":
            raise ValueError("--learn-after-match requires play mode")
        options.navigate = True
    neural = None
    neural_round = None
    trial = None
    if options.replay_trials and (options.mode != "train" or options.neural_model is None):
        raise ValueError("--replay-trials requires train mode and --neural-model")
    if options.aggression and options.neural_model is None:
        raise ValueError("--aggression requires --neural-model")
    if options.aggression_file is not None and (
        options.mode != "train" or options.neural_model is None or options.replay_trials
    ):
        raise ValueError("--aggression-file requires direct neural training")
    if options.rollout_dir is not None and (
        options.mode != "train" or options.neural_model is None or options.replay_trials
    ):
        raise ValueError("--rollout-dir requires direct neural training")
    if options.teacher_style is not None and (
        options.mode not in {"train", "play"} or options.neural_model is None or options.replay_trials
    ):
        raise ValueError("--teacher-style requires a direct neural policy")
    native_assist = getattr(options, "native_assist", False)
    if native_assist and (options.mode != "train" or options.neural_model is None or options.replay_trials):
        raise ValueError("--native-assist requires an offline direct neural policy")
    if online_data is not None and (
        options.mode != "play" or options.neural_model is None
        or options.server.lower().rstrip(".") != CVN_PLAY_SERVER
    ):
        raise ValueError("--online-data requires neural play on CVN-Play")
    if options.freeze_policy and (
        options.mode != "train" or options.neural_model is None or not options.neural_model.is_file()
        or options.replay_trials or options.rollout_dir is not None or options.aggression_file is not None
    ):
        raise ValueError("--freeze-policy requires an existing Survival model and fixed settings")
    if evaluation_temperature is not None and not (
        options.freeze_policy or (options.mode == "play" and options.neural_model is not None)
    ):
        raise ValueError("--evaluation-temperature requires frozen evaluation or neural play")
    if speed is not None and (options.mode != "train" or not (options.launch or evaluation_pid is not None)):
        raise ValueError("--speed requires a launched offline training or evaluation emulator")
    if bank_openers is not None and (
        options.mode != "train" or not options.launch or options.freeze_policy or options.replay_trials
    ):
        raise ValueError("--bank-openers requires a launched offline training instance")
    if bank_openers is not None:
        bank_openers = bank_openers.resolve()
    if speed is not None and speed != 0 and not 2 <= speed <= 10000:
        raise ValueError("--speed must be 0 or a percentage from 2 to 10000")
    if adaptive_speed and (speed is None or speed <= 100 or options.freeze_policy or options.replay_trials):
        raise ValueError("--adaptive-speed requires boosted unfrozen training")
    if loss_opener_dir is not None and run_report is None:
        raise ValueError("--loss-opener-dir requires a native frozen --run-report")
    if loss_opener_dir is not None:
        loss_opener_dir = loss_opener_dir.resolve()
        if loss_opener_dir.exists():
            raise ValueError("--loss-opener-dir must be a new directory")
    if run_report is not None:
        if (
            not options.freeze_policy or not (options.launch or evaluation_pid is not None)
            or options.start_state is not None or options.slot != 1
        ):
            raise ValueError("--run-report requires a fresh frozen evaluation and the default player slot")
        run_report = run_report.resolve()
        if any(path is not None and run_report == path.resolve() for path in (options.neural_model, options.log)):
            raise ValueError("Use a separate output path for --run-report")
        if options.seed is None:
            options.seed = secrets.randbits(63)
    if guest_clock:
        _check_accelerated_capacity()
    if (guest_clock and evaluation_pid is None) or ((online_data is not None or cvn_restart_after) and options.launch):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", options.port))
    options.aggression = _read_aggression(options.aggression_file, options.aggression)
    checkpoint_hash = None
    if options.neural_model is not None:
        if options.mode == "inspect" or options.model is not None or options.learn_after_match:
            raise ValueError("--neural-model requires train or play without the contextual model flags")
        if options.replay_trials:
            from policy_trial import PolicyTrial

            trial = PolicyTrial(
                options.neural_model, device=options.device, seed=options.seed,
                temperature=options.temperature, aggression=options.aggression,
            )
            neural = trial
        else:
            from neural_policy import NeuralPolicy

            with ExitStack() as loading:
                model_path = options.neural_model
                if run_report is not None:
                    checkpoint = model_path.read_bytes()
                    checkpoint_hash = hashlib.sha256(checkpoint).hexdigest()
                    directory = loading.enter_context(tempfile.TemporaryDirectory(prefix="index-frozen-model-"))
                    model_path = Path(directory) / "checkpoint.pt"
                    model_path.write_bytes(checkpoint)
                neural = NeuralPolicy(
                    model_path, training=options.mode == "train" and not options.freeze_policy,
                    device=options.device,
                    seed=options.seed, temperature=options.temperature, partner="tsuchimikado",
                    aggression=options.aggression, evaluation_temperature=evaluation_temperature,
                    rollout_dir=options.rollout_dir,
                    approach_defense=options.teacher_style == "zoning_approach",
                    **reward_options,
                )
            if run_report is not None and not neural.updates:
                raise ValueError("--run-report requires a trained frozen checkpoint")
        options.navigate = True
        print(f"Neural policy device: {neural.device}; checkpoint: {options.neural_model}", flush=True)
        print(f"Accelerator aggression: {neural.aggression:g}", flush=True)
        if reward_options:
            print("Training reward adjustments: " + json.dumps(reward_options), flush=True)
        if options.teacher_style is not None:
            print(f"Accelerator baseline: {options.teacher_style}", flush=True)
        if options.mode == "train":
            neural_round = SurvivalNeuralRound(
                neural, options.slot - 1, hard_loss_drill=hard_loss_drill_dir is not None,
                report_reward_metrics=bool(reward_options),
            )
            if neural.training:
                print(f"Training temperature: {options.temperature:g}", flush=True)
            else:
                print(f"Frozen Survival generation: {neural.updates}", flush=True)
    with ExitStack() as resources:
        online_recording = None
        if online_data is not None:
            from online_dataset import OnlineDataset

            online_recording = resources.enter_context(OnlineDataset(online_data))
        if trial is not None:
            resources.callback(trial.close)
        opener_state = options.start_state
        if repeat_start_state:
            directory = resources.enter_context(tempfile.TemporaryDirectory(
                prefix="repeat-opener-", dir=PROJECT_DIR / ".runtime",
            ))
            opener_state = Path(directory) / options.start_state.name
            shutil.copyfile(options.start_state, opener_state)
        bot = None
        if options.launch:
            if options.mode == "inspect":
                raise ValueError("--launch requires play or train mode")
            if options.host:
                with socket.socket() as probe:
                    probe.settimeout(0.3)
                    if probe.connect_ex(("127.0.0.1", 27312)) == 0:
                        raise PPSSPPError("Ad Hoc port 27312 is in use; join that server or close that server first")
            profile = options.profile
            if profile is None and guest_clock:
                directory = resources.enter_context(tempfile.TemporaryDirectory(
                    prefix="frozen-profile-", dir=PROJECT_DIR / ".runtime",
                ))
                profile = Path(directory)
            if profile is None:
                profile = PROJECT_DIR / "data" / ("training" if options.mode == "train" else "bot")
            bot = launch(
                options.exe, options.iso, profile,
                nickname=options.nickname, adhoc_server=options.server,
                host=options.host, debugger_port=options.port, network=options.mode == "play",
                graphics_backend=graphics_backend or "DIRECT3D11",
                debugger_input_only=options.local_versus,
                window_size=(480, 300) if options.compact_window else (
                    (960, 570) if neural is not None else None
                ),
            )
            resources.callback(_cleanup, bot)
            options.navigate = True
        log = resources.enter_context(options.log.open("a", encoding="utf-8", buffering=1)) if options.log else None
        report_file = None
        if run_report is not None:
            run_report.parent.mkdir(parents=True, exist_ok=True)
            report_file = resources.enter_context(run_report.open("a", encoding="utf-8", buffering=1))
        client, emulator = _connect(options.port, bot)
        with client, ExitStack() as connected:
            if evaluation_pid is not None and emulator.get("pid") != evaluation_pid:
                raise PPSSPPError("The native evaluation emulator changed before attaching")
            if trial is not None:
                connected.callback(trial.close)
            if options.local_versus:
                human_exe = PROJECT_DIR / ".runtime" / "IndexPSP-Loopback.exe"
                human_profile = PROJECT_DIR / "data" / "human"
                human_pid = _existing_local_human(human_exe, human_profile)
                if human_pid is None:
                    with socket.socket() as probe:
                        probe.bind(("127.0.0.1", 0))
                        human_port = probe.getsockname()[1]
                    human = launch(human_exe, options.iso, human_profile, nickname="LocalPlayer",
                                   debugger_port=human_port, sound=True, detached=True)
                    Thread(target=_prepare_local_human, args=(human, human_port), daemon=True).start()
                    print(f"正在准备真人窗口（PID {human.pid}）。", flush=True)
                else:
                    print(f"继续使用已打开的真人窗口（PID {human_pid}）。", flush=True)
            reader = GameStateReader(client)
            preceding_run = None
            if evaluation_pid is not None:
                preceding_run = reader.sample(native_survival=True)
                if preceding_run is not None and (
                    not preceding_run.survival or preceding_run.survival_phase != 0x1C
                    or preceding_run.survival_winner is None
                ):
                    raise PPSSPPError("An attached frozen attempt must begin before any fight or at native results")
            retry = None
            if retry_losses:
                from encounter_bank import SurvivalRetry

                directory = resources.enter_context(tempfile.TemporaryDirectory(
                    prefix="retry-", dir=PROJECT_DIR / ".runtime",
                ))
                retry = resources.enter_context(SurvivalRetry(
                    reader, options.port, emulator["pid"], Path(directory), neural, hard_loss_drill_dir=hard_loss_drill_dir,
                ))
                print(f"Training loss snapshots: {directory}", flush=True)
            print(f"PPSSPP PID {emulator.get('pid')}, local player {options.slot}", flush=True)
            if options.start_state is not None or (retry is not None and retry.drill is not None):
                deadline = time.monotonic() + 20.0
                while (client.status().get("game") or {}).get("id") != DISC_ID:
                    if time.monotonic() >= deadline:
                        raise PPSSPPError(f"PSP game {DISC_ID} did not boot before loading the snapshot")
                    time.sleep(0.2)
            if options.start_state is not None:
                client.request("game.state.load", path=str(opener_state), wait=True, _timeout=20.0)
                print(f"Loaded Survival opener {options.start_state.name}", flush=True)
            learner = None
            if options.learn_after_match:
                model = (options.model or NETPLAY_MODEL_PATH).resolve()
                if model == MODEL_PATH.resolve():
                    raise ValueError("Use a separate model path for online learning")
                learner = SurvivalLearner(model, mode="netplay", seed=options.seed, epsilon=0.0)
            elif neural is None and (
                options.mode == "train" or options.model is not None or (options.mode == "play" and MODEL_PATH.exists())
            ):
                learner = SurvivalLearner(
                    options.model or MODEL_PATH,
                    mode="survival" if options.mode == "train" else "play",
                    seed=options.seed,
                )
            if options.mode != "inspect":
                controller = FighterController(
                    client, slot=options.slot - 1, forced_character=options.character,
                    seed=0 if trial is not None and options.seed is None else options.seed,
                    learner=learner, neural=neural, teacher_style=options.teacher_style,
                    native_assist=native_assist,
                )
            navigator = None
            capture = None
            if options.navigate or options.mode == "train":
                from capture import WindowCapture
                import win32gui

                hwnd = _wait_window(emulator["pid"])
                if evaluation_pid is not None or options.local_versus:
                    import win32con

                    if win32gui.IsIconic(hwnd):
                        style = win32con.SW_RESTORE if options.local_versus else win32con.SW_SHOWNOACTIVATE
                        win32gui.ShowWindow(hwnd, style)
                if bot is not None:
                    label = "生存训练" if options.mode == "train" else options.nickname
                    win32gui.SetWindowText(hwnd, f"魔禁 PSP · {label}")
                    if options.compact_window and win32gui.IsIconic(hwnd):
                        import win32con

                        win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
                capture = resources.enter_context(WindowCapture(hwnd))
            if options.mode == "train":
                from navigation import classify_menu
                survival_screen = SurvivalScreen()
            if options.navigate:
                if options.mode == "train":
                    from navigation import SurvivalNavigator

                    navigator = SurvivalNavigator(
                        auto_retry=(run_report is None or evaluation_pid is not None) and not repeat_start_state,
                        rotate_team=True, fixed_team=neural is not None,
                    )
                    if preceding_run is not None:
                        navigator.team.ready = True
                elif options.mode == "play":
                    from network import NetworkNavigator

                    navigator = NetworkNavigator(fixed_team=neural is not None)
                else:
                    raise ValueError("--navigate requires play or train mode")
            cvn_watchdog = None
            if cvn_restart_after:
                from network import CVNLobbyWatchdog

                cvn_watchdog = CVNLobbyWatchdog(cvn_restart_after, time.monotonic())
                print(f"CVN watchdog armed: {cvn_restart_after}s without lobby or match activity", flush=True)
            last_menu = None
            match_started = False
            next_reload_at = 0.0
            team_verified = False
            team_pending_since = None
            frames_after = -math.inf
            next_native_opener = -math.inf
            next_window_check = -math.inf
            last_bank_check = None
            challenge_menu_delay = 0.5 + (options.seed % 451) / 100 if report_file is not None else None
            challenge_menu_until = None
            speed_applied = speed is None
            speed_check = TrainingSpeedCheck(speed) if adaptive_speed else None
            evidence = None
            loss_openers = None
            online_winner = None
            if report_file is not None:
                evidence = FrozenSurvivalRun(
                    report_file, checkpoint_hash=checkpoint_hash, generation=neural.updates,
                    options=options, emulator=emulator,
                )
            if loss_opener_dir is not None:
                from encounter_bank import NativeLossOpeners, Target

                scratch = connected.enter_context(tempfile.TemporaryDirectory(
                    prefix="native-openers-", dir=run_report.parent,
                ))
                loss_openers = NativeLossOpeners(
                    reader, Target(options.port, emulator["pid"]), Path(scratch), loss_opener_dir,
                    evidence.run_id, checkpoint_hash,
                )

            def record_frozen_stage(result):
                if evidence is None:
                    return True
                keep_running = evidence.stage(result)
                if loss_openers is not None:
                    loss_openers.finish(result, verified_loss=evidence.status == "loss")
                return keep_running

            def reset_restored_view():
                nonlocal survival_screen, navigator, team_verified, frames_after, observed, last_menu, next_native_opener
                nonlocal last_bank_check, team_pending_since
                controller.clear()
                controller.policy = None
                survival_screen = SurvivalScreen()
                navigator = SurvivalNavigator(auto_retry=not repeat_start_state, rotate_team=True, fixed_team=True)
                navigator.team.ready = team_verified
                team_verified = observed = False
                team_pending_since = None
                neural_round.reset()
                last_menu = None
                frames_after = time.perf_counter()
                next_native_opener = -math.inf
                last_bank_check = None

            def refresh_trial_view():
                if trial is None or not trial.consume_restore():
                    return False
                reset_restored_view()
                return True

            def refresh_aggression():
                value = _read_aggression(options.aggression_file, neural.aggression)
                if value != neural.aggression:
                    neural.aggression = value
                    controller.policy = None
                    print(f"Accelerator aggression: {value:g}", flush=True)

            time_trial_bonus = retry.time_trial_bonus if hard_loss_drill_dir is not None else None
            try:
                if retry is not None:
                    retry.resume_pending()
                while time.monotonic() < stop_at:
                    frame = None
                    offline_screen = None
                    screen = None
                    cvn_screen = None
                    native = reader.sample(native_survival=True) if guest_clock else None
                    if loss_openers is not None:
                        loss_openers.prepare(native)
                    if retry is not None and native is not None and not native.active:
                        retry.prepare(native)
                    if options.mode == "train" and (native is None or not native.active):
                        frame = capture.grab(timeout=0.08)
                        if frame is None and time.monotonic() >= next_window_check:
                            next_window_check = time.monotonic() + 2.0
                            if win32gui.IsIconic(hwnd):
                                import win32con

                                win32gui.ShowWindow(hwnd, win32con.SW_SHOWNOACTIVATE)
                                print("Restored minimized Survival window for menu capture", flush=True)
                        if frame is not None and frame.captured_at < frames_after:
                            frame = None
                        screen = str(classify_menu(frame.bgr)) if frame is not None else None
                        offline_screen = survival_screen.update(screen, time.monotonic())
                    battle = native if guest_clock else reader.sample(
                        offline_screen=offline_screen, native_survival=options.mode == "train",
                    )
                    if battle is not None and battle.survival_phase is not None:
                        offline_screen = "battle" if battle.active else screen
                    now = time.monotonic()
                    active = battle is not None and battle.active
                    if options.mode == "train":
                        active = active and battle.survival
                    if active and not speed_applied:
                        rate = {"fastForward": True} if speed == 0 else {"fastForward": False, "percent": speed}
                        timing = client.request("game.speed.set", **rate)
                        print(f"Survival emulation limit: {timing['limitFps']} FPS (0 is unlimited)", flush=True)
                        speed_applied = True
                    guest_us = reader.sample_us if guest_clock else None
                    if guest_clock and guest_us is None:
                        guest_us = int(client.request("cpu.status")["us"])
                    if speed_check is not None:
                        if not active:
                            speed_check.reset()
                        elif not speed_check.observe(now, guest_us):
                            timing = client.request("game.speed.set", fastForward=False, percent=100)
                            print(
                                f"Training speed fallback: {timing['limitFps']} FPS after slow or gapped guest timing",
                                flush=True,
                            )
                            speed = 100
                            speed_check = None
                    if evidence is not None and not evidence.clock(guest_us, active):
                        break
                    if neural is not None and active and not team_verified:
                        slot = options.slot - 1
                        team = (battle.fighters[slot].character, reader.support_character(slot))
                        if team != NEURAL_TEAM:
                            if team_pending_since is None:
                                team_pending_since = now
                            if now - team_pending_since < 0.4:
                                # Initial battle telemetry may precede the support table.
                                time.sleep(0.01)
                                continue
                            if not options.local_versus:
                                raise ValueError(f"Expected Accelerator and Tsuchimikado, found team IDs {team}")
                            print(f"Local match continuing with actual team IDs {team}; expected {NEURAL_TEAM}", flush=True)
                        else:
                            print("Team verified: Accelerator / Tsuchimikado", flush=True)
                        team_pending_since = None
                        team_verified = True
                        navigator.team.ready = True
                    if options.learn_after_match and active and not match_started:
                        learner.begin_match()
                        match_started = True
                    round_screen = None if repeat_start_state or retry is not None else offline_screen
                    if neural_round is not None and active:
                        first_sample = neural_round.last is None or neural_round.last.stage != battle.stage
                        finished_round = neural_round.step(
                            battle, round_screen, read_score=reader.survival_result_score,
                            read_support=reader.support_character, guest_us=guest_us, time_trial_bonus=time_trial_bonus,
                        )
                        if finished_round:
                            if not record_frozen_stage(neural_round.completed):
                                break
                            refresh_aggression()
                            if retry is not None and retry.finish(neural_round.completed):
                                reset_restored_view()
                                speed_applied = speed is None
                                continue
                        if retry is not None and first_sample:
                            retry.require_prepared(battle)
                        if refresh_trial_view():
                            continue
                        reloaded = False
                        if options.rollout_dir is not None and first_sample:
                            try:
                                reloaded = neural.reload_if_changed()
                                if reloaded:
                                    print(f"Loaded shared policy generation {neural.updates}", flush=True)
                            except (OSError, ValueError) as exc:
                                print(f"Shared checkpoint reload deferred: {exc}", flush=True)
                        now = time.monotonic()
                        if guest_clock and (finished_round or reloaded or (retry is not None and first_sample)):
                            guest_us = int(client.request("cpu.status")["us"])
                            if evidence is not None and not evidence.clock(guest_us, active):
                                break
                    policy_now = now if guest_us is None else guest_us / 1_000_000
                    action = controller.step(battle, policy_now) if controller is not None else None
                    if online_recording is not None and battle is not None and battle.mode == 1:
                        if active:
                            if not observed:
                                online_winner = None
                            if not online_recording.active:
                                recorded = online_recording.begin(
                                    model_generation=neural.updates, model_source=neural.path,
                                    model_sha256=neural.weights_digest(), local_seat=options.slot - 1,
                                )
                                print(f"CVN match recording: {recorded.name}", flush=True)
                            online_recording.sample(battle, action)
                        elif online_recording.active and battle.knockout_winner is not None:
                            online_winner = battle.knockout_winner
                    if neural_round is not None:
                        neural_round.note_input(action, battle)
                    if neural_round is not None and not active:
                        if neural_round.step(
                            battle, round_screen, read_score=reader.survival_result_score,
                            read_support=reader.support_character, guest_us=guest_us, time_trial_bonus=time_trial_bonus,
                        ):
                            if not record_frozen_stage(neural_round.completed):
                                break
                            refresh_aggression()
                            if retry is not None and retry.finish(neural_round.completed):
                                reset_restored_view()
                                speed_applied = speed is None
                                continue
                            if repeat_start_state and neural_round.completed["source"] == "survival_result":
                                controller.clear()
                                client.request("game.state.load", path=str(opener_state), wait=True, _timeout=20.0)
                                neural.abort_round()
                                reset_restored_view()
                                speed_applied = speed is None
                                print(f"Reloaded Survival opener {options.start_state.name}", flush=True)
                                continue
                        if refresh_trial_view():
                            continue
                    if evidence is not None and evidence.first_us is not None and screen in {"ranking", "retry"}:
                        evidence.status, evidence.reason = "unverified", "result_screen_without_native_confirmation"
                        break
                    if active != observed:
                        if active and neural_round is not None:
                            names = [PSP_FIGHTERS.get(fighter.character, fighter.character) for fighter in battle.fighters]
                            print(f"Battle started: Survival {battle.stage + 1}, {names[options.slot - 1]} vs {names[2 - options.slot]}", flush=True)
                        else:
                            print("Battle started" if active else "Battle ended", flush=True)
                        observed = active
                    if (
                        bank_openers is not None and battle is not None and battle.stage >= 7
                        and battle.survival_phase in (4, 5, 6)
                    ):
                        check = (battle.stage, battle.survival_phase, battle.fighters[1].character)
                        if check != last_bank_check:
                            last_bank_check = check
                            from encounter_bank import save_current_opening
                            try:
                                saved_opener = save_current_opening(
                                    reader, options.port, emulator["pid"], bank_openers,
                                )
                                if saved_opener is not None:
                                    print(f"Saved training opener {saved_opener.name}", flush=True)
                            except (OSError, PPSSPPError) as exc:
                                print(f"Opener capture skipped: {exc}", flush=True)
                    if (
                        options.mode == "train" and trial is None
                        and battle is not None and battle.survival_phase == 6
                        and now >= next_native_opener
                    ):
                        next_native_opener = now + 1.0
                        if retry is None or retry.prepare(battle):
                            _press_survival_button(client, "square", 6)
                            continue
                    if navigator is not None and not active:
                        if frame is None and options.mode != "train":
                            frame = capture.grab(timeout=0.065)
                        if frame is not None:
                            if challenge_menu_delay is not None:
                                if challenge_menu_until is None and screen == "challenge":
                                    challenge_menu_until = now + challenge_menu_delay
                                    print(f"Native Challenge menu dwell: {challenge_menu_delay:.2f}s", flush=True)
                                if challenge_menu_until is not None:
                                    if now < challenge_menu_until:
                                        continue
                                    challenge_menu_delay = None
                            if options.mode == "train":
                                command = navigator.step(
                                    frame.bgr, now=time.monotonic(),
                                    leave_wrong_mode=screen == "retry" and not reader.in_survival_mode(),
                                )
                            else:
                                command = navigator.step(frame.bgr, now=time.monotonic())
                                cvn_screen = navigator.state
                            if neural is not None and navigator.state in ("attacker", "partner", "lobby"):
                                team_verified = False
                                team_pending_since = None
                            if navigator.state != last_menu:
                                if str(navigator.state) in ("lobby", "network_result") or options.mode == "train" or options.local_versus:
                                    print(f"Screen: {navigator.state}", flush=True)
                                last_menu = navigator.state
                            if online_recording is not None and online_recording.active:
                                if navigator.state == "network_result":
                                    won = online_winner == options.slot - 1 if online_winner is not None else None
                                    online_recording.finish(won=won, complete=True, reason="result_screen")
                                elif navigator.state == "lobby":
                                    online_recording.finish(won=None, complete=False, reason="returned_to_lobby")
                            if neural is not None and not neural.training and not options.freeze_policy and (
                                navigator.state in {"lobby", "network_result"}
                            ) and now >= next_reload_at:
                                next_reload_at = now + 2.0
                                try:
                                    if neural.reload_if_changed():
                                        print(f"Loaded updated neural checkpoint generation {neural.updates}", flush=True)
                                except (OSError, ValueError) as exc:
                                    print(f"Neural checkpoint reload deferred: {exc}", flush=True)
                            if options.learn_after_match and match_started:
                                if navigator.state == "lobby" or (command is not None and command.state in {
                                    "invite_accept", "invite_decline", "attacker", "partner", "ideal", "stage",
                                }):
                                    learner.abort_match()
                                    match_started = False
                                    print("Match left without a result", flush=True)
                                elif command is not None and command.state == "network_result":
                                    started = time.perf_counter()
                                    try:
                                        samples = learner.finish_match()
                                    except OSError as exc:
                                        print(f"Model save failed; retrying at the result screen: {exc}", flush=True)
                                        continue
                                    elapsed = time.perf_counter() - started
                                    match_started = False
                                    print(f"Match update: {samples} samples, {elapsed:.4f} s including save", flush=True)
                            if command is not None:
                                if retry is not None and (
                                    command.state == "opener"
                                    or retry.path is not None and command.state in {"results", "ranking", "retry"}
                                ):
                                    continue
                                if trial is not None and command.state == "opener":
                                    if battle is None:
                                        continue
                                    prepared = trial.begin_match(client, battle, options.slot - 1)
                                    if refresh_trial_view() or not prepared:
                                        continue
                                if options.mode == "train":
                                    _press_survival_button(client, command.button, command.frames)
                                else:
                                    client.press(command.button, command.frames)
                    if cvn_watchdog is not None:
                        phase = battle.control[0] if battle is not None and battle.mode == 1 and battle.control else None
                        if cvn_watchdog.expired(time.monotonic(), screen=cvn_screen, online_phase=phase):
                            raise _CVNRestart(
                                f"{cvn_restart_after}s without lobby or match activity "
                                f"(last fresh screen: {cvn_watchdog.last_screen or 'none'})"
                            )
                    if log is not None or options.mode == "inspect":
                        record = {"at": now, "battle": asdict(battle) if battle else None}
                        if guest_us is not None:
                            record["guest_time_us"] = guest_us
                        if action is not None:
                            record["action"] = action.name
                            record["buttons"] = action.buttons
                        print(json.dumps(record, separators=(",", ":")), file=log, flush=True)
                    time.sleep(0.006)
            except KeyboardInterrupt:
                print("Stopped", flush=True)
            finally:
                if controller is not None:
                    try:
                        controller.clear()
                    except PPSSPPError:
                        pass
                if options.learn_after_match and learner is not None:
                    learner.abort_match()
                elif learner is not None and learner.training:
                    learner.save()
                    print(f"Saved training totals: {learner.stats}", flush=True)
                if neural is not None and trial is None:
                    neural.abort_round()
                if evidence is not None:
                    evidence.finish()


def _run_with_recovery(options):
    stop_at = time.monotonic() + options.seconds if options.seconds else math.inf
    while True:
        try:
            run(options, stop_at=stop_at)
            return
        except _CVNRestart as exc:
            if time.monotonic() + 2 >= stop_at:
                return
            print(f"CVN watchdog: {exc}; restarting the CVN client", flush=True)
            time.sleep(2)


if __name__ == "__main__":
    try:
        _run_with_recovery(_options())
    except KeyboardInterrupt:
        print("Stopped", flush=True)
    except (OSError, ValueError, PPSSPPError) as exc:
        raise SystemExit(str(exc)) from exc
