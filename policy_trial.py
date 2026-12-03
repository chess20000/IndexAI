"""Evaluate a local Survival update by replaying the same match."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import random
import tempfile
import time

from game_state import BattleState
from neural_policy import NeuralPolicy, NeuralUpdate, _damage, _health
from policy import InputAction, Observation
from ppsspp import PPSSPPClient, PPSSPPError


_DAMAGE_MARGIN = 0.02
_STATE_TIMEOUT = 10.0


@dataclass(frozen=True, slots=True)
class _Score:
    won: bool
    dealt: float
    taken: float

    @property
    def net(self) -> float:
        return self.dealt - self.taken

    def improves(self, original: _Score) -> bool:
        if self.won != original.won:
            return self.won
        return self.net - original.net >= _DAMAGE_MARGIN - 1e-9

    def describe(self) -> str:
        outcome = "win" if self.won else "loss"
        return f"{outcome}, dealt {self.dealt:.3f}, took {self.taken:.3f}, net {self.net:+.3f}"


class PolicyTrial:
    """Train one candidate, replay the bout and restore its original continuation."""

    training = True

    def __init__(
        self, path: str | Path, *, device: str, seed: int | None,
        temperature: float, partner: str = "tsuchimikado", aggression: float = 0.0,
    ):
        self.path = Path(path).resolve()
        self.temperature = temperature
        self.partner = partner
        self.aggression = aggression
        self._random = random.Random(seed)
        # Validate the device and checkpoint before taking ownership of a save.
        reference = NeuralPolicy(
            self.path, training=False, device=device, seed=seed, temperature=temperature, partner=partner,
            aggression=aggression,
        )
        self.device = reference.device
        self._temporary = tempfile.TemporaryDirectory(prefix="index-psp-trial-", delete=False)
        directory = Path(self._temporary.name).resolve()
        self._start = directory / "start.ppst"
        self._continuation = directory / "continuation.ppst"
        self._candidate = directory / "candidate.pt"
        self._client: PPSSPPClient | None = None
        self._restore_pending = False
        self._restored = False
        self._closed = False
        self._reset_trial()

    @staticmethod
    def _identity(battle: BattleState, slot: int) -> tuple[int, int, int, int]:
        return (battle.stage, slot, battle.fighters[slot].character, battle.fighters[1 - slot].character)

    def _reset_trial(self) -> None:
        self._phase = "idle"
        self._round_key: tuple[int, int, int, int] | None = None
        self._start_health: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._round_seed = 0
        self._policy: NeuralPolicy | None = None
        self._champion: bytes | None = None
        self._baseline_score: _Score | None = None
        self._candidate_update: NeuralUpdate | None = None
        self._reset_score()

    def _reset_score(self) -> None:
        self._previous_health = self._start_health
        self._dealt = 0.0
        self._taken = 0.0
        self._active_ticks = 0
        self._invalid_battle = False

    def _champion_bytes(self) -> bytes | None:
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            return None

    def _snapshot(self, operation: str, path: Path) -> None:
        if self._client is None:
            raise RuntimeError("The Survival PPSSPP client is disconnected")
        if operation == "save":
            path.unlink(missing_ok=True)
        else:
            self._client.neutral()
        self._client.request(f"game.state.{operation}", path=str(path), wait=True, _timeout=_STATE_TIMEOUT)
        if operation == "save" and (not path.is_file() or path.stat().st_size == 0):
            raise OSError(f"PPSSPP did not write the Survival snapshot {path}")
        if operation == "load":
            self._restored = True

    def begin_match(self, client: PPSSPPClient, battle: BattleState, slot: int) -> bool:
        """Prepare the identified local opener before its first input."""
        if (
            self._closed or slot not in (0, 1) or not battle.survival
            or battle.control is not None or battle.offline_screen != "opener"
        ):
            return False
        identity = self._identity(battle, slot)
        if self._phase != "idle" and client is not self._client:
            raise PPSSPPError("The PPSSPP client changed during a Survival trial")
        self._client = client
        if self._phase == "await_replay":
            if identity != self._round_key or _health(battle, slot) != self._start_health:
                self._rollback("replay opener did not match the original")
                return False
            try:
                policy = NeuralPolicy(
                    self._candidate, training=False, device=str(self.device), seed=self._round_seed,
                    evaluation_temperature=self.temperature, partner=self.partner, aggression=self.aggression,
                )
                # Use the same sampling stream as the original collecting policy.
                policy._evaluation_rng.manual_seed(self._round_seed)
            except (OSError, RuntimeError, ValueError) as exc:
                self._rollback(f"could not load the candidate: {exc}")
                return False
            self._policy = policy
            self._phase = "replay"
            self._reset_score()
            print(f"TRIAL replay stage {battle.stage + 1}, seed {self._round_seed}", flush=True)
            return True
        if self._phase != "idle":
            return identity == self._round_key

        self._round_key = identity
        self._start_health = _health(battle, slot)
        self._reset_score()
        self._round_seed = self._random.randrange(1 << 63)
        try:
            self._snapshot("save", self._start)
            self._champion = self._champion_bytes()
            if self._champion is None:
                self._candidate.unlink(missing_ok=True)
            else:
                self._candidate.write_bytes(self._champion)
            self._policy = NeuralPolicy(
                self._candidate, training=True, device=str(self.device), seed=self._round_seed,
                temperature=self.temperature, partner=self.partner, aggression=self.aggression,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._rollback(f"could not prepare the original fight: {exc}")
            return False
        self._phase = "original"
        print(f"TRIAL original stage {battle.stage + 1}, seed {self._round_seed}", flush=True)
        return True

    def pick(
        self, battle: BattleState, observation: Observation,
        baseline: InputAction, slot: int, now: float,
    ) -> InputAction:
        if self._policy is None or self._phase not in {"original", "replay"} or not battle.active:
            return baseline
        if not battle.survival or self._identity(battle, slot) != self._round_key:
            self._invalid_battle = True
            return baseline
        self._observe_health(battle, slot)
        self._active_ticks += 1
        return self._policy.pick(battle, observation, baseline, slot, now)

    def _observe_health(self, battle: BattleState, slot: int) -> None:
        current = _health(battle, slot)
        previous = self._previous_health
        if previous is not None:
            self._taken += _damage(previous[0], current[0])
            self._dealt += _damage(previous[1], current[1])
        self._previous_health = current

    def finish_round(self, won: bool | None, final_battle: BattleState | None = None) -> NeuralUpdate | None:
        """Start verification after the original result, or commit the accepted replay."""
        if self._policy is None or self._round_key is None or self._phase not in {"original", "replay"}:
            return None
        slot = self._round_key[1]
        if won is None or self._invalid_battle or self._active_ticks == 0:
            self._rollback("round result or battle identity could not be verified")
            return None
        if (
            final_battle is not None and final_battle.survival
            and self._identity(final_battle, slot) == self._round_key
        ):
            self._observe_health(final_battle, slot)
        score = _Score(won, self._dealt, self._taken)

        if self._phase == "original":
            self._verify_after_original(score, final_battle)
            return None

        original = self._baseline_score
        update = self._candidate_update
        assert original is not None and update is not None
        summary = f"original {original.describe()}; replay {score.describe()}; delta {score.net - original.net:+.3f}"
        self._restore_continuation()
        try:
            if not score.improves(original):
                print(f"TRIAL ROLLBACK {summary}", flush=True)
                return None
            if self._champion_bytes() != self._champion:
                print(f"TRIAL ROLLBACK champion changed during trial; {summary}", flush=True)
                return None
            self._promote()
        except OSError as exc:
            print(f"TRIAL ROLLBACK could not publish candidate: {exc}; {summary}", flush=True)
            return None
        finally:
            self._reset_trial()
        print(f"TRIAL PASS {summary}", flush=True)
        return update

    def _verify_after_original(self, score: _Score, final_battle: BattleState | None) -> None:
        assert self._policy is not None
        try:
            update = self._policy.finish_round(score.won, final_battle)
            if update is None:
                self._rollback("not enough confirmed decisions for a PPO update")
                return
            self._snapshot("save", self._continuation)
            self._restore_pending = True
            self._snapshot("load", self._start)
        except (OSError, RuntimeError, ValueError) as exc:
            self._rollback(f"could not prepare the replay: {exc}")
            return
        self._baseline_score = score
        self._candidate_update = update
        self._policy = None
        self._phase = "await_replay"
        print(
            f"TRIAL candidate {update.updates}, {update.samples} decisions, "
            f"{update.seconds:.3f}s PPO and save, combo max {update.combo_max}, "
            f"bonus {update.combo_bonus:.3f}; original {score.describe()}",
            flush=True,
        )

    def _promote(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp", delete=False,
            ) as output:
                temporary = Path(output.name)
                output.write(self._candidate.read_bytes())
                output.flush()
                os.fsync(output.fileno())
            for attempt in range(3):
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.025 * (attempt + 1))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _restore_continuation(self) -> None:
        if self._restore_pending:
            try:
                self._snapshot("load", self._continuation)
            except (OSError, RuntimeError, ValueError) as exc:
                raise PPSSPPError(
                    f"Could not restore the Survival continuation at {self._continuation}"
                ) from exc
            self._restore_pending = False

    def _rollback(self, reason: str) -> None:
        self.abort_round()
        print(f"TRIAL ROLLBACK {reason}", flush=True)

    def abort_round(self) -> None:
        self._restore_continuation()
        if self._policy is not None:
            self._policy.abort_round()
        self._reset_trial()

    def consume_restore(self) -> bool:
        restored = self._restored
        self._restored = False
        return restored

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.abort_round()
        finally:
            self._closed = True
            if not self._restore_pending:
                self._temporary.cleanup()
