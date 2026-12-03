"""Convert freshly played game audio to compact, local policy cues."""

import numpy as np
import torch

from fedora_arena_observation import ObservedEntity
from fedora_arena_policy import ArenaKind, ArenaOwner
from fedora_scene_audio import SAMPLE_RATE


WINDOW_SAMPLES = 2048
MAX_WINDOW_AGE = 0.15
_BAND_EDGES_HZ = (0, 86, 172, 344, 560, 861, 1292, 1938, 3015, 4737, 7752, 12059)
_FFT_BINS = np.fft.rfftfreq(WINDOW_SAMPLES, d=1 / SAMPLE_RATE)
_BAND_STARTS = np.searchsorted(_FFT_BINS, _BAND_EDGES_HZ)
_WINDOW = np.hanning(WINDOW_SAMPLES).astype(np.float32)
_ENERGY_SCALE = 2 / (WINDOW_SAMPLES * float(np.square(_WINDOW).sum()))


def audio_entities(pcm: torch.Tensor | None) -> tuple[ObservedEntity, ...]:
    """Encode 46 ms of audible stereo energy. Missing data contributes no tokens."""
    if pcm is None:
        return ()
    if pcm.dtype != torch.int16 or pcm.device.type != "cpu" or pcm.shape != (2, WINDOW_SAMPLES):
        raise ValueError("Expected a local 44.1 kHz stereo PCM window")
    stereo = pcm.numpy().astype(np.float32) * (1 / 32768)
    spectrum = np.abs(np.fft.rfft(stereo * _WINDOW, axis=-1)) ** 2
    spectrum[:, (0, -1)] *= 0.5
    energy = np.add.reduceat(spectrum.mean(axis=0), _BAND_STARTS) * _ENERGY_SCALE
    levels = np.clip(1 + 10 * np.log10(np.maximum(energy, 1e-7)) / 70, 0, 1)
    return tuple(ObservedEntity(ArenaKind.AUDIO_BAND_FIRST + band, ArenaOwner.NEUTRAL, quantity=float(level))
                 for band, level in enumerate(levels))
