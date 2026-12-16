"""Shared ffmpeg format and phase-safe mono conversion for speech recognition."""

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 2
FRAME_BYTES = CHANNELS * 4  # interleaved float32
PCM_OUTPUT = ("-vn", "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "-f", "f32le")


def speech_mono(pcm: bytes) -> tuple[np.ndarray, bool]:
    """Mix a short block, falling back to one mic if averaging loses the signal.

    Some rooms encode the same microphone with reversed polarity on the two
    channels. The usual (L+R)/2 then removes almost all speech. Keep a stable
    left channel for similar levels to avoid repeatedly switching polarity.
    """
    frames = np.frombuffer(pcm, dtype="<f4").reshape(-1, CHANNELS)
    left, right = frames.T
    mixed = (left + right) * 0.5
    lp, rp = np.dot(left, left), np.dot(right, right)
    strong, weak = max(lp, rp), min(lp, rp)
    if strong > 0 and (np.dot(mixed, mixed) < 0.2 * strong or weak < 0.0625 * strong):
        return (right if rp > 1.5 * lp else left).copy(), True
    return mixed, False
