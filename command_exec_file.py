"""Edge-friendly WAV -> log-free Mel spectrogram preprocessing.

Depends only on numpy + the stdlib (no torch / torchaudio). Output matches
torchaudio.transforms.MelSpectrogram(n_fft=1024, hop_length=512, n_mels=64)
(power=2, HTK mel scale, Hann window, centered reflect padding).
"""
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np

_PCM_SCALE = {1: 128.0, 2: 32768.0, 3: 8388608.0, 4: 2147483648.0}


@lru_cache(maxsize=None)
def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """(n_freqs, n_mels) HTK triangular filterbank, norm=None."""
    n_freqs = n_fft // 2 + 1
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    all_freqs = np.linspace(0, sample_rate // 2, n_freqs)
    f_pts = mel_to_hz(np.linspace(0.0, hz_to_mel(sample_rate / 2.0), n_mels + 2))
    f_diff = np.diff(f_pts)
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return np.maximum(0.0, np.minimum(down, up)).astype(np.float32)


@lru_cache(maxsize=None)
def _hann(n_fft: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)


class command_file:
    def __init__(
        self,
        audio_path: str | Path,
        transformation=None,  # kept for API compatibility; a callable ndarray -> ndarray
        target_sample_rate: int = 16000,
        num_samples: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 512,
        n_mels: int = 64,
        device=None,  # ignored; kept for API compatibility
    ) -> None:
        self.audio_path = self._resolve_audio_path(audio_path)
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.transformation = transformation or self._mel_spectrogram
        # Precompute constants once.
        self._window = _hann(n_fft)
        self._fb = _mel_filterbank(target_sample_rate, n_fft, n_mels)

    @staticmethod
    def _resolve_audio_path(audio_path: str | Path) -> Path:
        path = Path(audio_path).expanduser()
        if path.is_dir():
            wav_files = sorted(
                c for c in path.iterdir() if c.is_file() and c.suffix.lower() == ".wav"
            )
            if len(wav_files) != 1:
                raise ValueError(
                    f"Expected exactly one WAV file in {path}, found {len(wav_files)}"
                )
            path = wav_files[0]
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.suffix.lower() != ".wav":
            raise ValueError(f"Expected a WAV file, got: {path}")
        return path

    def __call__(self) -> np.ndarray:
        """Returns float32 array of shape (1, 1, n_mels, frames)."""
        signal = self._load_mono()
        signal = self._fit_length(signal)
        return self.transformation(signal)[None, None]

    def _load_mono(self) -> np.ndarray:
        """Read only as many frames as needed, downmix, resample -> 1-D float32."""
        with wave.open(str(self.audio_path), "rb") as wf:
            sr, ch, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
            if width not in _PCM_SCALE:
                raise ValueError(f"Unsupported sample width: {width} bytes")
            need = -(-self.num_samples * sr // self.target_sample_rate) + 2
            raw = wf.readframes(need)

        if width == 3:  # 24-bit: sign-extend into int32
            b = np.frombuffer(raw, np.uint8)
            b = b[: len(b) // 3 * 3].reshape(-1, 3)
            data = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int8).astype(np.int32) << 16)
            )
        elif width == 1:  # unsigned 8-bit
            data = np.frombuffer(raw, np.uint8).astype(np.int16) - 128
        else:
            data = np.frombuffer(raw, {2: "<i2", 4: "<i4"}[width])
        data = data[: len(data) // ch * ch].reshape(-1, ch)

        signal = data.mean(axis=1, dtype=np.float32) / np.float32(_PCM_SCALE[width])
        if sr != self.target_sample_rate:
            n_out = int(round(len(signal) * self.target_sample_rate / sr))
            t = np.arange(n_out) * (sr / self.target_sample_rate)
            signal = np.interp(t, np.arange(len(signal)), signal).astype(np.float32)
        return signal

    def _fit_length(self, signal: np.ndarray) -> np.ndarray:
        out = np.zeros(self.num_samples, np.float32)
        n = min(len(signal), self.num_samples)
        out[:n] = signal[:n]
        return out

    def _mel_spectrogram(self, signal: np.ndarray) -> np.ndarray:
        n_fft, hop = self.n_fft, self.hop_length
        padded = np.pad(signal, n_fft // 2, mode="reflect")
        n_frames = 1 + (len(padded) - n_fft) // hop
        # Zero-copy framed view, then one windowed rFFT over all frames.
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, n_fft),
            strides=(padded.strides[0] * hop, padded.strides[0]),
            writeable=False,
        )
        spec = np.fft.rfft(frames * self._window, axis=1)
        power = spec.real**2 + spec.imag**2
        return (power.astype(np.float32) @ self._fb).T.copy()
