from pathlib import Path

import torch
import torchaudio
from torch import nn


class command_file:
    def __init__(
        self,
        audio_path: str | Path,
        transformation: nn.Module | None = None,
        target_sample_rate: int = 16000,
        num_samples: int = 16000,
        device: str | torch.device | None = None,
    ) -> None:
        self.audio_path = self._resolve_audio_path(audio_path)
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.transformation = (
            transformation
            if transformation is not None
            else torchaudio.transforms.MelSpectrogram(
                sample_rate=target_sample_rate,
                n_fft=1024,
                hop_length=512,
                n_mels=64,
            )
        ).to(self.device)

    @staticmethod
    def _resolve_audio_path(audio_path: str | Path) -> Path:
        path = Path(audio_path).expanduser()
        if path.is_dir():
            wav_files = sorted(
                child
                for child in path.iterdir()
                if child.is_file() and child.suffix.lower() == ".wav"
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

    def __call__(self) -> torch.Tensor:
        signal, sample_rate = torchaudio.load(str(self.audio_path))
        signal = signal.to(self.device)
        signal = self._resample_if_necessary(signal, sample_rate)
        signal = self._mix_down_if_necessary(signal)
        signal = self._cut_if_necessary(signal)
        signal = self._right_pad_if_necessary(signal)
        return self.transformation(signal).unsqueeze(0)

    def _right_pad_if_necessary(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.shape[1] < self.num_samples:
            missing_samples = self.num_samples - signal.shape[1]
            signal = torch.nn.functional.pad(signal, (0, missing_samples))
        return signal

    def _cut_if_necessary(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.shape[1] > self.num_samples:
            signal = signal[:, : self.num_samples]
        return signal

    def _resample_if_necessary(
        self, signal: torch.Tensor, sample_rate: int
    ) -> torch.Tensor:
        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=self.target_sample_rate,
            ).to(self.device)
            signal = resampler(signal)
        return signal

    @staticmethod
    def _mix_down_if_necessary(signal: torch.Tensor) -> torch.Tensor:
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        return signal
