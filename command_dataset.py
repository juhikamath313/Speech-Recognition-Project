import os
from torch.utils.data import Dataset
import pandas as pd
import torchaudio
import torch

class CommandVoiceDataset(Dataset):
    def __init__(self,
                 annotations_file, 
                 audio_dir, 
                 transformation, 
                 target_sample_rate,
                 num_samples,
                 device):
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.device = device
        self.transformation = transformation.to(self.device)
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples
    
    def __len__(self):
        return len(self.annotations)
    
    
    def __getitem__(self,index):
        audio_sample_path = self._get_audio_sample_path(index)
        label = self._get_audio_sample_label(index)
        signal, sr = torchaudio.load(audio_sample_path)
        signal = signal.to(self.device)
        
        #signal -> (num_channels, samples)
        signal = self._resample_if_necessary(signal,sr)
        signal = self._mix_down_if_necessary(signal)
        signal = self._cut_if_necessary(signal)
        signal = self._right_pad_if_necessary(signal)
        signal = self.transformation(signal)
        return signal, label
    
    def _right_pad_if_necessary(self, signal):
        if signal.shape[1] < self.num_samples:
            num_missing_samples = self.num_samples - signal.shape[1]
            last_dim_padding = (0, num_missing_samples) #last_dim_padding is formatted as (left padding, right padding)
            signal = torch.nn.functional.pad(signal,last_dim_padding)
        return signal
    
    def _cut_if_necessary(self, signal):
        if signal.shape[1] > self.num_samples:
            signal = signal[:, :self.num_samples]
        return signal
    
    def _resample_if_necessary(self,signal,sr):
        if sr != self.target_sample_rate:  
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=self.target_sample_rate
            ).to(self.device)
            signal = resampler(signal)
        return signal

    def _mix_down_if_necessary(self, signal):
        if signal.shape[0] > 1: #.shape returns the tensor, of which the 0th index is numchannels
            signal = torch.mean(signal, dim=0, keepdim=True)
        return signal
        
    def _get_audio_sample_path(self, index):
        fold = self.annotations.iloc[index,1]
        path = os.path.join(self.audio_dir,fold,self.annotations.iloc[index,0])
        return path
    
    
    def _get_audio_sample_label(self,index):
        return self.annotations.iloc[index,2]
    
    
    
    
    
    
if __name__ == "__main__":
    ANNOTATIONS_FILE = "data_command/annotations.csv"
    AUDIO_DIR = "data_command"
    SAMPLE_RATE = 16000
    NUM_SAMPLES = 16000
    
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"using {device}")
    
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=1024,
        hop_length=512,
        n_mels=64
    )
    
    cvd = CommandVoiceDataset(ANNOTATIONS_FILE, 
                              AUDIO_DIR, 
                              mel_spectrogram, 
                              SAMPLE_RATE,
                              NUM_SAMPLES,
                              device)
    
    
    # TEST
    print(f"there are {len(cvd)} samples in the dataset.")
    signal, label = cvd[20]
    print(f"signal: {signal} label: {label}")