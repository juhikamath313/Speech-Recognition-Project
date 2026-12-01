import command_file
import torch
from command_cnn import CNNNetwork
import torchaudio
import sounddevice as sd
from scipy.io.wavfile import write


SAMPLE_RATE = 16000  # Sample rate
seconds = 1  # Duration of recording

class_mapping = [
    "<unused>",
    "backward",
    "bed",
    "bird",
    "cat",
    "dog",
    "down",
    "eight",
    "five",
    "follow",
    "forward",
    "four",
    "go",
    "happy",
    "house",
    "learn",
    "left",
    "marvin",
    "nine",
    "no",
    "off",
    "on",
    "one",
    "right",
    "seven",
    "sheila",
    "six",
    "stop",
    "three",
    "tree",
    "two",
    "up",
    "visual",
    "wow",
    "yes",
    "zero",
    "_background_noise_"
]

def predict(model, input, class_mapping):
    model.eval()
    with torch.no_grad():
        predictions = model(input)
        #tensor (1 [number of things being passed in], 10 [number of classes to be selected from])
        predicted_index = predictions[0].argmax(0)
        predicted = class_mapping[predicted_index]
        
    return predicted

def predictSingle(model, input, target, class_mapping):
    model.eval()
    with torch.no_grad():
        predictions = model(input)
        #tensor (1 [number of things being passed in], 10 [number of classes to be selected from])
        predicted_index = predictions[0].argmax(0)
        predicted = class_mapping[predicted_index]
        
        expected = class_mapping[target]
    return predicted, expected



def inference(filePath):
    cnn = CNNNetwork()
    state_dict = torch.load("cnn.pth", map_location="cpu")
    cnn.load_state_dict(state_dict)
    if torch.cuda.is_available():
                device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    cnn.to(device)
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                    sample_rate=SAMPLE_RATE,
                    n_fft=1024,
                    hop_length=512,
                    n_mels=64
                )
    input_tensor = command_file.command_file(filePath)()
    # output = predictSingle(cnn,input_tensor,class_mapping)
    outputs = cnn(input_tensor)
    outputIndex = outputs[0].argmax(0)
    output = class_mapping[outputIndex]
    print(f"guessed {output}")
    return output
    
def liveInference():
    print("recording")
    audio_data = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait()
    print("done!")
    write("output.wav", SAMPLE_RATE, audio_data)
    cnn = CNNNetwork()
    state_dict = torch.load("cnn.pth", map_location="cpu")
    cnn.load_state_dict(state_dict)
    if torch.cuda.is_available():
                device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    cnn.to(device)
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                    sample_rate=SAMPLE_RATE,
                    n_fft=1024,
                    hop_length=512,
                    n_mels=64
                )
    input_tensor = command_file.command_file("output.wav")()
    # output = predictSingle(cnn,input_tensor,class_mapping)
    outputs = cnn(input_tensor)
    outputIndex = outputs[0].argmax(0)
    output = class_mapping[outputIndex]
    print(f"guessed {output}")
    return output

if __name__ == "__main__":
    liveInference()