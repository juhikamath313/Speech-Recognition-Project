from executorch.runtime import Runtime
import command_file
import torchaudio
import torch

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

def inference(filePath):
    # 1. Initialize runtime and load the .pte program
    runtime = Runtime.get()
    program = runtime.load_program("cnn1.pte")
    method = program.load_method("forward")

    # 2. Create or preprocess your input tensor (matching exported shape & dtype)
    # mel_spectrogram = torchaudio.transforms.MelSpectrogram(
     #   sample_rate=SAMPLE_RATE,
     #   n_fft=1024,
     #   hop_length=512,
     #   n_mels=64)
    input_tensor = command_file.command_file(filePath)()

    # 3. Execute inference
    outputs = method.execute([input_tensor])
    logits = outputs[0]

    # 4. Post-process logits into probabilities and predicted category
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    confidence, predicted_class = torch.max(probabilities, dim=-1)

    print(f"Predicted Class: {class_mapping[predicted_class.item()]} (Confidence: {confidence.item():.2%})")

if __name__ == "__main__":
    inference("tests/test3.wav")
