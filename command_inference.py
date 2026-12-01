import random
from pathlib import Path
import command_file
import torch
from command_cnn import CNNNetwork
from command_train import AUDIO_DIR, ANNOTATIONS_FILE, SAMPLE_RATE, NUM_SAMPLES
import torchaudio
from command_dataset import CommandVoiceDataset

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

if __name__ == "__main__":
    #load back the model
    cnn = CNNNetwork()
    state_dict = torch.load("cnn.pth", map_location="cpu")
    cnn.load_state_dict(state_dict)
    
    #load CVD dataset
    if torch.cuda.is_available():
            device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"using {device}")
    cnn.to(device)
        
    mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=SAMPLE_RATE,
                n_fft=1024,
                hop_length=512,
                n_mels=64
            )
        
    # cvd = CommandVoiceDataset(ANNOTATIONS_FILE, 
    #                             AUDIO_DIR, 
    #                             mel_spectrogram, 
    #                             SAMPLE_RATE,
    #                             NUM_SAMPLES,
    #                             device)
    
    input_tensor = command_file.command_file("data_command/cat/0ac15fe9_nohash_0.wav")()
    # output = predictSingle(cnn,input_tensor,class_mapping)
    outputs = cnn(input_tensor)
    outputIndex = outputs[0].argmax(0)
    output = class_mapping[outputIndex]
    print(f"guessed {output}")
    
    # testing_list = Path(AUDIO_DIR, "testing_list.txt")
    # test_paths = set(testing_list.read_text().splitlines())
    # test_indices = [
    #     index
    #     for index, (subfolder, file_name) in enumerate(
    #         zip(cvd.annotations["subfolder"], cvd.annotations["file_name"])
    #     )
    #     if Path(subfolder, file_name).as_posix() in test_paths
    # ]
    # if len(test_indices) < 4:
    #     raise ValueError(f"Expected at least 4 test samples, found {len(test_indices)}")

    # testNum = 10000
    # correctNum=0
    
    # for index in random.sample(test_indices, k=testNum):
    #     input, target = cvd[index]
    #     input = input.unsqueeze(0)
    #     predicted, expected = predict(cnn, input, target, class_mapping)
    #     if predicted == expected:
    #         correctNum+=1
    #     # print(f"predicted: '{predicted}', expected: '{expected}'")
    # print(f"There were {correctNum} correct inferences of {testNum}")