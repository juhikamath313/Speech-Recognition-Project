from executorch.runtime import Runtime
import command_exec_file
import torch
# import RPi.GPIO as GPIO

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
    program = runtime.load_program("cnn_int4.pte")
    method = program.load_method("forward")
    input_tensor = torch.from_numpy(command_exec_file.command_file(filePath)())

    # 3. Execute inference
    outputs = method.execute([input_tensor])
    logits = outputs[0]

    # 4. Post-process logits into probabilities and predicted category
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    confidence, predicted_class = torch.max(probabilities, dim=-1)

    print(f"Predicted Class: {class_mapping[predicted_class.item()]} (Confidence: {confidence.item():.2%})")
    with open("prediction.txt", "w", encoding="utf-8") as file:
        file.write(predicted_class.item())
    

if __name__ == "__main__":
    inference("tests/output.wav")
