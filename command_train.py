import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from command_dataset import CommandVoiceDataset
from command_cnn import CNNNetwork
import torchaudio
from pathlib import Path

BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = .00001

ANNOTATIONS_FILE = "data_command/annotations.csv"
AUDIO_DIR = "data_command"
SAMPLE_RATE = 16000
NUM_SAMPLES = 16000

def create_data_loader(train_data,batch_size):
    train_dataloader=DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )
    return train_dataloader

def train_one_epoch(model, data_loader, loss_fn, optimiser, device):
    model.train()
    running_loss = 0.0
    sample_count = 0
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        #calculate loss
        predictions = model(inputs)
        loss = loss_fn(predictions,targets)
        
        #backpropagate loss and update weights
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        sample_count += batch_size
    print(f"Loss: {running_loss / sample_count:.6f}")

def train(model,data_loader,loss_fn,optimiser,device,epochs):
    for i in range(epochs):
        print(f"Epoch {i+1}")
        train_one_epoch(model,data_loader,loss_fn,optimiser,device)
        print("----------------------------------")
    print("Training is done!")

if __name__ == "__main__":
    #instantiating our dataset object
    
    if torch.cuda.is_available():
            device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using {device} device")
    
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
    
    excluded_paths = set()
    for partition_file in ("testing_list.txt", "validation_list.txt"):
        excluded_paths.update(
            Path(AUDIO_DIR, partition_file).read_text().splitlines()
        )

    train_indices = [
        index
        for index, (subfolder, file_name) in enumerate(
            zip(cvd.annotations["subfolder"], cvd.annotations["file_name"])
        )
        if Path(subfolder, file_name).as_posix() not in excluded_paths
    ]
    if not train_indices:
        raise ValueError("No training samples remain after excluding test and validation partitions")

    train_dataloader = create_data_loader(Subset(cvd, train_indices), BATCH_SIZE)
    
    #build model
    
    # cnn = CNNNetwork().to(device)
    cnn = CNNNetwork().to(device)
    cnn.load_state_dict(torch.load("cnn.pth", map_location=device))
    # cnn.train()
    
    #instantiate loss function + optimiser
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(cnn.parameters(),lr = LEARNING_RATE)
    
    #train model
    train(cnn, train_dataloader, loss_fn, optimiser, device, EPOCHS)
    
    torch.save(cnn.state_dict(), "cnn.pth")
    
    print(f"Model trained for {EPOCHS} additional epochs and stored at cnn.pth")
    