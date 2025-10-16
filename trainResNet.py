import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
from DataLoader import CombinedDrumsDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 6
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.1
CHECKPOINT_DIR = "checkpoints_resnet"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

dataset = CombinedDrumsDataset(
    mdb_audio_dir=r'datasets\MDBDrums-master\MDBDrums-master\MDB Drums\audio\drum_only',
    mdb_annotation_dir=r'datasets\MDBDrums-master\MDBDrums-master\MDB Drums\annotations\class',
    idmt_root=r'datasets\IDMT-SMT-DRUMS-V2'
)
val_len = int(len(dataset) * VAL_SPLIT)
train_len = len(dataset) - val_len
train_set, val_set = random_split(dataset, [train_len, val_len])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

class ResNetDrumClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = models.resnet18(pretrained=True)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone.fc = nn.Sequential(
            nn.Linear(self.backbone.fc.in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

model = ResNetDrumClassifier().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

def train_epoch(model, dataloader):
    model.train()
    total_loss = 0
    for mel, label in tqdm(dataloader, desc="Train", leave=False):
        mel = mel.to(DEVICE)
        label = label.to(DEVICE)

        optimizer.zero_grad()
        output = model(mel)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate(model, dataloader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for mel, label in tqdm(dataloader, desc="Valid", leave=False):
            mel = mel.to(DEVICE)
            label = label.to(DEVICE)
            output = model(mel)
            loss = criterion(output, label)
            total_loss += loss.item()
    return total_loss / len(dataloader)

def train():
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader)
        val_loss = evaluate(model, val_loader)

        print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"resnet_epoch{epoch}_val{val_loss:.4f}.pth")
        torch.save(model.state_dict(), checkpoint_path)
