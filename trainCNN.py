from CNN import CNN
from DataLoader import CombinedDrumsDataset
from torch.utils.data import DataLoader, random_split
import torch
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from sklearn.metrics import f1_score
import os
import json
import time
import torch

def save_model_with_config(model, epoch, f1_score, config_dict, dir_path="checkpoints"):
    os.makedirs(dir_path, exist_ok=True)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    base_name = f"cnn_epoch{epoch:02d}_f1_{f1_score:.4f}_{timestamp}"
    model_path = os.path.join(dir_path, base_name + ".pth")
    config_path = os.path.join(dir_path, base_name + "_config.json")

    torch.save(model.state_dict(), model_path)
    print(f"Model salvat: {model_path}")

    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=4)
    print(f"Config salvat: {config_path}")


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CNN().to(DEVICE)
dataset = CombinedDrumsDataset(
    mdb_audio_dir=r'datasets\MDBDrums-master\MDBDrums-master\MDB Drums\audio\drum_only',
    mdb_annotation_dir=r'datasets\MDBDrums-master\MDBDrums-master\MDB Drums\annotations\class',
    idmt_root=r'datasets\IDMT-SMT-DRUMS-V2'
)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
val_loader = DataLoader(val_set, batch_size=8)

optimizer = Adam(model.parameters(), lr=1e-3)
pos_weight = torch.tensor([1.0, 1.0, 1.0, 8.0, 2.0, 10.0], device=DEVICE)
loss_fn = BCEWithLogitsLoss(pos_weight=pos_weight)
last_epoch=None
last_f1=None
nr_epochs=50
for epoch in range(nr_epochs):
    model.train()
    total_loss = 0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            probs = torch.sigmoid(model(x))
            preds = (probs > 0.5).float()
            y_true.append(y.cpu())
            y_pred.append(preds.cpu())
    f1 = f1_score(torch.cat(y_true), torch.cat(y_pred), average='macro')
    last_f1=f1
    last_epoch=epoch
    print(f"F1 Macro: {f1:.4f}")

config = {
    "batch_size": 8,
    "epochs": 50,
    "learning_rate": 1e-3,
    "architecture": "SimpleCNN",
    "classes": ['KD', 'SD', 'HH', 'TT', 'CY', 'OT']
}

save_model_with_config(model, last_epoch+1, last_f1, config)
