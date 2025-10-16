import os
import json
import time
import torch
from torch.utils.data import DataLoader, random_split
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from sklearn.metrics import f1_score
from collections import Counter
from Seq_CRNN import CRNN
from DataLoaderSequence import CombinedDrumsSequenceDataset


def save_model_with_config(model, epoch, config_dict, dir_path="checkpoints"):
    os.makedirs(dir_path, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    base_name = f"crnn_seq_epoch{epoch:02d}_f1_{timestamp}"
    model_path = os.path.join(dir_path, base_name + ".pth")
    config_path = os.path.join(dir_path, base_name + "_config.json")
    torch.save(model.state_dict(), model_path)
    print(f"\U0001F4BE Model salvat: {model_path}")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=4)
    print(f"\U0001F4DD Config salvat: {config_path}")


def check_dataset(dataset):
    print(f"Numar melodii în dataset: {len(dataset)}")
    class_counts = Counter()
    for i, (specs, labels) in enumerate(dataset):
        print(f"Melodia {i}: {specs.shape} spectrograme, {labels.shape} etichete")
        for label in labels:
            class_counts.update(label.nonzero().flatten().tolist())
    print("Distributia claselor:", dict(class_counts))


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CRNN().to(DEVICE)

dataset = CombinedDrumsSequenceDataset(
    mdb_audio_dir=r'datasets\MDBDrums-master\MDBDrums-master\MDB Drums\audio\drum_only',
    mdb_annotation_dir=r'datasets\MDBDrums-master\MDBDrums-master\MDB Drums\annotations\class',
    idmt_root=r'datasets\IDMT-SMT-DRUMS-V2'
)

check_dataset(dataset)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
val_loader = DataLoader(val_set, batch_size=1)

optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
pos_weight = torch.tensor([1.0, 1.0, 1.0, 8.0, 2.0, 10.0], device=DEVICE)
loss_fn = BCEWithLogitsLoss(pos_weight=pos_weight)

nr_epochs = 300
last_epoch = None
last_f1 = None
losses = []
f1_scores = []

for epoch in range(nr_epochs):
    model.train()
    total_loss = 0
    for specs, labels in train_loader:
        specs, labels = specs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out = model(specs)
        loss = loss_fn(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    losses.append(avg_loss)
    print(f"\U0001F9E0 Epoch {epoch + 1} Loss: {avg_loss:.4f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for specs, labels in val_loader:
            specs, labels = specs.to(DEVICE), labels.to(DEVICE)
            probs = torch.sigmoid(model(specs))
            preds = (probs > 0.5).float()
            y_true.append(labels.cpu().reshape(-1, 6))
            y_pred.append(preds.cpu().reshape(-1, 6))

    f1 = f1_score(torch.cat(y_true), torch.cat(y_pred), average='macro')
    f1_scores.append(f1)
    last_f1 = f1
    last_epoch = epoch
    print(f"\U0001F4CA F1 Macro: {f1:.4f}")

config = {
    "batch_size": 1,
    "epochs": nr_epochs,
    "learning_rate": 1e-3,
    "architecture": "CRNN-Sequence",
    "classes": ['KD', 'SD', 'HH', 'TT', 'CY', 'OT']
}

save_model_with_config(model, last_epoch + 1, last_f1, config)
