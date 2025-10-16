import torch
import torch.nn as nn
import torch.nn.functional as F

class CRNN(nn.Module):
    def __init__(self, hidden_size=64, num_classes=6):
        super(CRNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)

        self.lstm = nn.LSTM(input_size=1024, hidden_size=hidden_size,
                            batch_first=True, bidirectional=True)

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):

        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.dropout(x)

        _, C2, H2, W2 = x.shape
        x = x.view(B, T, C2, H2, W2)
        x = x.permute(0, 1, 4, 2, 3)
        x = x.reshape(B, T, W2, -1)
        x = x.mean(dim=2)

        out, _ = self.lstm(x)
        return self.fc(out)
