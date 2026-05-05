import torch.nn as nn

class BetterLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=16, dropout=0.2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.classifier(last)
        return logits
    

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=16):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.fc(last)
        return logits
    
class TinyProjectedLSTM(nn.Module):
    def __init__(self, input_size, proj_size=8, hidden_size=8, dropout=0.5):
        super().__init__()

        self.feature_projector = nn.Sequential(
            nn.Linear(input_size, proj_size),
            nn.ReLU(),
            nn.LayerNorm(proj_size),
            nn.Dropout(dropout)
        )

        self.lstm = nn.LSTM(
            input_size=proj_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        x = self.feature_projector(x)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.classifier(last)
