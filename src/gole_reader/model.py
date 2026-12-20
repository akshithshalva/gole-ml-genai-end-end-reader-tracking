import torch
from torch import nn

class GoleCRNN(nn.Module):
    """Sequence recognizer: one output class per Gole glyph pair, trained with CTC."""
    def __init__(self, num_classes=101, hidden=192):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.rnn = nn.LSTM(192, hidden, num_layers=2, bidirectional=True, dropout=0.15)
        self.head = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        features = self.cnn(x).squeeze(2).permute(2, 0, 1)  # T,B,C
        sequence, _ = self.rnn(features)
        return self.head(sequence).log_softmax(2)

def ctc_greedy_decode(log_probs):
    # Input: T x B x C; blank class is 100.
    best = log_probs.argmax(2).detach().cpu().numpy()
    decoded = []
    for column in best.T:
        result, previous = [], None
        for token in column:
            token = int(token)
            if token != 100 and token != previous:
                result.append(token)
            previous = token
        decoded.append(result)
    return decoded

def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = GoleCRNN()
    state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state)
    return model.to(device).eval()
