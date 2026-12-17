"""EEG-only SLARDA models adapted from the local Slaada checkout."""

import torch
from torch import nn
import torch.nn.functional as F


class EEGEncoder(nn.Module):
    """Three-stage 1-D CNN; output is [batch, features, time]."""

    def __init__(self, input_channels=1, reduced_cnn_size=128):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=25, stride=3, padding=12, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(0.5),
            nn.Conv1d(32, 64, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3, padding=1),
            nn.Dropout(0.5),
            nn.Conv1d(64, reduced_cnn_size, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(reduced_cnn_size),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3, padding=1),
            nn.Dropout(0.5),
        )
        self.temporal_pool = nn.AdaptiveAvgPool1d(22)

    def forward(self, x):
        return self.temporal_pool(self.feature_extractor(x))


class CPC(nn.Module):
    """Contrastive predictive coding objective on latent EEG sequences."""

    def __init__(self, channels=128, hidden_dim=64, prediction_steps=10):
        super().__init__()
        self.prediction_steps = prediction_steps
        self.gru = nn.GRU(channels, hidden_dim, batch_first=True)
        self.predictors = nn.ModuleList(nn.Linear(hidden_dim, channels) for _ in range(prediction_steps))

    def forward(self, features):
        # features: [batch, channels, time]
        sequence = features.transpose(1, 2)
        batch, steps, channels = sequence.shape
        horizon = self.prediction_steps
        if steps <= horizon:
            raise ValueError("CPC needs more latent steps than its prediction horizon")
        start = torch.randint(0, steps - horizon, (1,), device=sequence.device).item()
        context, _ = self.gru(sequence[:, : start + 1])
        context = context[:, -1]
        losses = []
        for offset, predictor in enumerate(self.predictors, start=1):
            candidates = sequence[:, start + offset, :]
            predictions = predictor(context)
            logits = predictions @ candidates.transpose(0, 1)
            targets = torch.arange(batch, device=sequence.device)
            losses.append(F.cross_entropy(logits, targets))
        return torch.stack(losses).mean()


class EEGClassifier(nn.Module):
    def __init__(self, num_classes=5, reduced_cnn_size=128):
        super().__init__()
        self.encoder = EEGEncoder(reduced_cnn_size=reduced_cnn_size)
        self.classifier = nn.Linear(reduced_cnn_size * 22, num_classes)
        self.cpc = CPC(channels=reduced_cnn_size)

    def forward(self, x):
        features = self.encoder(x)
        vector = features.flatten(1)
        logits = self.classifier(vector)
        return logits, (vector, features)


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=512):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        sequence = features.transpose(1, 2)
        outputs, _ = self.gru(sequence)
        return self.output(outputs[:, -1])
