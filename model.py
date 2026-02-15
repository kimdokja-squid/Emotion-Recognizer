import torch
import torch.nn as nn
from torch.utils.data import Dataset


class SpeechEmotionTransformer(nn.Module):
    def __init__(self, num_labels=7):
        super().__init__()

        # Temporal modelling block
        encoder_layer = nn.TransformerEncoderLayer(d_model=768, nhead=8, batch_first=True)
        self.temporal_modeller = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.9),
            nn.Linear(256, num_labels)
        )

    def forward(self, x, mask):
        # mask is 1 for data, 0 for padding. Transformer needs True for padding.
        src_key_padding_mask = (mask == 0)

        # Learn temporal patterns
        t_out = self.temporal_modeller(x, src_key_padding_mask=src_key_padding_mask)

        # Masked mean pooling
        mask_expanded = mask.unsqueeze(-1)
        pooled = (t_out * mask_expanded).sum(dim=1) / mask.sum(dim=1, keepdim=True)

        return self.classifier(pooled)


class FeatureDataset(Dataset):
    def __init__(self, path):
        data = torch.load(path)
        self.x, self.m, self.y = data['x'], data['m'], data['y']

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.m[i], self.y[i]
