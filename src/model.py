import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 56 -> 28
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                 # 64 * 28 * 28 aplana lo que la red vio
            nn.Linear(64 * 28 * 28, 128), #resume la informacion en 128 valores importantes
            nn.ReLU(), #deja pasar solo las importantes y corta lo negativo
            nn.Dropout(0.3), #apaga al azar 30% de las neuronas para evitar overfitting
            nn.Linear(128, 1)            # salida binaria (logit)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(1)  # [B,1] -> [B]
