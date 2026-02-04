from pathlib import Path
import csv

from PIL import Image #open images
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class DentalXrayDataset(Dataset): #creo mi propio tipo de dataset pero importando el dataset de pytorch
    def __init__(self, csv_path, split, image_size=224): #se ejecuta al crear el objeto
        self.csv_path = Path(csv_path)
        self.split = split
        self.image_size = image_size

        self.samples = self._load_samples()

        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1), #solo un canal
            transforms.Resize((image_size, image_size)), #todas el mismo tamaño
            transforms.ToTensor(), #de imagen a tensor, numeros que pytorch pueda entender
            transforms.Normalize(mean=[0.5], std=[0.5]) #normalizo los valores entre -1 y 1
        ])

    def _load_samples(self):
        samples = []

        with self.csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == self.split:
                    samples.append((row["path"], int(row["label"])))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        img = Image.open(img_path).convert("L")
        img = self.transform(img)

        label = torch.tensor(label, dtype=torch.float32)

        return img, label
