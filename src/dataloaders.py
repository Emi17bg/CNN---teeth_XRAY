from torch.utils.data import DataLoader
from src.dataset import DentalXrayDataset


def create_loaders(csv_path="data/processed/splits.csv", image_size=224, batch_size=16, num_workers=0):
    train_ds = DentalXrayDataset(csv_path=csv_path, split="train", image_size=image_size)
    val_ds   = DentalXrayDataset(csv_path=csv_path, split="val",   image_size=image_size)
    test_ds  = DentalXrayDataset(csv_path=csv_path, split="test",  image_size=image_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
