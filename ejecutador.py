print("arrancó ejecutador")

from src.dataset import DentalXrayDataset

ds = DentalXrayDataset(csv_path="data/processed/splits.csv", split="train")
print("Cantidad:", len(ds))

x, y = ds[0]
print("Shape:", x.shape)
print("Label:", y)

from src.dataloaders import create_loaders

train_loader, val_loader, test_loader = create_loaders(batch_size=16)

xb, yb = next(iter(train_loader))
print("Batch X:", xb.shape)  # esperado: [16, 1, 224, 224]
print("Batch y:", yb.shape)  # esperado: [16]
print("Finalizó ejecutador")
