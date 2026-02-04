import torch
import torch.nn as nn
from torch.optim import Adam
from src.model import SimpleCNN
from src.dataloaders import create_loaders
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from pathlib import Path



def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        outputs = model(xb)               # logits, shape: [B]
        loss = criterion(outputs, yb)

        loss.backward()
        optimizer.step()

        # Loss promedio (sumamos por cantidad de muestras)
        running_loss += loss.item() * xb.size(0)

        # Accuracy:
        # como outputs son logits, threshold 0 equivale a prob 0.5
        preds = (outputs >= 0).float()    # 1 si logit>=0, sino 0
        correct += (preds == yb).sum().item()
        total += yb.numel()

    avg_loss = running_loss / len(loader.dataset)
    acc = correct / total

    return avg_loss, acc


def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            outputs = model(xb)           # logits, shape: [B]
            loss = criterion(outputs, yb)

            running_loss += loss.item() * xb.size(0)

            preds = (outputs >= 0).float()
            correct += (preds == yb).sum().item()
            total += yb.numel()

    avg_loss = running_loss / len(loader.dataset)
    acc = correct / total

    return avg_loss, acc

def evaluate_with_metrics(model, loader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            outputs = model(xb)                 # logits
            preds = (outputs >= 0).float()      # 0 / 1

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds,
        target_names=["not_impacted", "impacted"],
        digits=4
    )

    return cm, report


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Usando dispositivo:", device)

    train_loader, val_loader, test_loader = create_loaders(batch_size=16)

    model = SimpleCNN().to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)

    epochs = 10

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    ckpt_path = out_dir / "best_model.pt"

    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} || "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1

            torch.save({
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
            }, ckpt_path)

            print(f"Guardado nuevo mejor modelo (epoch {best_epoch}) en: {ckpt_path}")

    print(f"\nMejor epoch por Val Loss: {best_epoch} (Val Loss={best_val_loss:.4f})")

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    print(f"Cargado best_model.pt (epoch {checkpoint['epoch']}) para evaluar en TEST")

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"TEST (best checkpoint) -> Loss: {test_loss:.4f} | Acc: {test_acc:.4f}")

    cm, report = evaluate_with_metrics(model, test_loader, device)
    print("\nConfusion Matrix (TEST, best checkpoint):")
    print(cm)
    print("\nClassification Report (TEST, best checkpoint):")
    print(report)



if __name__ == "__main__":
    main()
