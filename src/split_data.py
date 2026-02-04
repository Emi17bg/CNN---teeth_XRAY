from pathlib import Path
import random
import csv

TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED = 42 # Semilla fija para reproducibilidad (mezcla siempre igual, resultados comparables)

def list_images(folder: Path): # Devuelve lista de paths de imágenes en la carpeta (recursivo)
    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in valid_ext
    ]

def split_list(items, train_ratio, val_ratio): #separa las imagenes con los valores que ponemos arriba 
    n = len(items)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train = items[:n_train]
    val   = items[n_train:n_train + n_val]
    test  = items[n_train + n_val:]

    return train, val, test

def main():
    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"

    impacted_dir = raw_dir / "impacted" 
    not_impacted_dir = raw_dir / "not_impacted" 

    if not impacted_dir.exists() or not not_impacted_dir.exists():
        raise FileNotFoundError("No se encontraron las carpetas impacted / not_impacted")

    # Listar imágenes
    impacted_imgs = list_images(impacted_dir)
    not_impacted_imgs = list_images(not_impacted_dir)

    if len(impacted_imgs) == 0 or len(not_impacted_imgs) == 0:
        raise ValueError("Una de las clases no tiene imágenes")

    # Mezclar con seed fija
    random.seed(SEED)
    random.shuffle(impacted_imgs) #mezcla las imagenes de forma aleatoria repetible
    random.shuffle(not_impacted_imgs)

    # Split por clase
    imp_train, imp_val, imp_test = split_list(
        impacted_imgs, TRAIN_RATIO, VAL_RATIO
    )
    no_train, no_val, no_test = split_list(
        not_impacted_imgs, TRAIN_RATIO, VAL_RATIO
    )

    rows = []

    def add_rows(paths, label, split_name): #agrega las filas al csv
        for p in paths:
            rel_path = p.relative_to(project_root).as_posix()
            rows.append([rel_path, label, split_name])

    add_rows(imp_train, 1, "train")
    add_rows(imp_val,   1, "val")
    add_rows(imp_test,  1, "test")

    add_rows(no_train, 0, "train")
    add_rows(no_val,   0, "val")
    add_rows(no_test,  0, "test")

    random.shuffle(rows)

    # Guardar CSV
    out_dir = project_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / "splits.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "split"])
        writer.writerows(rows)

    print("Split generado correctamente")
    print(f"Impacted: {len(impacted_imgs)} imágenes")
    print(f"Not impacted: {len(not_impacted_imgs)} imágenes")
    print(f"Archivo guardado en: {out_csv}")

if __name__ == "__main__":
    main()
