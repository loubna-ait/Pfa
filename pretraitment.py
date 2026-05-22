import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tf_keras.preprocessing.image import ImageDataGenerator

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_PATH = "."
IMG_SIZE     = 224
BATCH_SIZE   = 32

# ── 2. PREPROCESSING ──────────────────────────────────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))  # instance réutilisable

def crop_brain(img: np.ndarray, pad: int = 10) -> np.ndarray:
    _, thresh = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return img[
        max(0, y - pad) : min(img.shape[0], y + h + pad),
        max(0, x - pad) : min(img.shape[1], x + w + pad),
    ]

def full_preprocess(img: np.ndarray) -> np.ndarray:
    img = np.array(img, dtype=np.uint8).squeeze()          # (H,W,1) → (H,W)
    if img.ndim == 3:                                       # fallback RGB
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = crop_brain(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = _clahe.apply(img)
    return (img.astype(np.float32) / 255.0)[..., np.newaxis]  # (H,W,1)

if __name__ == "__main__":
    # ── 1. EXPLORATION ────────────────────────────────────────────────────────────
    classes = sorted(os.listdir(os.path.join(DATASET_PATH, "Training")))
    print("Classes :", classes)
    for c in classes:
        print(f"  {c} : {len(os.listdir(os.path.join(DATASET_PATH, 'Training', c)))} images")

    # ── 3. TEST VISUEL ────────────────────────────────────────────────────────────
    sample_path = os.path.join(
        DATASET_PATH, "Training", classes[0],
        sorted(os.listdir(os.path.join(DATASET_PATH, "Training", classes[0])))[0],
    )
    original = cv2.imread(sample_path)
    processed = full_preprocess(original).squeeze()

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1); plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB)); plt.title("Original");  plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(processed, cmap="gray");                    plt.title("Prétraité"); plt.axis("off")
    plt.tight_layout(); plt.show()
    print(f"Shape : {processed.shape} | Min : {processed.min():.4f} | Max : {processed.max():.4f}")

    # ── 4. GÉNÉRATEURS ────────────────────────────────────────────────────────────
    _flow_args = dict(
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    train_datagen = ImageDataGenerator(
        preprocessing_function=full_preprocess,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.15,
    )
    test_datagen = ImageDataGenerator(preprocessing_function=full_preprocess)

    train_gen = train_datagen.flow_from_directory(os.path.join(DATASET_PATH, "Training"), subset="training",   seed=42, **_flow_args)
    val_gen   = train_datagen.flow_from_directory(os.path.join(DATASET_PATH, "Training"), subset="validation", seed=42, shuffle=False, **_flow_args)
    test_gen  = test_datagen.flow_from_directory(os.path.join(DATASET_PATH, "Testing"),  shuffle=False, **_flow_args)

    print(f"\nTrain : {train_gen.samples} | Val : {val_gen.samples} | Test : {test_gen.samples}")
    print(f"Classes : {train_gen.class_indices}")

    # ── 5. VÉRIFICATION ───────────────────────────────────────────────────────────
    print("\n" + "─"*45)

    checks = [
        (os.path.exists(os.path.join(DATASET_PATH, "Training")), "Dossier Training"),
        (os.path.exists(os.path.join(DATASET_PATH, "Testing")),  "Dossier Testing"),
        (len(classes) > 0,                                        f"{len(classes)} classes détectées"),
        (processed.shape == (IMG_SIZE, IMG_SIZE),                 f"Shape preprocessing {processed.shape}"),
        (processed.max() <= 1.0,                                  f"Range pixels [{processed.min():.2f}, {processed.max():.2f}]"),
        (train_gen.samples > 0,                                   f"Train non vide ({train_gen.samples})"),
        (val_gen.samples   > 0,                                   f"Val non vide ({val_gen.samples})"),
        (test_gen.samples  > 0,                                   f"Test non vide ({test_gen.samples})"),
    ]

    x_batch, y_batch = next(train_gen)
    checks += [
        (x_batch.shape == (BATCH_SIZE, IMG_SIZE, IMG_SIZE, 1), f"Batch images {x_batch.shape}"),
        (y_batch.shape == (BATCH_SIZE, len(classes)),          f"Batch labels {y_batch.shape}"),
        (x_batch.max() <= 1.0,                                 f"Range batch [{x_batch.min():.3f}, {x_batch.max():.3f}]"),
    ]

    all_ok = True
    for ok, msg in checks:
        print(f"{'✅' if ok else '❌'} {msg}")
        if not ok:
            all_ok = False

    print("─"*45)
    print("Ok" if all_ok else "Corrige")