import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ── Keras / TF ────────────────────────────────────────────────────────────────
try:
    from tf_keras.preprocessing.image import ImageDataGenerator
    from tf_keras import layers, Model, Input
    from tf_keras.applications import EfficientNetB0, ResNet50
    from tf_keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
    )
    from tf_keras.optimizers import Adam
    import tf_keras.backend as K
except ImportError:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras import layers, Model, Input
    from tensorflow.keras.applications import EfficientNetB0, ResNet50
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
    )
    from tensorflow.keras.optimizers import Adam
    import tensorflow.keras.backend as K

from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)

# sys.path.append(str(Path(__file__).parent.parent))
# from utils.preprocessing import full_preprocess
from pretraitment import full_preprocess

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_PATH   = "."          # adapter si besoin
IMG_SIZE       = 224
BATCH_SIZE     = 32
EPOCHS_FROZEN  = 10           # phase 1 : tête seulement (backbone gelé)
EPOCHS_FINETUNE= 20           # phase 2 : fine-tuning derniers blocs
LR_FROZEN      = 1e-3
LR_FINETUNE    = 1e-5
NUM_CLASSES    = 4
CLASSES        = ["glioma", "meningioma", "notumor", "pituitary"]
OUTPUT_DIR     = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── GÉNÉRATEURS ───────────────────────────────────────────────────────────────
def make_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=full_preprocess,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.15,
    )
    test_datagen = ImageDataGenerator(preprocessing_function=full_preprocess)

    flow_args = dict(
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, "Training"),
        subset="training", seed=42, **flow_args
    )
    val_gen = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, "Training"),
        subset="validation", seed=42, shuffle=False, **flow_args
    )
    test_gen = test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, "Testing"),
        shuffle=False, **flow_args
    )

    print(f"Train : {train_gen.samples} | Val : {val_gen.samples} | Test : {test_gen.samples}")
    print(f"Classes : {train_gen.class_indices}")
    return train_gen, val_gen, test_gen


# ── CONSTRUCTION DU MODÈLE ────────────────────────────────────────────────────
def build_model(backbone_name: str) -> Model:
    """
    Architecture :
      Input (224,224,1) → répliquer en (224,224,3)
      → Backbone pré-entraîné ImageNet (gelé)
      → GlobalAveragePooling
      → Dense 256 + BatchNorm + Dropout 0.5
      → Dense 128 + BatchNorm + Dropout 0.3
      → Softmax 4 classes
    """
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="input_grayscale")

    # Grayscale → 3 canaux (nécessaire pour ImageNet backbone)
    x = layers.Conv2D(3, (1, 1), padding="same", use_bias=False, name="expand_channels")(inputs)
    x = layers.BatchNormalization()(x)

    # Backbone
    if backbone_name == "efficientnet":
        backbone = EfficientNetB0(
            include_top=False, weights="imagenet",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        model_name = "EfficientNet-B0"
    else:
        backbone = ResNet50(
            include_top=False, weights="imagenet",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        model_name = "ResNet-50"

    backbone.trainable = False   # Phase 1 : backbone gelé
    x = backbone(x, training=False)

    # Tête de classification
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs, outputs, name=model_name)
    model.compile(
        optimizer=Adam(LR_FROZEN),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"\nModèle {model_name} prêt — {model.count_params():,} paramètres")
    return model, backbone


def unfreeze_top_layers(model, backbone, n_layers: int = 20):
    """Dégèle les n dernières couches du backbone pour le fine-tuning."""
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    model.compile(
        optimizer=Adam(LR_FINETUNE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    trainable = sum(1 for l in model.layers if l.trainable)
    print(f"Fine-tuning : {trainable} couches entraînables")


# ── CALLBACKS ─────────────────────────────────────────────────────────────────
def get_callbacks(model_name: str, phase: str):
    name = f"{model_name.lower().replace('-','_')}_{phase}"
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.3, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(
            str(OUTPUT_DIR / f"{name}_best.keras"),
            save_best_only=True, monitor="val_accuracy", verbose=1
        )
    ]
    try:
        import tensorboard
        callbacks.append(TensorBoard(log_dir=str(OUTPUT_DIR / "logs" / name)))
    except (ImportError, Exception):
        print("[INFO] TensorBoard n'est pas installé ou indisponible. Entraînement sans le callback TensorBoard.")
    return callbacks


# ── ENTRAÎNEMENT ──────────────────────────────────────────────────────────────
def train(backbone_name: str, train_gen, val_gen):
    model, backbone = build_model(backbone_name)
    mname = model.name

    print(f"\n{'='*50}")
    print(f"Phase 1 : Entraînement tête — {mname}")
    print(f"{'='*50}")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FROZEN,
        callbacks=get_callbacks(mname, "frozen"),
        verbose=1
    )

    print(f"\n{'='*50}")
    print(f"Phase 2 : Fine-tuning — {mname}")
    print(f"{'='*50}")
    unfreeze_top_layers(model, backbone, n_layers=20)
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_FINETUNE,
        callbacks=get_callbacks(mname, "finetuned"),
        verbose=1
    )

    # Sauvegarder le modèle final
    save_path = str(OUTPUT_DIR / f"{mname.lower().replace('-','_')}_final.keras")
    model.save(save_path)
    print(f"\nModèle sauvegardé : {save_path}")

    return model, history1, history2


# ── ÉVALUATION ────────────────────────────────────────────────────────────────
def evaluate(model, test_gen):
    print("\nÉvaluation sur le Test set...")
    loss, acc = model.evaluate(test_gen, verbose=1)
    print(f"Test Loss : {loss:.4f} | Test Accuracy : {acc:.4f}")

    # Prédictions
    test_gen.reset()
    y_pred_prob = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = test_gen.classes

    # Rapport de classification
    print("\nClassification Report :")
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # AUC-ROC (one-vs-rest)
    try:
        from tf_keras.utils import to_categorical
    except ImportError:
        from tensorflow.keras.utils import to_categorical
    y_true_ohe = to_categorical(y_true, NUM_CLASSES)
    auc = roc_auc_score(y_true_ohe, y_pred_prob, multi_class="ovr", average="macro")
    print(f"AUC-ROC (macro) : {auc:.4f}")

    return y_true, y_pred, y_pred_prob


# ── VISUALISATIONS ────────────────────────────────────────────────────────────
def plot_history(history1, history2, model_name: str):
    """Courbes d'apprentissage (perte + accuracy) des deux phases."""
    acc1 = history1.history["accuracy"]
    val_acc1 = history1.history["val_accuracy"]
    acc2 = history2.history["accuracy"]
    val_acc2 = history2.history["val_accuracy"]
    loss1 = history1.history["loss"]
    val_loss1 = history1.history["val_loss"]
    loss2 = history2.history["loss"]
    val_loss2 = history2.history["val_loss"]

    epochs1 = range(1, len(acc1) + 1)
    epochs2 = range(len(acc1) + 1, len(acc1) + len(acc2) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Courbes d'apprentissage — {model_name}", fontsize=14)

    for ax, (tr1, val1, tr2, val2, ylabel) in zip(axes, [
        (acc1, val_acc1, acc2, val_acc2, "Accuracy"),
        (loss1, val_loss1, loss2, val_loss2, "Loss"),
    ]):
        ax.plot(epochs1, tr1,  "b-",  label="Train (gelé)")
        ax.plot(epochs1, val1, "b--", label="Val (gelé)")
        ax.plot(epochs2, tr2,  "r-",  label="Train (fine-tune)")
        ax.plot(epochs2, val2, "r--", label="Val (fine-tune)")
        ax.axvline(len(acc1), color="gray", linestyle=":", alpha=0.7, label="Début fine-tune")
        ax.set_xlabel("Époque")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    path = str(OUTPUT_DIR / f"{model_name.lower().replace('-','_')}_history.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Courbes sauvegardées : {path}")


def plot_confusion_matrix(y_true, y_pred, model_name: str):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Matrice de confusion — {model_name}", fontsize=14)

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_pct],
        ["d", ".1f"],
        ["Valeurs absolues", "Pourcentages (%)"]
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES,
            ax=ax, linewidths=0.5
        )
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title(title)

    plt.tight_layout()
    path = str(OUTPUT_DIR / f"{model_name.lower().replace('-','_')}_confusion.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"Matrice sauvegardée : {path}")


def plot_roc_curves(y_true, y_pred_prob, model_name: str):
    """Courbes ROC pour chaque classe."""
    try:
        from tf_keras.utils import to_categorical
    except ImportError:
        from tensorflow.keras.utils import to_categorical

    y_true_ohe = to_categorical(y_true, NUM_CLASSES)
    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12"]

    plt.figure(figsize=(8, 6))
    for i, (cls, col) in enumerate(zip(CLASSES, colors)):
        fpr, tpr, _ = roc_curve(y_true_ohe[:, i], y_pred_prob[:, i])
        auc = roc_auc_score(y_true_ohe[:, i], y_pred_prob[:, i])
        plt.plot(fpr, tpr, color=col, lw=2, label=f"{cls} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(f"Courbes ROC — {model_name}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    path = str(OUTPUT_DIR / f"{model_name.lower().replace('-','_')}_roc.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"ROC sauvegardées : {path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["efficientnet", "resnet", "both"],
                        default="efficientnet", help="Modèle à entraîner")
    args = parser.parse_args()

    train_gen, val_gen, test_gen = make_generators()

    models_to_train = (
        ["efficientnet", "resnet"] if args.model == "both" else [args.model]
    )

    results = {}
    for backbone_name in models_to_train:
        model, hist1, hist2 = train(backbone_name, train_gen, val_gen)
        y_true, y_pred, y_prob = evaluate(model, test_gen)
        mname = model.name

        plot_history(hist1, hist2, mname)
        plot_confusion_matrix(y_true, y_pred, mname)
        plot_roc_curves(y_true, y_prob, mname)

        results[mname] = {"y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}

    # Comparaison si les deux modèles ont été entraînés
    if len(results) == 2:
        print("\n" + "="*50)
        print("COMPARAISON EfficientNet-B0 vs ResNet-50")
        print("="*50)
        for name, res in results.items():
            acc = np.mean(res["y_pred"] == res["y_true"])
            print(f"  {name} Accuracy : {acc:.4f}")


if __name__ == "__main__":
    main()
