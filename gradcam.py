"""
gradcam.py — Grad-CAM & Grad-CAM++ pour architecture EfficientNet/ResNet imbriquée
"""

import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tf_keras import Model
from tf_keras.models import load_model as _load_model

from pretraitment import full_preprocess

IMG_SIZE   = 224
CLASSES    = ["glioma", "meningioma", "notumor", "pituitary"]
OUTPUT_DIR = Path("outputs/xai")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── CHARGEMENT ────────────────────────────────────────────────────────────────
def load_model(model_path: str):
    model = _load_model(model_path, compile=False)
    print(f"Modèle chargé : {model.name} | Couches : {len(model.layers)}")
    return model


# ── TROUVER LE BACKBONE ET SA DERNIÈRE CONV ───────────────────────────────────
def get_backbone_and_conv(model):
    """
    Retourne (backbone_layer, conv_layer_name).
    Le backbone est le sous-modèle (EfficientNet/ResNet) imbriqué.
    """
    # Trouver le backbone (sous-modèle avec beaucoup de couches)
    backbone = None
    for layer in model.layers:
        if hasattr(layer, "layers") and len(layer.layers) > 10:
            backbone = layer
            break

    if backbone is None:
        raise ValueError("Backbone non trouvé.")

    # Dernière couche conv dans le backbone
    conv_name = None
    for layer in reversed(backbone.layers):
        if "conv" in layer.name.lower():
            conv_name = layer.name
            break

    if conv_name is None:
        raise ValueError("Aucune conv trouvée dans le backbone.")

    print(f"Backbone : {backbone.name} | Conv cible : {conv_name}")
    return backbone, conv_name


# ── FORWARD PASS MANUEL JUSQU'À UNE COUCHE ───────────────────────────────────
def forward_until(model_or_layer, x, stop_layer_name: str):
    """Passe x à travers les couches jusqu'à stop_layer_name (inclus)."""
    for layer in model_or_layer.layers:
        x = layer(x, training=False)
        if layer.name == stop_layer_name:
            return x
    raise ValueError(f"Couche '{stop_layer_name}' non trouvée.")


def forward_full(model, x):
    """Forward pass complet à travers toutes les couches du modèle principal."""
    for layer in model.layers:
        x = layer(x, training=False)
    return x


# ── GRAD-CAM ─────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.model    = model
        self.backbone, self.conv_name = get_backbone_and_conv(model)

    def compute(self, img_array: np.ndarray, class_idx: int = None):
        img_tensor = tf.cast(img_array, tf.float32)

        with tf.GradientTape() as tape:
            # 1. Passer dans les couches avant le backbone
            x = img_tensor
            for layer in self.model.layers:
                if layer.name == self.backbone.name:
                    break
                x = layer(x, training=False)

            # 2. Passer dans le backbone jusqu'à la conv cible
            conv_out = forward_until(self.backbone, x, self.conv_name)
            tape.watch(conv_out)

            # 3. Continuer le backbone après la conv cible
            reached = False
            for layer in self.backbone.layers:
                if reached:
                    conv_out = layer(conv_out, training=False)
                if layer.name == self.conv_name:
                    reached = True

            # 4. Continuer dans le modèle principal après le backbone
            reached_backbone = False
            y = conv_out
            for layer in self.model.layers:
                if reached_backbone:
                    y = layer(y, training=False)
                if layer.name == self.backbone.name:
                    reached_backbone = True

            predictions = y
            if class_idx is None:
                class_idx = int(tf.argmax(predictions[0]))
            loss = predictions[:, class_idx]

        # Reobtenir conv_out propre (sans les passes suivantes)
        x2 = img_tensor
        for layer in self.model.layers:
            if layer.name == self.backbone.name:
                break
            x2 = layer(x2, training=False)

        with tf.GradientTape() as tape2:
            conv_out2 = forward_until(self.backbone, x2, self.conv_name)
            tape2.watch(conv_out2)
            preds2 = self.model(img_tensor, training=False)
            if class_idx is None:
                class_idx = int(tf.argmax(preds2[0]))
            loss2 = preds2[:, class_idx]

        grads      = tape2.gradient(loss2, conv_out2)
        pooled     = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap    = tf.reduce_sum(conv_out2[0] * pooled, axis=-1)
        heatmap    = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap    = cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))
        heatmap    = np.uint8(255 * heatmap)
        confidence = float(preds2[0, class_idx])
        return heatmap, class_idx, confidence


# ── GRAD-CAM++ ────────────────────────────────────────────────────────────────
class GradCAMPlusPlus(GradCAM):
    def compute(self, img_array: np.ndarray, class_idx: int = None):
        img_tensor = tf.cast(img_array, tf.float32)

        # Input du backbone
        x2 = img_tensor
        for layer in self.model.layers:
            if layer.name == self.backbone.name:
                break
            x2 = layer(x2, training=False)

        with tf.GradientTape() as t1:
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t3:
                    conv_out = forward_until(self.backbone, x2, self.conv_name)
                    t3.watch(conv_out)
                    preds = self.model(img_tensor, training=False)
                    if class_idx is None:
                        class_idx = int(tf.argmax(preds[0]))
                    loss = preds[:, class_idx]
                grads1 = t3.gradient(loss, conv_out)
            grads2 = t2.gradient(grads1, conv_out)
        grads3 = t1.gradient(grads2, conv_out)

        num     = grads2[0]
        denom   = 2.0 * grads2[0] + conv_out[0] * grads3[0] + 1e-7
        alpha   = tf.nn.relu(num / denom)
        weights = tf.reduce_sum(alpha * tf.nn.relu(grads1[0]), axis=(0, 1))

        heatmap    = tf.reduce_sum(weights * conv_out[0], axis=-1)
        heatmap    = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap    = cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))
        heatmap    = np.uint8(255 * heatmap)
        confidence = float(preds[0, class_idx])
        return heatmap, class_idx, confidence


# ── SUPERPOSITION ─────────────────────────────────────────────────────────────
def overlay_heatmap(gray: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    base    = cv2.cvtColor(cv2.resize(gray, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(base, 1 - alpha, colored, alpha, 0)


# ── PIPELINE ──────────────────────────────────────────────────────────────────
def explain_image(model_path, img_path, method="both", target_class=None):
    model   = load_model(model_path)
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Image introuvable : {img_path}")

    img_gray  = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (IMG_SIZE, IMG_SIZE))
    img_batch = np.expand_dims(full_preprocess(img_bgr), axis=0)  # (1,224,224,1)

    results = {}

    if method in ("gradcam", "both"):
        gc = GradCAM(model)
        hm, cls_idx, conf = gc.compute(img_batch, target_class)
        results["gradcam"] = {
            "heatmap": hm, "overlay": overlay_heatmap(img_gray, hm),
            "class_idx": cls_idx, "class_name": CLASSES[cls_idx], "confidence": conf,
        }

    if method in ("gradcam++", "both"):
        gc_pp = GradCAMPlusPlus(model)
        hm2, cls2, conf2 = gc_pp.compute(img_batch, target_class)
        results["gradcam++"] = {
            "heatmap": hm2, "overlay": overlay_heatmap(img_gray, hm2),
            "class_idx": cls2, "class_name": CLASSES[cls2], "confidence": conf2,
        }

    pred = model.predict(img_batch, verbose=0)[0]
    results["all_predictions"] = {CLASSES[i]: float(pred[i]) for i in range(4)}
    results["image_path"]      = img_path
    results["image_gray"]      = img_gray
    return results


# ── VISUALISATION ─────────────────────────────────────────────────────────────
def visualize_explanation(results, save=True):
    img_gray = results["image_gray"]
    preds    = results["all_predictions"]
    methods  = [k for k in results if k in ("gradcam", "gradcam++")]

    ncols = 2 + len(methods) * 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))

    axes[0].imshow(img_gray, cmap="gray")
    axes[0].set_title(f"Original\n{Path(results['image_path']).name[:20]}", fontsize=9)
    axes[0].axis("off")

    colors = ["#E74C3C" if i == np.argmax(list(preds.values())) else "#95A5A6"
              for i in range(len(preds))]
    axes[1].barh(list(preds.keys()), list(preds.values()), color=colors)
    axes[1].set_xlim(0, 1)
    axes[1].set_title("Prédictions", fontsize=9)
    for i, (k, v) in enumerate(preds.items()):
        axes[1].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)

    col = 2
    for method in methods:
        res = results[method]
        axes[col].imshow(res["heatmap"], cmap="jet")
        axes[col].set_title(f"{method.upper()} Heatmap", fontsize=9)
        axes[col].axis("off")
        ov_rgb = cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB)
        axes[col+1].imshow(ov_rgb)
        axes[col+1].set_title(f"Overlay → {res['class_name']} ({res['confidence']:.1%})", fontsize=9)
        axes[col+1].axis("off")
        col += 2

    plt.suptitle("Explicabilité XAI — Grad-CAM", fontsize=12)
    plt.tight_layout()
    if save:
        path = str(OUTPUT_DIR / f"xai_{Path(results['image_path']).stem}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Sauvegardé : {path}")
    plt.show()


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  required=True)
    parser.add_argument("--image",  required=True)
    parser.add_argument("--method", choices=["gradcam", "gradcam++", "both"], default="both")
    parser.add_argument("--target-class", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    results = explain_image(args.model, args.image, args.method, args.target_class)
    print(f"\nPrédictions : {results['all_predictions']}")
    visualize_explanation(results, save=not args.no_save)
    python gradcam.py --model outputs/efficientnet_b0_final.keras --image Testing/glioma/Te-gl_10.jpg --method both