import os
import sys
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# sys.path.append(str(Path(__file__).parent.parent))
# from utils.preprocessing import crop_brain

from pretraitment import crop_brain


OUTPUT_DIR = Path("outputs/segmentation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224


# ── DATACLASS : résultats de segmentation ────────────────────────────────────
@dataclass
class SegmentationResult:
    image_path:      str
    original:        np.ndarray
    preprocessed:    np.ndarray
    binary_mask:     np.ndarray
    refined_mask:    np.ndarray
    watershed_labels: np.ndarray
    overlay:         np.ndarray
    contours:        list
    features:        list = field(default_factory=list)
    n_regions:       int = 0


# ── ÉTAPE 1 : PRÉTRAITEMENT SEGMENTATION ─────────────────────────────────────
def preprocess_for_segmentation(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Prépare l'image pour la segmentation.
    Retourne (gray_uint8, enhanced_uint8)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = crop_brain(gray)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

    # Réduction du bruit
    denoised = cv2.medianBlur(gray, 3)
    blurred  = cv2.GaussianBlur(denoised, (5, 5), 0)

    # CLAHE pour améliorer le contraste
    clahe     = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced  = clahe.apply(blurred)

    return gray, enhanced


# ── ÉTAPE 2 : SEUILLAGE ───────────────────────────────────────────────────────
def apply_thresholding(enhanced: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Applique plusieurs méthodes de seuillage et combine les résultats.
    Retourne (otsu_mask, adaptive_mask, combined_mask)
    """
    # Otsu (global)
    _, otsu_mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Adaptatif (local — mieux pour les IRM hétérogènes)
    adaptive_mask = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=-2
    )

    # Combinaison : union des deux masques
    combined_mask = cv2.bitwise_or(otsu_mask, adaptive_mask)

    return otsu_mask, adaptive_mask, combined_mask


# ── ÉTAPE 3 : MORPHOLOGIE ─────────────────────────────────────────────────────
def apply_morphology(binary_mask: np.ndarray) -> np.ndarray:
    """
    Opérations morphologiques pour nettoyer le masque binaire.
    Séquence : ouverture → fermeture → dilatation
    """
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_dilat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Ouverture : supprime les petits artefacts
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN,  kernel_open,  iterations=2)
    # Fermeture : remplit les trous dans les régions d'intérêt
    closed = cv2.morphologyEx(opened,      cv2.MORPH_CLOSE, kernel_close, iterations=2)
    # Dilatation légère
    dilated = cv2.dilate(closed, kernel_dilat, iterations=1)

    # Supprimer les petites régions parasites (< 1% de l'image)
    min_area = int(IMG_SIZE * IMG_SIZE * 0.01)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    refined = np.zeros_like(dilated)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(refined, [cnt], -1, 255, -1)

    return refined


# ── ÉTAPE 4 : WATERSHED ───────────────────────────────────────────────────────
def apply_watershed(enhanced: np.ndarray, refined_mask: np.ndarray) -> np.ndarray:
    """
    Algorithme Watershed pour séparer des régions adjacentes.
    Nécessite une image BGR en entrée.
    """
    # Transformée de distance
    dist_transform = cv2.distanceTransform(refined_mask, cv2.DIST_L2, 5)
    cv2.normalize(dist_transform, dist_transform, 0, 1.0, cv2.NORM_MINMAX)

    # Marqueurs : zones sûrement foreground
    _, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
    sure_fg    = np.uint8(sure_fg)

    # Zones sûrement background
    sure_bg    = cv2.dilate(refined_mask, np.ones((3, 3), np.uint8), iterations=3)

    # Zone inconnue (frontière)
    unknown    = cv2.subtract(sure_bg, sure_fg)

    # Marqueurs pour watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers    = markers + 1
    markers[unknown == 255] = 0

    # Convertir en BGR pour watershed
    enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    cv2.watershed(enhanced_bgr, markers)

    return markers


# ── ÉTAPE 5 : EXTRACTION DES CARACTÉRISTIQUES ─────────────────────────────────
def extract_features(contours: list, img_shape: tuple) -> list[dict]:
    """
    Pour chaque contour significatif, extrait :
    - Aire (pixels + % image)
    - Périmètre
    - Circularité (4π·Aire / Périmètre²) → 1.0 = cercle parfait
    - Bounding box
    - Centroïde
    """
    total_pixels = img_shape[0] * img_shape[1]
    features = []

    for i, cnt in enumerate(contours):
        area       = cv2.contourArea(cnt)
        perimeter  = cv2.arcLength(cnt, True)
        circularity = (
            4 * np.pi * area / (perimeter ** 2)
            if perimeter > 0 else 0.0
        )
        x, y, w, h = cv2.boundingRect(cnt)
        M           = cv2.moments(cnt)
        cx = int(M["m10"] / M["m00"]) if M["m00"] > 0 else x + w // 2
        cy = int(M["m01"] / M["m00"]) if M["m00"] > 0 else y + h // 2

        features.append({
            "region_id":    i + 1,
            "area_px":      int(area),
            "area_pct":     round(area / total_pixels * 100, 2),
            "perimeter":    round(perimeter, 2),
            "circularity":  round(circularity, 4),
            "bbox":         (x, y, w, h),
            "centroid":     (cx, cy),
            "aspect_ratio": round(w / h if h > 0 else 0, 3),
        })

    # Trier par aire décroissante
    features.sort(key=lambda f: f["area_px"], reverse=True)
    return features


# ── ÉTAPE 6 : SUPERPOSITION ───────────────────────────────────────────────────
def create_overlay(original_gray: np.ndarray, refined_mask: np.ndarray,
                   contours: list, features: list) -> np.ndarray:
    """Crée l'image de superposition avec contours, bounding boxes et labels."""
    overlay = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2BGR)

    # Masque coloré semi-transparent (rouge pour la tumeur)
    colored_mask = np.zeros_like(overlay)
    colored_mask[refined_mask > 0] = [0, 0, 200]   # rouge
    overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.35, 0)

    # Contours et annotations
    colors = [(0, 255, 0), (255, 165, 0), (0, 165, 255), (255, 0, 255)]
    for i, (cnt, feat) in enumerate(zip(contours[:4], features[:4])):
        col = colors[i % len(colors)]
        cv2.drawContours(overlay, [cnt], -1, col, 2)
        x, y, w, h = feat["bbox"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), col, 1)
        label = f"R{feat['region_id']} {feat['area_pct']}%"
        cv2.putText(overlay, label, (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    return overlay


# ── PIPELINE PRINCIPAL ────────────────────────────────────────────────────────
def segment_image(img_path: str) -> Optional[SegmentationResult]:
    """Applique le pipeline complet de segmentation sur une image."""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"[ERREUR] Image introuvable : {img_path}")
        return None

    # Étapes
    gray, enhanced = preprocess_for_segmentation(img_bgr)
    _, _, combined_mask = apply_thresholding(enhanced)
    refined_mask = apply_morphology(combined_mask)
    watershed_labels = apply_watershed(enhanced, refined_mask)

    # Contours finaux depuis le masque raffiné
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = int(IMG_SIZE * IMG_SIZE * 0.005)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    features = extract_features(contours, gray.shape)
    overlay  = create_overlay(gray, refined_mask, contours, features)

    return SegmentationResult(
        image_path=img_path,
        original=gray,
        preprocessed=enhanced,
        binary_mask=combined_mask,
        refined_mask=refined_mask,
        watershed_labels=watershed_labels,
        overlay=overlay,
        contours=contours,
        features=features,
        n_regions=len(contours),
    )


# ── VISUALISATION ─────────────────────────────────────────────────────────────
def visualize_result(result: SegmentationResult, save: bool = True) -> None:
    """Affiche un tableau 2×3 avec toutes les étapes de la segmentation."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"Segmentation — {Path(result.image_path).name}\n"
        f"{result.n_regions} région(s) détectée(s)",
        fontsize=13
    )

    panels = [
        (result.original,         "Original (recadré)",   "gray"),
        (result.preprocessed,     "CLAHE amélioré",       "gray"),
        (result.binary_mask,      "Masque binaire (Otsu+Adapt.)", "gray"),
        (result.refined_mask,     "Masque raffiné (morphologie)", "gray"),
        (result.overlay,          "Superposition",        None),
        (None,                    "Caractéristiques",     None),
    ]

    for ax, (img, title, cmap) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=10)
        ax.axis("off")

        if img is not None:
            display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
            ax.imshow(display, cmap=cmap)
        else:
            # Tableau des caractéristiques
            if result.features:
                info = []
                for f in result.features[:5]:
                    info.append(
                        f"Région {f['region_id']}: "
                        f"Aire={f['area_pct']}% | "
                        f"Circularité={f['circularity']:.3f}"
                    )
                ax.text(
                    0.05, 0.95, "\n".join(info),
                    transform=ax.transAxes,
                    va="top", ha="left", fontsize=9,
                    family="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8)
                )
            else:
                ax.text(0.5, 0.5, "Aucune région détectée",
                        ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    if save:
        stem = Path(result.image_path).stem
        path = str(OUTPUT_DIR / f"seg_{stem}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Résultat sauvegardé : {path}")
    plt.show()


def print_features(result: SegmentationResult) -> None:
    """Affiche les caractéristiques des régions détectées."""
    print(f"\n{'─'*60}")
    print(f"Image : {Path(result.image_path).name}")
    print(f"Régions détectées : {result.n_regions}")
    print(f"{'─'*60}")
    for f in result.features:
        print(
            f"  Région {f['region_id']:2d} | "
            f"Aire : {f['area_pct']:5.2f}% ({f['area_px']:6d} px) | "
            f"Périmètre : {f['perimeter']:7.1f} | "
            f"Circularité : {f['circularity']:.4f} | "
            f"Centroïde : {f['centroid']}"
        )
    print(f"{'─'*60}")


# ── BATCH MODE ────────────────────────────────────────────────────────────────
def process_folder(folder_path: str, max_images: int = 10) -> None:
    """Traite plusieurs images d'un dossier."""
    folder = Path(folder_path)
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [p for p in folder.iterdir() if p.suffix.lower() in extensions][:max_images]

    print(f"Traitement de {len(images)} image(s) depuis {folder_path}")
    results = []
    for img_path in images:
        result = segment_image(str(img_path))
        if result:
            print_features(result)
            results.append(result)

    # Grille comparative
    if len(results) > 1:
        n = min(len(results), 6)
        fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
        for i, res in enumerate(results[:n]):
            axes[0, i].imshow(res.original, cmap="gray")
            axes[0, i].set_title(Path(res.image_path).name[:15], fontsize=8)
            axes[0, i].axis("off")
            overlay_rgb = cv2.cvtColor(res.overlay, cv2.COLOR_BGR2RGB)
            axes[1, i].imshow(overlay_rgb)
            axes[1, i].set_title(f"{res.n_regions} région(s)", fontsize=8)
            axes[1, i].axis("off")
        plt.suptitle("Comparaison batch — Original vs Segmentation")
        plt.tight_layout()
        plt.savefig(str(OUTPUT_DIR / "batch_comparison.png"), dpi=150)
        plt.show()


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segmentation de tumeurs cérébrales (OpenCV)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=str, help="Chemin vers une image unique")
    group.add_argument("--folder", type=str, help="Dossier d'images à traiter en batch")
    parser.add_argument("--no-save", action="store_true", help="Ne pas sauvegarder les résultats")
    parser.add_argument("--max",   type=int, default=10, help="Nombre max d'images en mode batch")
    args = parser.parse_args()

    if args.image:
        result = segment_image(args.image)
        if result:
            print_features(result)
            visualize_result(result, save=not args.no_save)
    else:
        process_folder(args.folder, max_images=args.max)
