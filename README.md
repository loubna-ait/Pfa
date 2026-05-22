# 🧠 Détection de Tumeurs Cérébrales par Deep Learning

> Projet de Fin d'Année 2026/2027  
> AIT-HRA Loubna · KTAMI Lamiae  
> Encadré par : Mme. DAOUDI IMANE

---

## Structure du projet

```
brain_tumor_project/
│
├── utils/
│   └── preprocessing.py        ← Pipeline partagé (crop, CLAHE, normalisation)
│
├── classification/
│   └── train_classification.py ← EfficientNet-B0 & ResNet-50 (Transfer Learning)
│
├── segmentation/
│   └── segmentation.py         ← Segmentation OpenCV (Otsu + Watershed)
│
├── xai/
│   └── gradcam.py              ← Grad-CAM & Grad-CAM++ (explicabilité)
│
├── interface/
│   └── app.py                  ← Interface Streamlit complète
│
├── outputs/                    ← Modèles sauvegardés + graphiques (généré)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Étape par étape

### Étape 1 — Prétraitement (déjà fait)
```python
# Vérification du pipeline
from utils.preprocessing import full_preprocess, preprocess_from_path

original, processed = preprocess_from_path("dataset/Training/glioma/image001.jpg")
print(processed.shape)   # (224, 224)
print(processed.max())   # ≤ 1.0
```

### Étape 2 — Classification

```bash
# EfficientNet-B0 seulement
python classification/train_classification.py --model efficientnet

# ResNet-50 seulement
python classification/train_classification.py --model resnet

# Les deux (comparaison)
python classification/train_classification.py --model both
```

Sorties dans `outputs/` :
- `efficientnet_b0_final.keras` — modèle EfficientNet sauvegardé
- `resnet_50_final.keras`       — modèle ResNet sauvegardé
- `*_history.png`               — courbes d'apprentissage
- `*_confusion.png`             — matrices de confusion
- `*_roc.png`                   — courbes ROC

### Étape 3 — Segmentation

```bash
# Image unique
python segmentation/segmentation.py --image dataset/Training/glioma/image001.jpg

# Batch (dossier complet)
python segmentation/segmentation.py --folder dataset/Training/glioma/ --max 10
```

### Étape 4 — Explicabilité XAI (Grad-CAM)

```bash
# Grad-CAM + Grad-CAM++ sur une image
python xai/gradcam.py \
    --model outputs/efficientnet_b0_final.keras \
    --image dataset/Training/glioma/image001.jpg \
    --method both

# Grad-CAM pour chaque classe
python xai/gradcam.py \
    --model outputs/efficientnet_b0_final.keras \
    --image dataset/Training/glioma/image001.jpg \
    --all-classes
```

### Étape 5 — Interface Streamlit

```bash
streamlit run interface/app.py
```

Ouvre automatiquement sur http://localhost:8501

---

## Architecture des modèles

```
Input (224×224×1)
  ↓ Conv2D 1×1 (grayscale → 3 canaux)
  ↓ BatchNorm
  ↓ EfficientNetB0 / ResNet50 (ImageNet, gelé phase 1)
  ↓ GlobalAveragePooling2D
  ↓ Dense(256) + BatchNorm + Dropout(0.5)
  ↓ Dense(128) + BatchNorm + Dropout(0.3)
  ↓ Dense(4, softmax)
Output : [P(glioma), P(meningioma), P(notumor), P(pituitary)]
```

**Stratégie d'entraînement :**
- Phase 1 (10 époques) : Backbone gelé, lr=1e-3
- Phase 2 (20 époques) : Fine-tuning 20 dernières couches, lr=1e-5

---

## Pipeline de segmentation

```
Image BGR
  ↓ Grayscale + Crop cerveau
  ↓ CLAHE (clipLimit=3.0)
  ↓ Seuillage Otsu + Adaptatif (union)
  ↓ Morphologie (ouverture → fermeture → dilatation)
  ↓ Watershed
  ↓ Extraction : aire, périmètre, circularité, centroïde
Output : masque + overlay + caractéristiques
```

---

## Performances attendues

| Métrique    | EfficientNet-B0 | ResNet-50 |
|-------------|-----------------|-----------|
| Accuracy    | ~94-96%         | ~92-94%   |
| AUC-ROC     | ~0.98           | ~0.97     |
| Paramètres  | ~5.3M           | ~25.6M    |
| Inférence   | ~45ms           | ~60ms     |

---

## Dataset

- **Source** : [Masoud Nickparvar — Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Classes** : glioma (926), meningioma (937), notumor (500), pituitary (901) — Testing
- **Format** : JPEG, résolutions variables
- **Split** : Training (~5700) / Testing (~1300) fourni par le dataset

---

## Classes diagnostiquées

| Classe | Description |
|--------|-------------|
| Gliome | Tumeur agressive des cellules gliales (~30% des cas) |
| Méningiome | Tumeur bénigne des méninges (~37% des cas) |
| Pas de tumeur | IRM normale, aucune masse détectée |
| Pituitaire | Tumeur de l'hypophyse, souvent bénigne |

---

## ⚠️ Avertissement

Ce système est développé à des fins académiques uniquement. Il ne constitue pas un dispositif médical et ne remplace en aucun cas le diagnostic d'un professionnel de santé qualifié.
