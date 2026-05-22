
import sys
import os
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ── Chemin vers utils ──────────────────────────────────────────────────────────
ROOT = Path(__file__).parent

from pretraitment import full_preprocess
from segmentation import segment_image, SegmentationResult
from gradcam import GradCAM, GradCAMPlusPlus, overlay_heatmap, load_model

# ── CONFIG ────────────────────────────────────────────────────────────────────
CLASSES        = ["Gliome", "Méningiome", "Pas de tumeur", "Pituitaire"]
CLASSES_EN     = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_COLORS   = ["#E74C3C", "#F39C12", "#2ECC71", "#3498DB"]
CLASS_INFO     = {
    "Gliome":          "Tumeur agressive qui prend naissance dans les cellules gliales. Représente ~30% des tumeurs cérébrales.",
    "Méningiome":      "Tumeur généralement bénigne des méninges. La plus fréquente (~37%) des tumeurs cérébrales.",
    "Pas de tumeur":   "Aucune masse tumorale détectée dans l'IRM analysée.",
    "Pituitaire":      "Tumeur de la glande pituitaire (hypophyse). Souvent bénigne et traitable.",
}
IMG_SIZE       = 224
MODEL_DIR      = ROOT / "outputs"

st.set_page_config(
    page_title="Détection Tumeurs Cérébrales — IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1b2a 0%, #1b2838 100%); }
[data-testid="stSidebar"] * { color: #e8edf2 !important; }
.main-title {
    font-size: 2.2rem; font-weight: 700; text-align: center;
    background: linear-gradient(135deg, #3498DB, #8E44AD);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.subtitle { text-align: center; color: #7f8c8d; font-size: 1rem; margin-bottom: 2rem; }
.metric-card {
    background: #1e2a3a; border-radius: 12px; padding: 1.2rem;
    text-align: center; border-left: 4px solid;
}
.prediction-box {
    border-radius: 10px; padding: 1.5rem; text-align: center;
    font-size: 1.4rem; font-weight: 700; margin: 1rem 0;
}
.info-box {
    background: #f0f4f8; border-radius: 8px; padding: 1rem;
    border-left: 4px solid #3498DB; margin: 0.5rem 0;
    color: #2c3e50;
}
.stProgress .st-bo { background-color: #3498DB; }
</style>
""", unsafe_allow_html=True)


# ── HELPERS ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_model(model_path: str):
    """Charge et met en cache le modèle Keras."""
    return load_model(model_path)


def save_upload_to_tmp(uploaded_file) -> str:
    """Sauvegarde un fichier uploadé dans un fichier temporaire et retourne le chemin."""
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name


def load_image_from_upload(uploaded_file) -> tuple[np.ndarray, np.ndarray]:
    """Charge une image uploadée → (bgr, gray resized)."""
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_gray   = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    return img_bgr, img_gray


def preprocess_for_model(img_bgr: np.ndarray) -> np.ndarray:
    """Retourne le batch (1, H, W, 1) prêt pour le modèle."""
    processed = full_preprocess(img_bgr)
    return np.expand_dims(processed, axis=0)


def fig_to_bytes(fig) -> bytes:
    """Convertit une figure matplotlib en bytes PNG pour Streamlit."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


def find_available_models() -> dict[str, str]:
    """Trouve les modèles .keras disponibles dans outputs/."""
    models = {}
    if MODEL_DIR.exists():
        for p in MODEL_DIR.glob("*.keras"):
            label = p.stem.replace("_", " ").title()
            models[label] = str(p)
    return models


# ── PAGE 1 : ACCUEIL ──────────────────────────────────────────────────────────
def page_accueil():
    st.markdown('<h1 class="main-title">🧠 Détection de Tumeurs Cérébrales</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Deep Learning · XAI · Interface Web — Projet de Fin d\'Année 2026/2027</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("🎯", "4 Classes", "Gliome · Méningiome · Normal · Pituitaire", "#E74C3C"),
        ("📊", "7 023 images", "Dataset Masoud Nickparvar (Kaggle)", "#3498DB"),
        ("🤖", "2 Modèles", "EfficientNet-B0 & ResNet-50", "#8E44AD"),
        ("💡", "XAI", "Grad-CAM & Grad-CAM++", "#2ECC71"),
    ]
    for col, (icon, title, desc, color) in zip([col1, col2, col3, col4], metrics):
        col.markdown(f"""
        <div class="metric-card" style="border-color:{color}">
            <div style="font-size:2rem">{icon}</div>
            <div style="font-size:1.1rem;font-weight:700;color:{color}">{title}</div>
            <div style="font-size:0.8rem;color:#aaa;margin-top:0.3rem">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Pipeline du projet")
    steps = [
        ("1️⃣ Prétraitement", "Recadrage, CLAHE, normalisation", "#3498DB"),
        ("2️⃣ Classification", "EfficientNet-B0 / ResNet-50", "#8E44AD"),
        ("3️⃣ Segmentation", "OpenCV — Watershed", "#E74C3C"),
        ("4️⃣ Explicabilité", "Grad-CAM & Grad-CAM++", "#F39C12"),
        ("5️⃣ Interface", "Streamlit déployable", "#2ECC71"),
    ]
    cols = st.columns(len(steps))
    for col, (title, desc, color) in zip(cols, steps):
        col.markdown(f"""
        <div style="background:{color}22;border:1px solid {color}44;border-radius:10px;padding:1rem;text-align:center">
            <div style="font-size:1rem;font-weight:700;color:{color}">{title}</div>
            <div style="font-size:0.8rem;color:#666;margin-top:0.3rem">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("À propos des classes")
    for cls, info in CLASS_INFO.items():
        with st.expander(f"🔬 {cls}"):
            st.write(info)

    st.info("👈 Utilisez le menu latéral pour naviguer entre les modules.")


# ── PAGE 2 : CLASSIFICATION ───────────────────────────────────────────────────
def page_classification():
    st.title("🤖 Classification par Deep Learning")
    st.markdown("Uploadez une IRM cérébrale pour obtenir une classification automatique.")

    available_models = find_available_models()
    if not available_models:
        st.error("❌ Aucun modèle trouvé dans `outputs/`. Entraînez d'abord un modèle via `train_classification.py`.")
        return

    col_params, col_upload = st.columns([1, 2])

    with col_params:
        st.subheader("Paramètres")
        selected_model_label = st.selectbox("Modèle", list(available_models.keys()))
        model_path = available_models[selected_model_label]
        show_probs = st.checkbox("Afficher toutes les probabilités", value=True)

    with col_upload:
        uploaded = st.file_uploader("Image IRM (.jpg, .png)", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.info("⬆️ Uploadez une image IRM pour commencer l'analyse.")
        return

    uploaded.seek(0)
    img_bgr, img_gray = load_image_from_upload(uploaded)
    img_batch = preprocess_for_model(img_bgr)

    with st.spinner("Chargement du modèle..."):
        model = get_model(model_path)

    with st.spinner("Analyse en cours..."):
        predictions = model.predict(img_batch, verbose=0)[0]

    pred_idx  = int(np.argmax(predictions))
    pred_cls  = CLASSES[pred_idx]
    pred_conf = float(predictions[pred_idx])
    pred_col  = CLASS_COLORS[pred_idx]

    # Affichage
    col_img, col_result = st.columns([1, 1])

    with col_img:
        st.subheader("Image analysée")
        st.image(cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB), use_container_width=True)

    with col_result:
        st.subheader("Résultat")
        st.markdown(f"""
        <div class="prediction-box" style="background:{pred_col}22;border:2px solid {pred_col}">
            <div style="color:{pred_col}">{pred_cls}</div>
            <div style="font-size:1rem;font-weight:400;color:#666">
                Confiance : {pred_conf:.1%}
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""<div class="info-box">{CLASS_INFO[pred_cls]}</div>""",
                    unsafe_allow_html=True)

        if show_probs:
            st.subheader("Distribution des probabilités")
            for i, (cls, prob) in enumerate(zip(CLASSES, predictions)):
                col_lbl, col_bar = st.columns([1, 3])
                col_lbl.write(cls)
                col_bar.progress(float(prob), text=f"{prob:.1%}")

    # Avertissement médical
    st.warning("⚠️ **Avertissement** : Ce résultat est fourni à titre indicatif uniquement et ne constitue pas un diagnostic médical. Consultez un professionnel de santé qualifié.")


# ── PAGE 3 : SEGMENTATION ─────────────────────────────────────────────────────
def page_segmentation():
    st.title("🔬 Segmentation de la Tumeur")
    st.markdown("Détection et délimitation automatique des régions tumorales par OpenCV.")

    uploaded = st.file_uploader("Image IRM (.jpg, .png)", type=["jpg", "jpeg", "png"], key="seg")

    if uploaded is None:
        st.info("⬆️ Uploadez une image IRM pour démarrer la segmentation.")
        return

    tmp_path = save_upload_to_tmp(uploaded)

    with st.spinner("Segmentation en cours..."):
        result = segment_image(tmp_path)

    if result is None:
        st.error("❌ Erreur lors de la segmentation.")
        return

    os.unlink(tmp_path)

    # ── Résultats ─────────────────────────────────────────────────────────────
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Régions détectées", result.n_regions)
    if result.features:
        largest = result.features[0]
        col2.metric("Aire principale", f"{largest['area_pct']}%")
        col3.metric("Circularité", f"{largest['circularity']:.3f}")

    # ── Images ────────────────────────────────────────────────────────────────
    st.subheader("Étapes de la segmentation")
    col_a, col_b, col_c, col_d = st.columns(4)

    with col_a:
        st.image(result.original, caption="Original", use_container_width=True, clamp=True)
    with col_b:
        st.image(result.preprocessed, caption="CLAHE amélioré", use_container_width=True, clamp=True)
    with col_c:
        st.image(result.refined_mask, caption="Masque raffiné", use_container_width=True, clamp=True)
    with col_d:
        overlay_rgb = cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB)
        st.image(overlay_rgb, caption="Superposition", use_container_width=True)

    # ── Caractéristiques ──────────────────────────────────────────────────────
    if result.features:
        st.subheader("Caractéristiques des régions détectées")
        import pandas as pd
        df = pd.DataFrame([
            {
                "Région":       f"R{f['region_id']}",
                "Aire (px)":    f["area_px"],
                "Aire (%)":     f"{f['area_pct']}%",
                "Périmètre":    f"{f['perimeter']:.1f}",
                "Circularité":  f"{f['circularity']:.4f}",
                "Centroïde":    f"{f['centroid']}",
            }
            for f in result.features
        ])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Aucune région significative détectée.")

    st.warning("⚠️ La segmentation est réalisée par traitement d'image classique (OpenCV) et n'est pas un diagnostic médical.")


# ── PAGE 4 : XAI ──────────────────────────────────────────────────────────────
def page_xai():
    st.title("💡 Explicabilité — Grad-CAM & Grad-CAM++")
    st.markdown("Visualisez les zones de l'IRM qui ont influencé la décision du modèle.")

    available_models = find_available_models()
    if not available_models:
        st.error("❌ Aucun modèle trouvé. Entraînez d'abord un modèle.")
        return

    col_params, col_upload = st.columns([1, 2])
    with col_params:
        selected_model_label = st.selectbox("Modèle", list(available_models.keys()), key="xai_model")
        method = st.radio("Méthode", ["Grad-CAM", "Grad-CAM++", "Les deux"], index=2)
        alpha  = st.slider("Transparence heatmap", 0.2, 0.8, 0.45)

    with col_upload:
        uploaded = st.file_uploader("Image IRM (.jpg, .png)", type=["jpg", "jpeg", "png"], key="xai")

    if uploaded is None:
        st.info("⬆️ Uploadez une image pour générer les explications.")
        return

    uploaded.seek(0)
    img_bgr, img_gray = load_image_from_upload(uploaded)
    img_batch = preprocess_for_model(img_bgr)

    with st.spinner("Chargement du modèle..."):
        model = get_model(available_models[selected_model_label])

    predictions = model.predict(img_batch, verbose=0)[0]
    pred_idx    = int(np.argmax(predictions))
    pred_cls    = CLASSES[pred_idx]
    pred_conf   = float(predictions[pred_idx])

    # ── Résultat principal ────────────────────────────────────────────────────
    st.markdown(f"**Prédiction :** `{pred_cls}` — Confiance : `{pred_conf:.1%}`")

    methods_to_run = []
    if method in ("Grad-CAM", "Les deux"):    methods_to_run.append(("Grad-CAM",    GradCAM))
    if method in ("Grad-CAM++", "Les deux"):  methods_to_run.append(("Grad-CAM++",  GradCAMPlusPlus))

    with st.spinner("Génération des heatmaps..."):
        results_xai = {}
        for method_name, GradCAMClass in methods_to_run:
            gc = GradCAMClass(model)
            hm, cls_idx, conf = gc.compute(img_batch)
            ov = overlay_heatmap(img_gray, hm, alpha=alpha)
            results_xai[method_name] = {"heatmap": hm, "overlay": ov}

    # ── Affichage ─────────────────────────────────────────────────────────────
    n_methods = len(results_xai)
    ncols     = 1 + 2 * n_methods
    cols      = st.columns(ncols)

    cols[0].image(img_gray, caption="Image originale", use_container_width=True, clamp=True)

    col_i = 1
    for method_name, res in results_xai.items():
        hm_color = plt.cm.jet(res["heatmap"] / 255.0)[..., :3]
        hm_color = (hm_color * 255).astype(np.uint8)
        cols[col_i].image(hm_color, caption=f"Heatmap ({method_name})", use_container_width=True)

        ov_rgb = cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB)
        cols[col_i + 1].image(ov_rgb, caption=f"Superposition ({method_name})", use_container_width=True)
        col_i += 2

    # ── Grad-CAM par classe ───────────────────────────────────────────────────
    with st.expander("🔍 Voir Grad-CAM pour toutes les classes"):
        st.write("Grad-CAM calculé pour chaque classe, indépendamment de la prédiction.")
        gc = GradCAM(model)
        cls_cols = st.columns(4)
        for i, (cls_name, col) in enumerate(zip(CLASSES, cls_cols)):
            hm, _, conf = gc.compute(img_batch, class_idx=i)
            ov_rgb = cv2.cvtColor(overlay_heatmap(img_gray, hm, alpha=alpha), cv2.COLOR_BGR2RGB)
            col.image(ov_rgb, caption=f"{cls_name}\n({conf:.1%})", use_container_width=True)

    # ── Distribution ──────────────────────────────────────────────────────────
    st.subheader("Distribution des prédictions")
    fig, ax = plt.subplots(figsize=(7, 3))
    colors_bar = [CLASS_COLORS[i] for i in range(len(CLASSES))]
    bars = ax.bar(CLASSES, predictions, color=colors_bar, edgecolor="white", linewidth=0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probabilité")
    for bar, val in zip(bars, predictions):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                f"{val:.3f}", ha="center", fontsize=9)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.info("💡 Les zones en rouge/jaune sur la heatmap indiquent les régions qui ont le plus influencé la décision du modèle.")


# ── PAGE 5 : COMPARAISON ──────────────────────────────────────────────────────
def page_comparaison():
    st.title("📊 Comparaison EfficientNet-B0 vs ResNet-50")

    available_models = find_available_models()
    efficientnet_models = {k: v for k, v in available_models.items() if "efficientnet" in k.lower()}
    resnet_models       = {k: v for k, v in available_models.items() if "resnet" in k.lower()}

    uploaded = st.file_uploader("Image IRM pour comparer les deux modèles", type=["jpg", "jpeg", "png"], key="cmp")

    if not efficientnet_models or not resnet_models:
        st.warning("⚠️ Les deux modèles (EfficientNet + ResNet) doivent être entraînés pour la comparaison.")
        st.markdown("Données théoriques des performances attendues :")
        import pandas as pd
        df = pd.DataFrame({
            "Métrique": ["Accuracy", "AUC-ROC", "Params", "Inférence"],
            "EfficientNet-B0": ["~94-96%", "~0.98", "~5.3M", "~45ms"],
            "ResNet-50":       ["~92-94%", "~0.97", "~25.6M", "~60ms"],
        })
        st.dataframe(df, use_container_width=True)
        return

    if uploaded is None:
        st.info("⬆️ Uploadez une image pour comparer les deux modèles.")
        return

    uploaded.seek(0)
    img_bgr, img_gray = load_image_from_upload(uploaded)
    img_batch = preprocess_for_model(img_bgr)

    col1, col2 = st.columns(2)
    results_cmp = {}

    for col, (label, path) in zip([col1, col2], [
        (list(efficientnet_models.keys())[0], list(efficientnet_models.values())[0]),
        (list(resnet_models.keys())[0],       list(resnet_models.values())[0])
    ]):
        with st.spinner(f"Analyse {label}..."):
            model = get_model(path)
            preds = model.predict(img_batch, verbose=0)[0]
            pred_idx  = int(np.argmax(preds))
            pred_cls  = CLASSES[pred_idx]
            pred_conf = float(preds[pred_idx])

            # Grad-CAM
            gc = GradCAM(model)
            hm, _, _ = gc.compute(img_batch)
            ov_rgb = cv2.cvtColor(overlay_heatmap(img_gray, hm), cv2.COLOR_BGR2RGB)
            results_cmp[label] = {
                "preds": preds, "pred_cls": pred_cls, "pred_conf": pred_conf, "overlay": ov_rgb
            }

        with col:
            st.subheader(label)
            st.image(ov_rgb, caption=f"Grad-CAM — {label}", use_container_width=True)
            pred_color = CLASS_COLORS[pred_idx]
            st.markdown(f"""
            <div style="background:{pred_color}22;border:2px solid {pred_color};
                        border-radius:8px;padding:1rem;text-align:center">
                <div style="color:{pred_color};font-size:1.1rem;font-weight:700">{pred_cls}</div>
                <div style="color:#666">Confiance : {pred_conf:.1%}</div>
            </div>""", unsafe_allow_html=True)

            for cls, prob in zip(CLASSES, preds):
                st.progress(float(prob), text=f"{cls}: {prob:.1%}")

    # Consensus
    st.markdown("---")
    preds_list = [v["pred_cls"] for v in results_cmp.values()]
    if len(set(preds_list)) == 1:
        st.success(f"✅ Les deux modèles sont en accord : **{preds_list[0]}**")
    else:
        st.warning(f"⚠️ Désaccord entre les modèles : {' vs '.join(preds_list)}")

    st.warning("⚠️ Ce résultat est indicatif uniquement et ne remplace pas l'avis d'un médecin.")


# ── SIDEBAR & NAVIGATION ──────────────────────────────────────────────────────
def main():
    with st.sidebar:
        st.markdown("## 🧠 Brain Tumor AI")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            ["🏠 Accueil", "🤖 Classification", "🔬 Segmentation",
             "💡 Explicabilité XAI", "📊 Comparaison"],
            label_visibility="collapsed"
        )
        st.markdown("---")
        st.markdown("""
        **Projet de Fin d'Année**  
        AIT-HRA Loubna  
        KTAMI Lamiae  
        
        Encadré par : *Mme. DAOUDI IMANE*  
        2026/2027
        """)
        st.markdown("---")
        st.caption("Dataset : Masoud Nickparvar (Kaggle)")

    pages = {
        "🏠 Accueil":           page_accueil,
        "🤖 Classification":    page_classification,
        "🔬 Segmentation":      page_segmentation,
        "💡 Explicabilité XAI": page_xai,
        "📊 Comparaison":       page_comparaison,
    }
    pages[page]()


if __name__ == "__main__":
    main()
