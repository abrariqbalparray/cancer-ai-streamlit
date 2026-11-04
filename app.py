from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "brain_model_v3.keras"
MRI_CLASSES = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
MRI_SIZE = (300, 300)

DISCLAIMER = (
    "Academic research demo only. This app is not validated for clinical use and does not provide a diagnosis. "
    "Do not upload identifiable patient images or health information."
)


st.set_page_config(
    page_title="Cancer AI Research Demo",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

with open(ROOT / "static" / "style.css", "r", encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


def html(content: str) -> None:
    st.markdown(content, unsafe_allow_html=True)


def render_hero(badge: str, title: str, description: str) -> None:
    html(f"""
    <div class="hero">
        <div class="hero-badge">{badge}</div>
        <h1 class="hero-title">{title}</h1>
        <p class="hero-description">{description}</p>
    </div>
    """)
    st.warning(DISCLAIMER, icon="⚠️")


def dicom_to_image(pixel_array: np.ndarray, photometric: str = "") -> Image.Image:
    pixels = np.asarray(pixel_array)

    # A multi-frame file is previewed at its middle frame.
    if pixels.ndim == 3 and pixels.shape[-1] not in (3, 4):
        pixels = pixels[pixels.shape[0] // 2]

    if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
        pixels = pixels[..., :3]
        if pixels.dtype != np.uint8:
            pixels = np.nan_to_num(pixels.astype(np.float32))
            low, high = np.percentile(pixels, (1, 99))
            if high <= low:
                raise ValueError("The DICOM file does not contain a viewable image.")
            pixels = np.clip((pixels - low) / (high - low), 0, 1)
            pixels = (pixels * 255).astype(np.uint8)
        return Image.fromarray(pixels)

    pixels = np.squeeze(pixels)
    if pixels.ndim != 2:
        raise ValueError("Only a 2D DICOM image or slice can be previewed.")

    pixels = np.nan_to_num(pixels.astype(np.float32))
    low, high = np.percentile(pixels, (1, 99))
    if high <= low:
        raise ValueError("The DICOM file does not contain a viewable image.")
    pixels = np.clip((pixels - low) / (high - low), 0, 1)
    if str(photometric).upper() == "MONOCHROME1":
        pixels = 1 - pixels
    return Image.fromarray((pixels * 255).astype(np.uint8), mode="L")


def read_radiology_upload(upload: Any, expected_dicom_modality: str) -> tuple[Image.Image, str | None, bool]:
    filename = upload.name.lower()
    payload = upload.getvalue()

    if filename.endswith(".dcm"):
        import pydicom

        dataset = pydicom.dcmread(BytesIO(payload))
        modality = str(getattr(dataset, "Modality", "")).upper()
        if modality != expected_dicom_modality:
            raise ValueError(
                f"This portal accepts DICOM modality {expected_dicom_modality}; "
                f"the file declares {modality or 'unknown'}."
            )
        preview = dicom_to_image(
            dataset.pixel_array,
            str(getattr(dataset, "PhotometricInterpretation", "")),
        )
        return preview, modality, True

    with Image.open(BytesIO(payload)) as source:
        if source.format not in {"PNG", "JPEG"}:
            raise ValueError("Only PNG and JPEG scan exports are accepted.")
        return source.convert("RGB"), None, False


@st.cache_resource
def load_mri_model() -> Any:
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        raise FileNotFoundError("The brain MRI model file is missing or incomplete.")
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH)


def predict_mri(image: Image.Image) -> np.ndarray:
    model = load_mri_model()
    resized = image.convert("RGB").resize(MRI_SIZE)
    batch = np.asarray(resized, dtype=np.float32) / 255.0
    scores = np.asarray(model.predict(np.expand_dims(batch, axis=0), verbose=0))[0]
    if scores.shape[0] != len(MRI_CLASSES):
        raise ValueError("The MRI model returned an unexpected number of categories.")
    return scores


def image_uploader(label: str, key: str, confirmation: str) -> tuple[Any, bool]:
    upload = st.file_uploader(
        label,
        type=["dcm", "png", "jpg", "jpeg"],
        key=f"upload_{key}",
        help="Only DICOM, PNG, and JPEG files are accepted. Do not upload patient-identifiable scans.",
    )
    confirmed = st.checkbox(confirmation, key=f"confirm_{key}")
    return upload, confirmed


def render_home() -> None:
    render_hero(
        "RESEARCH DEMONSTRATION",
        "AI <span>Cancer Analysis</span> System",
        "Three focused portals for mammogram X-rays, brain MRI, and structured measurements.",
    )

    html('<div class="section-title">Choose a portal</div>')
    columns = st.columns(3, gap="large")
    cards = [
        ("🎀", "Breast X-ray", "Mammogram upload and preview; no X-ray classifier is connected yet."),
        ("🧠", "MRI Tumor", "Research classification for confirmed brain MRI PNG/JPEG slices."),
        ("📊", "Data-Based", "A manual-measurement portal to build next."),
    ]
    for column, (icon, title, description) in zip(columns, cards):
        with column:
            html(f"""
            <div class="module-card">
                <div class="module-icon">{icon}</div>
                <div class="module-title">{title}</div>
                <div class="module-description">{description}</div>
            </div>
            """)

    st.markdown("### Upload limits")
    st.markdown(
        "- Breast portal: mammogram X-ray only (`MG` DICOM or a confirmed PNG/JPEG export).\n"
        "- MRI portal: brain MRI only (`MR` DICOM or a confirmed PNG/JPEG slice).\n"
        "- Data portal: no file upload. Other formats and image types are not accepted."
    )


def render_breast_portal() -> None:
    render_hero(
        "MAMMOGRAM X-RAY · PREVIEW ONLY",
        "Breast Cancer <span>Portal</span>",
        "Upload and preview a mammogram X-ray. No mammogram model is connected yet.",
    )
    st.info(
        "The existing breast checkpoint was trained on microscope pathology images, not mammograms, "
        "so this portal does not run it. A matching mammogram dataset and model are needed first."
    )

    upload, confirmed = image_uploader(
        "Choose one mammogram image",
        "breast",
        "I confirm this PNG/JPEG file is a mammogram X-ray.",
    )
    if not upload:
        return

    is_dicom = upload.name.lower().endswith(".dcm")
    if not is_dicom and not confirmed:
        st.info("Confirm that the PNG/JPEG is a mammogram X-ray to preview it.")
        return

    try:
        mammogram, modality, _ = read_radiology_upload(upload, "MG")
        st.image(mammogram, caption="Preview only — no cancer prediction was run.", use_container_width=True)
        if modality:
            st.caption(f"DICOM modality verified: {modality}")
        else:
            st.caption("PNG/JPEG modality cannot be verified from metadata; it is based on your confirmation.")
    except Exception as exc:
        st.error(f"This file could not be accepted as a mammogram X-ray: {exc}")


def render_mri_portal() -> None:
    render_hero(
        "BRAIN MRI · RESEARCH MODEL",
        "MRI Tumor <span>Portal</span>",
        "The existing model runs on confirmed PNG/JPEG brain MRI slices. DICOM is preview-only.",
    )
    upload, confirmed = image_uploader(
        "Choose one brain MRI image",
        "mri",
        "I confirm this PNG/JPEG file is a brain MRI slice.",
    )
    if not upload:
        return

    is_dicom = upload.name.lower().endswith(".dcm")
    if not is_dicom and not confirmed:
        st.info("Confirm that the PNG/JPEG is a brain MRI slice to continue.")
        return

    try:
        mri_image, modality, _ = read_radiology_upload(upload, "MR")
        image_col, result_col = st.columns([1, 1], gap="large")
        with image_col:
            html('<div class="section-title">Uploaded MRI</div>')
            st.image(mri_image, use_container_width=True)
            st.caption(f"DICOM modality verified: {modality}" if modality else "Raster modality is based on your confirmation.")

        with result_col:
            html('<div class="section-title">Research Model</div>')
            if is_dicom:
                st.info("DICOM MRI is preview-only; its pixel scaling has not been validated with this model.")
            elif st.button("Run MRI research model", type="primary", key="run_mri_model"):
                with st.spinner("Analyzing the MRI slice…"):
                    scores = predict_mri(mri_image)
                best_index = int(np.argmax(scores))
                html(f"""
                <div class="result-card">
                    <div class="result-label">HIGHEST SCORING MODEL CATEGORY</div>
                    <div class="result-value">{MRI_CLASSES[best_index]}</div>
                    <br>
                    <div class="result-label">MODEL SCORE</div>
                    <div class="result-value">{float(scores[best_index]) * 100:.1f}%</div>
                </div>
                """)
                st.markdown("**Model scores**")
                for class_name, score in zip(MRI_CLASSES, scores):
                    st.progress(float(np.clip(score, 0, 1)), text=f"{class_name}: {float(score) * 100:.1f}%")
                st.caption("Experimental model scores only; not a diagnosis or a patient-risk estimate.")
    except Exception as exc:
        st.error(f"This file could not be accepted as a brain MRI image: {exc}")


def render_data_portal() -> None:
    render_hero(
        "STRUCTURED MEASUREMENTS · IN PROGRESS",
        "Data-Based <span>Portal</span>",
        "A separate portal for manually entered cancer-related measurements.",
    )
    st.info(
        "This portal is a starting shell. We will define the measurements, units, labeled dataset, "
        "and model together before enabling predictions. It has no file uploader."
    )
    html('<div class="section-title">Next steps</div>')
    st.markdown(
        "1. Define the measurements and units.\n"
        "2. Match them to the labeled dataset.\n"
        "3. Train and evaluate a separate model.\n"
        "4. Add the manual-entry form."
    )


with st.sidebar:
    html("""
    <div style="text-align:center;padding:20px 5px 18px">
        <div style="font-size:44px">🧬</div>
        <h2 style="color:white;margin:0">Cancer AI Demo</h2>
        <p style="color:#94a3b8;font-size:13px">Restricted radiology inputs</p>
    </div>
    """)
    portal = st.radio(
        "Navigation",
        ["🏠 Home", "🎀 Breast X-ray", "🧠 MRI Tumor", "📊 Data-Based"],
        key="portal",
    )
    st.divider()
    st.caption("Academic demo only · No patient data")


if portal == "🏠 Home":
    render_home()
elif portal == "🎀 Breast X-ray":
    render_breast_portal()
elif portal == "🧠 MRI Tumor":
    render_mri_portal()
else:
    render_data_portal()
