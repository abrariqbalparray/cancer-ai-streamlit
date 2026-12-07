from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageStat, UnidentifiedImageError

from image_type_filter import ImageTypeFilter


ROOT = Path(__file__).resolve().parent
MRI_MODEL_PATH = ROOT / "models" / "brain_mri" / "brain_binary.keras"
BREAST_MODEL_PATH = ROOT / "models" / "breast_pathology" / "breakhis_binary.keras"
WDBC_MODEL_PATH = ROOT / "models" / "data_based" / "wdbc_pipeline.joblib"
WDBC_METADATA_PATH = ROOT / "models" / "data_based" / "wdbc_metadata.json"
IMAGE_SIZE = (128, 128)
MIN_IMAGE_SIDE = 64
MAX_IMAGE_SIDE = 4096

DISCLAIMER = (
    "Academic research demonstration only. This app is not validated for clinical use and does not diagnose cancer "
    "or recommend treatment. Do not upload identifiable patient images or health information."
)

BREAST_EDUCATION = {
    "benign": {
        "causes": (
            "Benign means non-cancerous in this dataset. Benign breast conditions have different causes; this model "
            "cannot identify the cause of an individual finding."
        ),
        "treatment": (
            "A model score does not determine whether care is needed. Management depends on the confirmed tissue "
            "diagnosis, symptoms, and clinical context; some findings are monitored and others are treated."
        ),
    },
    "malignant": {
        "causes": (
            "Breast cancer has multiple risk factors, including age, personal or family history, inherited gene "
            "changes, and certain prior exposures. A risk factor is not proof of the cause of a particular tumor."
        ),
        "treatment": (
            "Treatment is selected after clinical diagnosis and depends on stage and tumor biomarkers. Options may "
            "include surgery, radiation, chemotherapy, hormone therapy, or targeted therapy."
        ),
    },
}

MRI_EDUCATION = {
    "no tumor": {
        "causes": (
            "This is the model's no-tumor category, not proof that the scan is normal. The model cannot explain "
            "symptoms or rule out a tumor or another condition."
        ),
        "treatment": (
            "Do not make care decisions from this result. A qualified clinician or radiologist must interpret the "
            "complete scan with the person's symptoms, history, and other tests."
        ),
    },
    "tumor": {
        "causes": (
            "The cause of most adult brain tumors is unknown. Some inherited syndromes can raise risk. This model "
            "cannot identify tumor type, cause, or grade."
        ),
        "treatment": (
            "Care depends on a confirmed tumor type and grade, location, molecular findings, and overall health. "
            "Clinician-selected options may include monitoring, surgery, radiation, chemotherapy, targeted therapy, "
            "or a clinical trial."
        ),
    },
}

MRI_SOURCE = "https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq"
BREAST_RISK_SOURCE = "https://www.cancer.gov/types/breast/causes-risk-factors"
BREAST_TREATMENT_SOURCE = "https://www.cancer.gov/types/breast/treatment"
BREAKHIS_SOURCE = "https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/"
WDBC_SOURCE = "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic"


st.set_page_config(
    page_title="Cancer AI Research Demo",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = ROOT / "static" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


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



@st.cache_resource
def load_image_type_filter() -> ImageTypeFilter:
    return ImageTypeFilter(ROOT / "models" / "image_type")


def read_raster_upload(upload: Any) -> Image.Image:
    suffix = Path(upload.name).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Only PNG or JPEG image files are accepted in this portal.")
    expected_format = "PNG" if suffix == ".png" else "JPEG"
    payload = upload.getvalue()
    try:
        with Image.open(BytesIO(payload)) as source:
            if source.format != expected_format:
                raise ValueError("The file extension does not match its PNG/JPEG contents.")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Only one still image at a time is accepted.")
            source.verify()
        with Image.open(BytesIO(payload)) as source:
            if min(source.size) < MIN_IMAGE_SIDE or max(source.size) > MAX_IMAGE_SIDE:
                raise ValueError(
                    f"Image dimensions must be between {MIN_IMAGE_SIDE} and {MAX_IMAGE_SIDE} pixels per side."
                )
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The upload is not a readable PNG or JPEG image.") from exc

    if ImageStat.Stat(image.convert("L")).stddev[0] < 2.0:
        raise ValueError("The image is blank or nearly uniform and cannot be analyzed.")
    return image


def dicom_to_image(pixel_array: np.ndarray, photometric: str = "") -> Image.Image:
    pixels = np.asarray(pixel_array)
    if pixels.ndim == 3 and pixels.shape[-1] not in (3, 4):
        pixels = pixels[pixels.shape[0] // 2]
    if pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
        pixels = pixels[..., :3]
        if pixels.dtype != np.uint8:
            pixels = np.nan_to_num(pixels.astype(np.float32))
            low, high = np.percentile(pixels, (1, 99))
            if high <= low:
                raise ValueError("The DICOM does not contain a viewable image.")
            pixels = np.clip((pixels - low) / (high - low), 0, 1)
            pixels = (pixels * 255).astype(np.uint8)
        return Image.fromarray(pixels)

    pixels = np.squeeze(pixels)
    if pixels.ndim != 2:
        raise ValueError("Only a 2D DICOM image or slice can be previewed.")
    pixels = np.nan_to_num(pixels.astype(np.float32))
    low, high = np.percentile(pixels, (1, 99))
    if high <= low:
        raise ValueError("The DICOM does not contain a viewable image.")
    pixels = np.clip((pixels - low) / (high - low), 0, 1)
    if str(photometric).upper() == "MONOCHROME1":
        pixels = 1 - pixels
    return Image.fromarray((pixels * 255).astype(np.uint8), mode="L").convert("RGB")


def read_brain_dicom(upload: Any) -> Image.Image:
    if not upload.name.lower().endswith(".dcm"):
        raise ValueError("Only an MR DICOM is accepted in this preview path.")
    import pydicom

    dataset = pydicom.dcmread(BytesIO(upload.getvalue()))
    modality = str(getattr(dataset, "Modality", "")).upper()
    if modality != "MR":
        raise ValueError(f"This portal accepts MR DICOM only; the file declares {modality or 'unknown'}.")
    body_part = str(getattr(dataset, "BodyPartExamined", "")).upper()
    if body_part and not any(token in body_part for token in ("BRAIN", "HEAD", "CRANIUM")):
        raise ValueError(f"The DICOM body-part field is {body_part}, not brain/head.")
    if not body_part:
        raise ValueError("The DICOM does not identify a brain/head body part, so it cannot pass this filter.")
    return dicom_to_image(dataset.pixel_array, str(getattr(dataset, "PhotometricInterpretation", "")))


@st.cache_resource
def load_keras_model(model_path: str) -> Any:
    path = Path(model_path)
    if not path.is_file() or path.stat().st_size < 100_000:
        raise FileNotFoundError(
            f"Model is not trained yet: {path.relative_to(ROOT)}. Run the matching training command from README.md."
        )
    import tensorflow as tf

    return tf.keras.models.load_model(path)


@st.cache_resource
def load_wdbc_model() -> tuple[Any, dict[str, Any]]:
    if not WDBC_MODEL_PATH.is_file() or not WDBC_METADATA_PATH.is_file():
        raise FileNotFoundError("The measurement model is not trained yet. Run training/train_wdbc.py.")
    model = joblib.load(WDBC_MODEL_PATH)
    metadata = json.loads(WDBC_METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def predict_image(model: Any, image: Image.Image) -> float:
    resized = image.convert("RGB").resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    prediction = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    if prediction.size != 1:
        raise ValueError("The selected portal model must return exactly one binary class score.")
    return float(np.clip(prediction[0], 0.0, 1.0))


def show_binary_result(
    positive_score: float,
    *,
    positive_label: str,
    negative_label: str,
    education: dict[str, dict[str, str]],
    source_links: list[tuple[str, str]],
    model_name: str,
) -> None:
    scores = {positive_label: positive_score, negative_label: 1.0 - positive_score}
    selected = positive_label if positive_score >= 0.5 else negative_label
    html(f"""
    <div class="result-card">
        <div class="result-label">TOP MODEL CATEGORY · {model_name.upper()}</div>
        <div class="result-value">{selected}</div>
        <div class="result-label">MODEL SCORE · NOT A PATIENT-RISK ESTIMATE</div>
        <div class="result-value">{scores[selected] * 100:.1f}%</div>
    </div>
    """)
    for label, score in scores.items():
        st.progress(float(score), text=f"{label}: {score * 100:.1f}% model score")
    education_key = selected.lower()
    notes = education.get(education_key)
    if notes is None:
        raise ValueError(f"No educational information is configured for the result category: {selected}")
    st.markdown("### General causes and treatment information")
    st.markdown(f"**Causes or risk factors:** {notes['causes']}")
    st.markdown(f"**General treatment approaches:** {notes['treatment']}")
    links = " · ".join(f"[{name}]({url})" for name, url in source_links)
    st.markdown(f"**Sources:** {links}")
    st.info("General education only. This model cannot confirm a diagnosis, cause, or suitable treatment for a person.")


def render_home() -> None:
    render_hero(
        "RESEARCH DEMONSTRATION",
        "AI <span>Cancer Analysis</span> System",
        "One Streamlit webpage, three separate models, and a strict input path for each portal.",
    )
    html('<div class="section-title">Choose a portal</div>')
    cols = st.columns(3, gap="large")
    cards = [
        ("🧠", "Brain MRI", "Binary tumor/no-tumor MRI model."),
        ("🔬", "Breast Pathology", "Benign/malignant classification for microscope tissue images."),
        ("📊", "Measurement Data", "Benign/malignant model using typed WDBC measurements; no images."),
    ]
    for col, (icon, title, description) in zip(cols, cards):
        with col:
            html(f"""
            <div class="module-card">
                <div class="module-icon">{icon}</div>
                <div class="module-title">{title}</div>
                <div class="module-description">{description}</div>
            </div>
            """)
    st.markdown("### Portal input rules")
    st.markdown(
        "- **Brain MRI:** brain/head MR DICOM preview, or brain MRI PNG/JPEG with confirmation and an image-type check.\n"
        "- **Breast pathology:** breast tissue microscopy PNG/JPEG with confirmation and an image-type check; no mammograms or DICOM.\n"
        "- **Measurement data:** 30 numeric cell-measurement fields only; no image or file upload.\n"
        "- Other file types are rejected. Raster checks reduce accidental mismatches but cannot prove medical modality or cancer status."
    )
    st.caption("The two image models and the structured-data model are trained separately and loaded only in their matching portal.")


def render_mri_portal() -> None:
    render_hero(
        "BRAIN MRI · BINARY MODEL",
        "Brain Tumor <span>Portal</span>",
        "A separate from-scratch model trained on the tumor/no-tumor MRI dataset.",
    )
    upload = st.file_uploader(
        "Choose one brain MRI scan or slice",
        type=["dcm", "png", "jpg", "jpeg"],
        key="brain_mri_upload",
        help="MR brain DICOM is preview-only. PNG/JPEG predictions require a brain MRI image-type check.",
    )
    confirmed = st.checkbox(
        "I confirm this PNG/JPEG is a brain MRI slice, not a photo, CT, X-ray, ultrasound, or pathology image.",
        key="brain_mri_confirm",
    )
    if not upload:
        return

    is_dicom = upload.name.lower().endswith(".dcm")
    try:
        if is_dicom:
            image = read_brain_dicom(upload)
        else:
            if not confirmed:
                st.info("Confirm that this is a brain MRI slice before it can be previewed or predicted.")
                return
            image = read_raster_upload(upload)
            if not load_image_type_filter().accepts(image, "brain_mri"):
                st.error("Image type could not be verified as a brain MRI slice.")
                return
            st.success("Brain MRI image type check passed.")

        image_col, result_col = st.columns([1, 1], gap="large")
        with image_col:
            st.markdown("### Uploaded brain MRI")
            st.image(image, use_container_width=True)
            st.caption(
                "DICOM modality/body-part metadata checked; preview only."
                if is_dicom else "File and brain MRI image type checked."
            )
        with result_col:
            st.markdown("### Brain MRI model")
            if is_dicom:
                st.info("DICOM is preview-only. The model was trained on PNG/JPEG exports and DICOM intensity scaling is not validated.")
                return
            if st.button("Run brain MRI research model", type="primary", key="predict_brain_mri"):
                model = load_keras_model(str(MRI_MODEL_PATH))
                score = predict_image(model, image)
                show_binary_result(
                    score,
                    positive_label="Tumor",
                    negative_label="No tumor",
                    education=MRI_EDUCATION,
                    source_links=[("NCI: Adult CNS tumor information", MRI_SOURCE)],
                    model_name="Brain MRI",
                )
    except Exception as exc:
        st.error(f"This file did not pass the brain MRI input checks: {exc}")


def render_breast_portal() -> None:
    render_hero(
        "BREAST PATHOLOGY · BreaKHis MODEL",
        "Breast Tissue <span>Portal</span>",
        "A separate model trained on benign/malignant breast microscope pathology images.",
    )
    st.info("This portal is for histopathology microscope images. It does not accept mammograms or other radiology scans.")
    upload = st.file_uploader(
        "Choose one breast pathology image",
        type=["png", "jpg", "jpeg"],
        key="breast_pathology_upload",
        help="Upload a breast tissue microscope image in PNG or JPEG format.",
    )
    confirmed = st.checkbox(
        "I confirm this is a breast microscope histopathology image, not a mammogram, MRI, photo, or other scan.",
        key="breast_pathology_confirm",
    )
    if not upload:
        st.caption(f"Dataset reference: [BreaKHis]({BREAKHIS_SOURCE})")
        return
    if not confirmed:
        st.info("Confirm that this is a breast microscope tissue image to continue.")
        return

    try:
        image = read_raster_upload(upload)
        if not load_image_type_filter().accepts(image, "breast_pathology"):
            st.error("Image type could not be verified as breast tissue microscopy.")
            return
        st.success("Breast pathology image type check passed.")
        image_col, result_col = st.columns([1, 1], gap="large")
        with image_col:
            st.markdown("### Uploaded breast tissue image")
            st.image(image, use_container_width=True)
            st.caption("File and breast pathology image type checked.")
        with result_col:
            st.markdown("### Breast pathology model")
            if st.button("Run breast pathology research model", type="primary", key="predict_breast_pathology"):
                model = load_keras_model(str(BREAST_MODEL_PATH))
                score = predict_image(model, image)
                show_binary_result(
                    score,
                    positive_label="Malignant",
                    negative_label="Benign",
                    education=BREAST_EDUCATION,
                    source_links=[
                        ("NCI: Breast cancer risk factors", BREAST_RISK_SOURCE),
                        ("NCI: Breast cancer treatment", BREAST_TREATMENT_SOURCE),
                        ("BreaKHis dataset", BREAKHIS_SOURCE),
                    ],
                    model_name="Breast pathology",
                )
    except Exception as exc:
        st.error(f"This file did not pass the breast pathology input checks: {exc}")


def render_measurement_portal() -> None:
    render_hero(
        "STRUCTURED MEASUREMENTS · WDBC MODEL",
        "Measurement <span>Portal</span>",
        "A separate model that accepts typed cell measurements only; images and files are not accepted.",
    )
    st.markdown(
        f"The Wisconsin Diagnostic Breast Cancer dataset has 30 numeric measurements computed from cell nuclei "
        f"in digitized fine-needle aspirate images ([UCI dataset details]({WDBC_SOURCE})). "
        "These are not symptoms, blood tests, or personal risk factors."
    )

    try:
        model, metadata = load_wdbc_model()
    except FileNotFoundError as exc:
        st.warning(str(exc))
        st.code("python training/train_wdbc.py", language="bash")
        return

    features = metadata["features"]
    ranges = metadata["feature_ranges"]
    values: dict[str, float] = {}
    groups = [features[:10], features[10:20], features[20:30]]
    group_titles = ["Mean measurements", "Standard error measurements", "Worst measurements"]
    with st.form("wdbc_measurement_form"):
        st.caption("Example defaults are training-set medians. Replace them with measurements from a compatible report.")
        cols = st.columns(3, gap="medium")
        for col, title, group in zip(cols, group_titles, groups):
            with col:
                st.markdown(f"#### {title}")
                for feature in group:
                    limits = ranges[feature]
                    values[feature] = st.number_input(
                        feature.replace(" ", " ").title(),
                        min_value=float(limits["min"]),
                        max_value=float(limits["max"]),
                        value=float(limits["median"]),
                        step=0.01,
                        format="%.5f",
                        help=f"Allowed dataset range: {limits['min']:.5g} to {limits['max']:.5g}.",
                    )
        submitted = st.form_submit_button("Run measurement research model", type="primary")

    if not submitted:
        return

    row = pd.DataFrame([[values[name] for name in features]], columns=features)
    scores = model.predict_proba(row)[0]
    class_names = metadata["label_names"]
    best_index = int(np.argmax(scores))
    selected = class_names[str(model.classes_[best_index])].lower()
    st.markdown("### Structured-data model result")
    st.markdown(f"**Top model category:** {selected.title()} · {scores[best_index] * 100:.1f}% model score")
    for class_id, score in zip(model.classes_, scores):
        label = class_names[str(class_id)].title()
        st.progress(float(score), text=f"{label}: {float(score) * 100:.1f}% model score")
    notes = BREAST_EDUCATION[selected]
    st.markdown("### General causes and treatment information")
    st.markdown(f"**Causes or risk factors:** {notes['causes']}")
    st.markdown(f"**General treatment approaches:** {notes['treatment']}")
    st.markdown(
        f"**Sources:** [NCI: Breast cancer risk factors]({BREAST_RISK_SOURCE}) · "
        f"[NCI: Breast cancer treatment]({BREAST_TREATMENT_SOURCE}) · [UCI WDBC]({WDBC_SOURCE})"
    )
    st.info("The score is a dataset-classification result, not a diagnosis or a person's probability of cancer.")


with st.sidebar:
    html("""
    <div style="text-align:center;padding:20px 5px 18px">
        <div style="font-size:44px">🧬</div>
        <h2 style="color:white;margin:0">Cancer AI Demo</h2>
        <p style="color:#94a3b8;font-size:13px">Three isolated model portals</p>
    </div>
    """)
    portal = st.radio(
        "Navigation",
        ["🏠 Home", "🧠 Brain MRI", "🔬 Breast Pathology", "📊 Measurement Data"],
        key="portal",
    )
    st.divider()
    st.caption("Research only · No identifiable patient data")


if portal == "🏠 Home":
    render_home()
elif portal == "🧠 Brain MRI":
    render_mri_portal()
elif portal == "🔬 Breast Pathology":
    render_breast_portal()
else:
    render_measurement_portal()
