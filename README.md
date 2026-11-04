# Cancer AI Streamlit Research Demo

One Streamlit webpage with three isolated portals and three separate models:

1. **Brain MRI model:** binary brain MRI classification, `Tumor` or `No tumor`.
2. **Breast pathology model:** BreaKHis microscope-image classification, `Malignant` or `Benign`.
3. **Measurement model:** typed numeric breast cell measurements, `Malignant` or `Benign`. It has no image or file upload.

The two convolutional image models are initialized and trained from scratch. The measurement model is a separate standardized logistic-regression pipeline. Each runs only in its matching portal. Results and the included cause/treatment notes are for education and research, not diagnosis or patient care.

## Current held-out research results

- **Brain MRI:** 92.7% accuracy, 91.4% tumor sensitivity, and 94.0% no-tumor specificity on 1,816 images. The dataset does not document patient-level separation.
- **BreaKHis pathology:** 77.5% accuracy, 80.4% malignant sensitivity, and 70.8% benign specificity on 1,423 images from 17 held-out cases.
- **WDBC measurements:** 95.6% accuracy, 97.6% malignant sensitivity, and 91.1% malignant precision on one stratified 114-record holdout.

These are single research splits and are not clinical validation. Metrics are saved in the corresponding `models/*/*_metrics.json` or metadata JSON files.

## Datasets

### 1. Brain MRI tumor/no-tumor dataset already on your computer

- Local folder: `/Users/user/AI_Cancer_Analysis/Dataset`
- Expected layout: `Training/no tumor`, `Training/tumor`, `Testing/no tumor`, `Testing/tumor`.
- The dataset README lists 8,277 training images and 1,816 testing images.
- Its source note says tumor images include material from the [Mendeley brain tumor MRI dataset](https://data.mendeley.com/datasets/w4sw3s9f59/1), plus independently collected no-tumor images.
- The README does not document patient-level separation, so test results should be treated as an academic estimate only.

### 2. Breast dataset already on your computer: BreaKHis

- Image root: `/Users/user/AI_Cancer_Analysis/archive/BreaKHis_v1`
- Split files: `/Users/user/AI_Cancer_Analysis/breast_cancer/train_split.csv` and `test_split.csv`.
- The local data has 7,909 unique PNG microscope images from 65 training cases and 17 held-out test cases. The training script deduplicates repeated CSV rows and checks that cases do not cross the train/test split.
- Labels are benign and malignant. These are **histopathology microscope images**, not mammograms or X-rays. The breast portal therefore accepts only confirmed pathology images.
- Dataset information: [BreaKHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/).

### 3. Measurement dataset for the data-only portal

- Dataset: [Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic), loaded from scikit-learn's bundled copy.
- It has 569 records, 30 numeric features, and benign/malignant labels. The features describe cell nuclei measured from digitized fine-needle-aspirate images; they are not symptoms, blood tests, or general health measurements.
- The form accepts those 30 numeric fields only. It does not upload or process images or files.

## Project layout

```text
app.py                              One Streamlit front end
training/train_brain_mri.py         Train the binary brain MRI CNN
training/train_breast_pathology.py  Train the BreaKHis CNN
training/fit_image_filters.py      Calibrate each image portal's compatibility screen
training/train_wdbc.py              Train the structured-data model
models/brain_mri/                   Brain MRI model and evaluation output
models/breast_pathology/            BreaKHis model and evaluation output
models/data_based/                  WDBC model and feature metadata
```

Raw datasets stay in their existing folders and are not copied into the deployable project. Training writes model artifacts into this project's `models/` folders.

## Training steps

Use Python 3.12 and install the project dependencies:

```bash
cd /Users/user/Documents/Codex/2026-11-04/we-ha/outputs/cancer_ai_streamlit
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train each model separately:

```bash
python training/train_brain_mri.py \
  --dataset-root "/Users/user/AI_Cancer_Analysis/Dataset"

python training/train_breast_pathology.py \
  --images-root "/Users/user/AI_Cancer_Analysis/archive/BreaKHis_v1" \
  --train-csv "/Users/user/AI_Cancer_Analysis/breast_cancer/train_split.csv" \
  --test-csv "/Users/user/AI_Cancer_Analysis/breast_cancer/test_split.csv"

python training/train_wdbc.py
```

After both image models finish training, calibrate their image compatibility screens from the matching training images:

```bash
python training/fit_image_filters.py \
  --portal brain \
  --model models/brain_mri/brain_binary.keras \
  --dataset-root "/Users/user/AI_Cancer_Analysis/Dataset" \
  --output models/brain_mri/brain_mri_image_filter.json

python training/fit_image_filters.py \
  --portal breast \
  --model models/breast_pathology/breakhis_binary.keras \
  --images-root "/Users/user/AI_Cancer_Analysis/archive/BreaKHis_v1" \
  --train-csv "/Users/user/AI_Cancer_Analysis/breast_cancer/train_split.csv" \
  --output models/breast_pathology/breakhis_image_filter.json
```

The app needs these small filter-reference JSON files alongside the trained models. The screen compares an upload's learned visual features with the portal's training images and rejects images that are too dissimilar. Its cutoff is calibrated at the 99th percentile of training-image distances.

The two image scripts create a fresh CNN with random initial weights, reserve validation examples from their training split, evaluate once on the held-out test split, and save a `.keras` model plus a metrics JSON and training log. The BreaKHis script splits validation data by case and stops if train/test cases overlap. The WDBC script records a stratified held-out evaluation, then fits the artifact on all labeled rows.

Then start the single web app:

```bash
streamlit run app.py
```

## Input filters

- **Brain MRI:** `.dcm`, `.png`, `.jpg`, or `.jpeg`. DICOM must declare MRI modality and a brain/head body-part field and is preview-only. PNG/JPEG predictions require confirmation, plausible slice dimensions/aspect ratio, a grayscale-style appearance, and a pass from the brain model's training-image compatibility screen.
- **Breast pathology:** `.png`, `.jpg`, or `.jpeg` only, plus confirmation that it is a microscope tissue image. The app requires a readable, nonblank, color-stained image at a BreaKHis source size of 700×460 or 700×456, plus a pass from the pathology model's training-image compatibility screen.
- **Measurement data:** 30 typed numeric fields constrained to the WDBC dataset's feature ranges. No image or file upload.
- Other file formats such as PDFs, spreadsheets, and archives are rejected. The image portals also ask users not to submit CT or mammogram scans because neither image model is trained for them.

PNG/JPEG files do not contain reliable medical-modality metadata. The confirmation, dimension/color checks, and embedding-based compatibility screen reduce accidental misuse, but they cannot prove that an image is an MRI rather than a visually similar CT, confirm pathology, or detect cancer with certainty. DICOM MRI metadata is checked when present. A reliable modality gate needs a separately labeled and validated MRI-vs-CT-vs-other classifier; the current datasets do not provide those negative examples. Passing the screen only means the image looks sufficiently similar to this model's training set.

## Streamlit deployment

After training, deploy this project folder from GitHub with `app.py` as the entrypoint and Python 3.12 selected. The `.keras` models are tracked by Git LFS. Do not upload the raw datasets or patient data to the public app repository. Community Cloud must receive each trained model artifact through Git LFS.

## Clinical boundary and sources

This is an academic research demonstration. Model scores do not establish cancer, exclude cancer, identify a cause, or select treatment. The app's cause/risk and treatment notes are general educational summaries that link to the [NCI brain tumor treatment page](https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq), [NCI breast cancer risk information](https://www.cancer.gov/types/breast/causes-risk-factors), and [NCI breast cancer treatment page](https://www.cancer.gov/types/breast/treatment). They are not patient-specific advice.
