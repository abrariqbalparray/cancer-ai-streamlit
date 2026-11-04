# Cancer AI Streamlit Demo

A new, separate Streamlit project with three portals:

1. **Breast X-ray:** mammogram X-ray preview only. The existing breast checkpoint in the older project was trained on microscope pathology images, so it is not used here.
2. **MRI Tumor:** uses the existing brain MRI research model on confirmed PNG/JPEG MRI slices. MR DICOM files are modality-checked and previewed only.
3. **Data-Based:** a shell for manually entered measurements; the input fields and model will be added after the dataset schema is defined.

## Input restrictions

- Breast portal: `MG` DICOM, or PNG/JPEG confirmed as mammogram X-rays.
- MRI portal: `MR` DICOM, or PNG/JPEG confirmed as brain MRI slices.
- Other image types, PDFs, archives, and spreadsheets are not accepted. The data portal has no file upload.
- DICOM modality is checked. PNG/JPEG files do not contain reliable modality metadata, so the app asks the user to confirm their type.
- Do not upload real patient scans or identifiable health information. A hosted app processes uploads on its server.

## Run locally

Use Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Push this folder to a GitHub repository, connect that repository to Streamlit Community Cloud, choose `app.py` as the entrypoint, and select Python 3.12 in Advanced settings. The MRI checkpoint is stored with Git LFS; Community Cloud supports Git LFS. Keep the deployment private for the research demo and do not use patient data.

## Safety boundary

This is an academic research demo, not a clinical system. The image model's scores are not diagnoses and must not guide care. Clinical deployment would require qualified clinical, validation, privacy, and regulatory review.
