# Model artifacts

The Streamlit app has one separate model artifact per portal:

- `brain_mri/brain_binary.keras` is trained on the binary tumor/no-tumor brain MRI dataset.
- `breast_pathology/breakhis_binary.keras` is trained on BreaKHis microscope images, not mammograms.
- `data_based/wdbc_pipeline.joblib` is trained on typed WDBC measurements. `wdbc_metadata.json` defines the matching fields and allowed ranges.

Training scripts create these artifacts. Do not copy a model between folders or connect it to a different portal unless its training data and input format match that portal.
