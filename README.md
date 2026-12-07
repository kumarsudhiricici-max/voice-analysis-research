# Voice Analysis Research

This repository contains the source code supplied for a research-oriented Streamlit application for exploratory voice analysis using acoustic features and machine-learning/deep-learning models.

**Repository:** https://github.com/kumarsudhiricici-max/voice-analysis-research

## Scope

The supplied application includes:

- Acoustic feature extraction using Praat through `praat-parselmouth`.
- Voice measurements including fundamental-frequency, jitter, shimmer, HNR and NHR features.
- Classical machine-learning classifiers.
- CNN, RNN and LSTM model definitions for spectrogram-based experiments.
- A Streamlit interface for model training, evaluation visualizations and WAV-file prediction.

## Important: dataset is not included

Audio recordings, feature datasets, trained model files, cached results and generated artifacts have intentionally been excluded from this public source-code package. The source archive supplied for preparation contained audio files, but their original provenance and redistribution permissions were not established. Do not add those recordings to this public repository unless you have verified the dataset licence, participant consent and any applicable ethics/privacy requirements.

To run the training workflow, obtain a dataset that you are authorized to use and arrange it locally as follows:

```text
audio/
├── healthy-1.wav
├── healthy-2.wav
├── patient-1.wav
└── patient-2.wav
```

The current application assigns labels from filenames: names containing `healthy` are assigned class `0`; names containing `patient` are assigned class `1`. Use only appropriately consented and correctly labelled recordings. The application expects WAV audio files.

The `audio/` directory in this repository is intentionally empty except for `.gitkeep`.

## Setup

Python 3.10 is recommended. TensorFlow 2.15 is included in the pinned dependencies.

### Windows (PowerShell)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Place your authorized WAV dataset in the local `audio/` directory before using **Train Model**. The application writes model and evaluation artifacts into its working directory during training. Those generated files are excluded from version control by `.gitignore`.

## Current implementation and research limitations

This package preserves the supplied `app.py` and `extract.py` logic; it is a source-code cleanup, not a validation or scientific correction of the methodology. Before reporting performance in a paper, review at least the following:

1. **Model selection and test-set use:** the current ML routine evaluates models on the split named `X_test` and selects the best model using that same split. This makes the reported test performance unsuitable as an unbiased final estimate. Use a validation set or cross-validation for selection and keep a separate held-out test set for final evaluation.
2. **Participant-level separation:** the current split is row-level (`train_test_split`). The code does not establish that multiple recordings from one participant are kept in a single partition. If repeated recordings exist, use participant identifiers and group-aware splitting.
3. **Deep-learning evaluation:** the DL routine selects its best model using validation accuracy. It does not create an independent DL test set in the supplied implementation.
4. **Preprocessing consistency:** `create_dataset()` computes a cleaned audio signal but passes the original file path to `get_voice_features()`. Review whether feature extraction and spectrogram generation should use the same documented preprocessing pipeline.
5. **Reproducibility:** the ML split does not specify a `random_state`; record seeds, software versions, dataset version and preprocessing parameters for repeatable experiments.
6. **Hybrid metric terminology:** do not describe an averaged prediction probability or confidence score as accuracy unless it is evaluated against independent ground-truth labels using a defined metric.
7. **Dataset provenance:** cite the original dataset and document licence, consent and ethics approvals where applicable. The supplied files do not establish the original source of the recordings.

These notes identify review requirements; they do not claim that the methodology has been corrected or independently validated.

## Medical-use disclaimer

This software is for research and educational exploration only. It is not a medical device, does not diagnose Parkinson's disease and must not be used as a substitute for assessment by a qualified healthcare professional.

## Citation

See [`CITATION.cff`](CITATION.cff) for repository citation metadata. Please cite the underlying dataset separately and cite any third-party libraries or methods used in your work.

## Licence

No software licence has been assigned in this package. Before making the repository public for reuse, choose a licence only if you have the right to license all included source code. Without an explicit licence, others generally do not receive permission to reuse, modify or redistribute the code. Also verify the provenance and licence of any code contributed by third parties.
