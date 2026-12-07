# Implementation overview and review notes

## Source files

- `app.py`: Streamlit application, dataset loading, ML/DL training, plots and uploaded-WAV prediction.
- `extract.py`: Praat/Parselmouth acoustic feature extraction.

## Acoustic features extracted

The supplied extraction function calculates mean, maximum and minimum pitch; local jitter, absolute jitter, RAP and PPQ; local shimmer, shimmer in dB, APQ3, APQ5 and APQ11; harmonic-to-noise ratio (HNR); and a derived noise-to-harmonics ratio (NHR).

## Model families in the supplied application

Classical ML: Logistic Regression, Random Forest, Gradient Boosting, Decision Tree, Gaussian Naive Bayes, SVM and K-nearest neighbours.

Deep learning: CNN, SimpleRNN and LSTM models operating on resized mel-spectrogram representations.

## Interpretation caution

The repository preserves the submitted implementation. Its current split and model-selection logic should not be treated as a validated clinical or research evaluation protocol. Refer to the limitations in the main README and revise the experimental design before using performance values as final research evidence.
