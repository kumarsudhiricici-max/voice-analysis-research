import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
import tempfile
import seaborn as sns
import noisereduce as nr

from extract import get_voice_features

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

plt.rcParams["figure.figsize"] = (5,3)

st.set_page_config(layout="wide")
st.title("🧠 Parkinson Detection (ML + DL Ensemble System)")

# =========================
# SAFE AUDIO LOAD
# =========================
def safe_load_audio(path):
    try:
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            return None, None
        y, sr = librosa.load(path, sr=22050)
        if y is None or len(y) == 0:
            return None, None
        return y, sr
    except:
        return None, None

# =========================
# NOISE REDUCTION
# =========================
def clean_audio(y, sr):
    try:
        return nr.reduce_noise(y=y, sr=sr)
    except:
        return y

# =========================
# DATASET
# =========================
def create_dataset(folder="audio"):
    data = []
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)

            y, sr = safe_load_audio(path)
            if y is None:
                continue

            y = clean_audio(y, sr)

            try:
                features = get_voice_features(path)
            except:
                continue

            if "healthy" in file.lower():
                features["status"] = 0
            elif "patient" in file.lower():
                features["status"] = 1
            else:
                continue

            data.append(features)

    return pd.DataFrame(data)

# =========================
# TRAIN ML MODELS
# =========================
def train_ml_models(X_train, X_test, y_train, y_test):

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Gaussian Naive Bayes": GaussianNB(),
        "SVM": SVC(probability=True),
        "KNN": KNeighborsClassifier(),
    }

    best_model, best_name, best_score = None, "", 0
    leaderboard_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        leaderboard_rows.append(
            {
                "Model": name,
                "Accuracy (%)": acc * 100,
                "Precision (%)": precision * 100,
                "Recall (%)": recall * 100,
                "F1 Score (%)": f1 * 100,
                "ROC-AUC (%)": roc_auc * 100,
            }
        )

        if acc > best_score:
            best_score = acc
            best_model = model
            best_name = name

    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(
        by=["Accuracy (%)", "F1 Score (%)", "ROC-AUC (%)"], ascending=False
    )
    leaderboard_df.reset_index(drop=True, inplace=True)

    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(best_name, "best_model_name.pkl")
    joblib.dump(leaderboard_df, "leaderboard.pkl")

    return best_model, best_name, leaderboard_df

# =========================
# BUILD DL MODELS
# =========================
def build_dl_models(input_shape):
    return {
        "CNN": tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]),
        "RNN": tf.keras.Sequential([
            tf.keras.layers.Reshape((128, 128), input_shape=input_shape),
            tf.keras.layers.SimpleRNN(64, return_sequences=False),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]),
        "LSTM": tf.keras.Sequential([
            tf.keras.layers.Reshape((128, 128), input_shape=input_shape),
            tf.keras.layers.LSTM(64, return_sequences=False),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]),
    }

# =========================
# TRAIN ALL
# =========================
def train_all(progress):

    progress.progress(10, text="📂 Creating dataset...")
    df = create_dataset()

    if df.empty:
        st.error("❌ No valid audio files")
        return

    X = df.drop("status", axis=1)
    y = df["status"]

    progress.progress(30, text="🔧 Preparing data...")
    X.fillna(0, inplace=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(X.columns.tolist(), "cols.pkl")

    progress.progress(50, text="🤖 Training ML models...")
    model, model_name, leaderboard_df = train_ml_models(X_train, X_test, y_train, y_test)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    joblib.dump(confusion_matrix(y_test, y_pred), "cm.pkl")
    joblib.dump(classification_report(y_test, y_pred, output_dict=True), "report.pkl")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    joblib.dump((fpr, tpr, auc(fpr,tpr)), "roc.pkl")

    if hasattr(model, "feature_importances_"):
        joblib.dump(model.feature_importances_, "feat_imp.pkl")

    best_row = leaderboard_df.iloc[0]
    st.success(
        f"🏆 Best Model: {model_name} | "
        f"Accuracy: {best_row['Accuracy (%)']:.2f}% | "
        f"F1: {best_row['F1 Score (%)']:.2f}%"
    )

    # DL Model
    progress.progress(70, text="🧠 Training DL model...")
    X_dl, y_dl = [], []

    for file in os.listdir("audio"):
        path = os.path.join("audio", file)
        audio, sr = safe_load_audio(path)
        if audio is None:
            continue

        audio = clean_audio(audio, sr)

        spec = librosa.feature.melspectrogram(y=audio, sr=sr)
        spec = librosa.power_to_db(spec)
        spec = np.resize(spec, (128,128))

        X_dl.append(spec)
        y_dl.append(0 if "healthy" in file else 1)

    if len(X_dl) > 0:
        X_dl = np.array(X_dl).reshape(-1,128,128,1)
        y_dl = np.array(y_dl)

        X_dl_train, X_dl_val, y_dl_train, y_dl_val = train_test_split(
            X_dl, y_dl, test_size=0.2, stratify=y_dl, random_state=42
        )

        dl_models = build_dl_models((128, 128, 1))
        dl_rows = []
        best_dl_model = None
        best_dl_name = ""
        best_dl_history = None
        best_dl_score = -1

        for dl_name, dl_model in dl_models.items():
            dl_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
            history = dl_model.fit(
                X_dl_train,
                y_dl_train,
                epochs=10,
                validation_data=(X_dl_val, y_dl_val),
                verbose=0
            )

            y_prob_dl = dl_model.predict(X_dl_val, verbose=0).ravel()
            y_pred_dl = (y_prob_dl >= 0.5).astype(int)

            acc_dl = accuracy_score(y_dl_val, y_pred_dl)
            precision_dl = precision_score(y_dl_val, y_pred_dl, zero_division=0)
            recall_dl = recall_score(y_dl_val, y_pred_dl, zero_division=0)
            f1_dl = f1_score(y_dl_val, y_pred_dl, zero_division=0)
            if len(np.unique(y_dl_val)) > 1:
                fpr_dl, tpr_dl, _ = roc_curve(y_dl_val, y_prob_dl)
                roc_auc_dl = auc(fpr_dl, tpr_dl)
            else:
                roc_auc_dl = 50.0

            dl_rows.append(
                {
                    "DL Model": dl_name,
                    "Accuracy (%)": acc_dl * 100,
                    "Precision (%)": precision_dl * 100,
                    "Recall (%)": recall_dl * 100,
                    "F1 Score (%)": f1_dl * 100,
                    "ROC-AUC (%)": roc_auc_dl * 100,
                }
            )

            if acc_dl > best_dl_score:
                best_dl_score = acc_dl
                best_dl_model = dl_model
                best_dl_name = dl_name
                best_dl_history = history.history

        dl_leaderboard_df = pd.DataFrame(dl_rows).sort_values(
            by=["Accuracy (%)", "F1 Score (%)", "ROC-AUC (%)"], ascending=False
        )
        dl_leaderboard_df.reset_index(drop=True, inplace=True)

        best_dl_model.save("cnn.h5")
        joblib.dump(best_dl_name, "best_dl_model_name.pkl")
        joblib.dump(dl_leaderboard_df, "dl_leaderboard.pkl")
        joblib.dump(best_dl_history, "history.pkl")

        best_dl_row = dl_leaderboard_df.iloc[0]
        st.success(
            f"🧠 Best DL Model: {best_dl_name} | "
            f"Accuracy: {best_dl_row['Accuracy (%)']:.2f}% | "
            f"F1: {best_dl_row['F1 Score (%)']:.2f}%"
        )

    progress.progress(100, text="✅ Training Complete")

# =========================
# TRAIN BUTTON
# =========================
st.header("🚀 Training")

if st.button("Train Model"):
    progress = st.progress(0)
    train_all(progress)

# =========================
# LOAD MODELS
# =========================
if not os.path.exists("best_model.pkl"):
    st.warning("⚠️ Train model first")
    st.stop()

ml_model = joblib.load("best_model.pkl")
model_name = joblib.load("best_model_name.pkl")
scaler = joblib.load("scaler.pkl")
cols = joblib.load("cols.pkl")
dl_model = tf.keras.models.load_model("cnn.h5")
leaderboard_df = None
dl_leaderboard_df = None
dl_model_name = "CNN"
if os.path.exists("best_dl_model_name.pkl"):
    dl_model_name = joblib.load("best_dl_model_name.pkl")

# =========================
# ML LEADERBOARD + GRAPHS
# =========================
if os.path.exists("leaderboard.pkl"):
    leaderboard_df = joblib.load("leaderboard.pkl").copy()

    st.subheader("🏆 ML Model Leaderboard")
    st.dataframe(leaderboard_df, use_container_width=True)

    with st.expander("📊 Accuracy, Precision, Recall & F1 Score", expanded=False):
        metric_cols = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
        sorted_metrics = leaderboard_df.sort_values(by="Accuracy (%)", ascending=False).reset_index(drop=True)

        x = np.arange(len(sorted_metrics))
        width = 0.2
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - 1.5 * width, sorted_metrics["Accuracy (%)"], width, label="Accuracy", color="#1f77b4")
        ax.bar(x - 0.5 * width, sorted_metrics["Precision (%)"], width, label="Precision", color="#2a9d8f")
        ax.bar(x + 0.5 * width, sorted_metrics["Recall (%)"], width, label="Recall", color="#e76f51")
        ax.bar(x + 1.5 * width, sorted_metrics["F1 Score (%)"], width, label="F1 Score", color="#6c5ce7")
        ax.set_xlabel("Model (category)")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.set_xticklabels(sorted_metrics["Model"], rotation=30, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)

# =========================
# DL LEADERBOARD + GRAPHS
# =========================
if os.path.exists("dl_leaderboard.pkl"):
    dl_leaderboard_df = joblib.load("dl_leaderboard.pkl").copy()

    st.subheader("🏅 DL Model Leaderboard")
    st.dataframe(dl_leaderboard_df, use_container_width=True)

    with st.expander("📊 DL Accuracy, Precision, Recall & F1 Score", expanded=False):
        sorted_dl_metrics = dl_leaderboard_df.sort_values(by="Accuracy (%)", ascending=False).reset_index(drop=True)

        x = np.arange(len(sorted_dl_metrics))
        width = 0.2
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - 1.5 * width, sorted_dl_metrics["Accuracy (%)"], width, label="Accuracy", color="#264653")
        ax.bar(x - 0.5 * width, sorted_dl_metrics["Precision (%)"], width, label="Precision", color="#2a9d8f")
        ax.bar(x + 0.5 * width, sorted_dl_metrics["Recall (%)"], width, label="Recall", color="#e9c46a")
        ax.bar(x + 1.5 * width, sorted_dl_metrics["F1 Score (%)"], width, label="F1 Score", color="#e76f51")
        ax.set_xlabel("DL Model (category)")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.set_xticklabels(sorted_dl_metrics["DL Model"], rotation=20, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        st.pyplot(fig)

# =========================
# CONFUSION MATRIX
# =========================
if os.path.exists("cm.pkl"):
    cm = joblib.load("cm.pkl")

    with st.expander("🔲 Confusion Matrix", expanded=False):
        st.caption("Shows correct vs incorrect predictions (counts)")

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted Label (count)")
        ax.set_ylabel("Actual Label (count)")
        st.pyplot(fig)

# =========================
# ROC CURVE
# =========================
if os.path.exists("roc.pkl"):
    fpr, tpr, roc_auc = joblib.load("roc.pkl")

    with st.expander("📈 ROC Curve", expanded=False):
        st.caption("Model performance in distinguishing classes")

        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f"AUC={roc_auc:.2f}")
        ax.set_xlabel("False Positive Rate (0-1)")
        ax.set_ylabel("True Positive Rate (0-1)")
        ax.legend()
        st.pyplot(fig)

# =========================
# FEATURE IMPORTANCE
# =========================
if os.path.exists("feat_imp.pkl"):
    imp = joblib.load("feat_imp.pkl")

    with st.expander("📊 Feature Importance", expanded=False):
        st.caption("Shows relative feature influence (unitless)")

        fig, ax = plt.subplots()
        ax.bar(range(len(imp)), imp)
        ax.set_xlabel("Feature Index (category)")
        ax.set_ylabel("Importance Score (relative, unitless)")
        st.pyplot(fig)

# =========================
# DL GRAPHS
# =========================
if os.path.exists("history.pkl"):
    hist = joblib.load("history.pkl")

    with st.expander("🧠 DL Training Performance", expanded=False):
        col1, col2 = st.columns(2)

        with col1:
            st.caption("Training vs Validation Loss")
            fig, ax = plt.subplots()
            ax.plot(hist['loss'], label="Train Loss")
            ax.plot(hist['val_loss'], label="Val Loss")
            ax.set_xlabel("Epoch (count)")
            ax.set_ylabel("Loss (binary cross-entropy)")
            ax.legend()
            st.pyplot(fig)

        with col2:
            st.caption("Training vs Validation Accuracy")
            fig, ax = plt.subplots()
            train_acc = [v * 100 for v in hist['accuracy']]
            val_acc = [v * 100 for v in hist['val_accuracy']]
            ax.plot(train_acc, label="Train Accuracy")
            ax.plot(val_acc, label="Val Accuracy")
            ax.set_xlabel("Epoch (count)")
            ax.set_ylabel("Accuracy (%)")
            ax.legend()
            st.pyplot(fig)

# =========================
# INPUT
# =========================
st.header("🎤 Upload Audio")

file = st.file_uploader(
    "Upload WAV File",
    type=["wav"],
    accept_multiple_files=False
)
st.caption("Only one WAV file can be uploaded. Maximum file size: 10 MB.")

audio_bytes = None
if file:
    if file.size > 10 * 1024 * 1024:
        st.error("❌ File size exceeds 10 MB. Please upload a smaller WAV file.")
        st.stop()
    audio_bytes = file.read()

# =========================
# PREDICTION
# =========================
if audio_bytes:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(audio_bytes)
        path = f.name

    progress = st.progress(0)

    progress.progress(10, text="📂 Loading audio...")
    y, sr = safe_load_audio(path)

    if y is None:
        st.error("Invalid audio")
        st.stop()

    y = clean_audio(y, sr)

    progress.progress(30, text="🔍 Extracting features...")
    features = get_voice_features(path)
    df = pd.DataFrame([features]).reindex(columns=cols, fill_value=0)

    progress.progress(50, text="🤖 ML prediction...")
    ml_prob = ml_model.predict_proba(scaler.transform(df))[0][1]

    progress.progress(70, text="🧠 DL prediction...")
    spec = librosa.feature.melspectrogram(y=y, sr=sr)
    spec = librosa.power_to_db(spec)
    spec = np.resize(spec, (128,128)).reshape(1,128,128,1)

    dl_prob = dl_model.predict(spec)[0][0]

    progress.progress(90, text="📊 Finalizing...")
    final = (ml_prob + dl_prob) / 2

    progress.progress(100, text="✅ Done")

    # ===== RESULT UI =====
    st.subheader("🧾 Prediction Result")

    label = "Healthy ✅" if final <= 0.5 else "Parkinson ❌"

    st.success(f"Prediction: {label}")
    st.info(f"🤖 Model Used: {model_name}")
    st.info(f"🧠 DL Model Used: {dl_model_name}")
    if leaderboard_df is not None and not leaderboard_df.empty:
        model_row = leaderboard_df[leaderboard_df["Model"] == model_name]
        if model_row.empty:
            model_row = leaderboard_df.iloc[[0]]
        model_row = model_row.iloc[0]
        st.caption(
            f"Model Performance | Accuracy: {model_row['Accuracy (%)']:.2f}% | "
            f"Precision: {model_row['Precision (%)']:.2f}% | "
            f"F1 Score: {model_row['F1 Score (%)']:.2f}%"
        )
    if dl_leaderboard_df is not None and not dl_leaderboard_df.empty:
        dl_row = dl_leaderboard_df[dl_leaderboard_df["DL Model"] == dl_model_name]
        if dl_row.empty:
            dl_row = dl_leaderboard_df.iloc[[0]]
        dl_row = dl_row.iloc[0]
        st.caption(
            f"DL Performance | Accuracy: {dl_row['Accuracy (%)']:.2f}% | "
            f"Precision: {dl_row['Precision (%)']:.2f}% | "
            f"F1 Score: {dl_row['F1 Score (%)']:.2f}%"
        )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("🤖 ML Confidence", f"{ml_prob*100:.2f}%")

    with col2:
        st.metric("🧠 DL Confidence", f"{dl_prob*100:.2f}%")

    combined_accuracy = ((ml_prob + dl_prob) / 2) * 100

    st.markdown("---")
    st.subheader("🎯 Overall Accuracy")
    st.caption("Combined confidence score using ML + Deep Learning")
    st.metric("Hybrid Accuracy", f"{combined_accuracy:.2f}%")

    # ===== VISUALS =====
    st.markdown("---")
    st.subheader("📊 Voice Analysis")

    colA, colB = st.columns(2)

    with colA:
        st.subheader("🎵 Audio Waveform")
        st.caption("Represents voice amplitude over time")

        fig, ax = plt.subplots()
        librosa.display.waveshow(y, sr=sr, ax=ax)
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude (normalized)")
        st.pyplot(fig)

    with colB:
        st.subheader("🌈 Spectrogram")
        st.caption("Shows frequency-energy distribution over time")

        fig, ax = plt.subplots()
        img = librosa.display.specshow(
            spec[0,:,:,0], sr=sr, x_axis="time", y_axis="mel", cmap="magma", ax=ax
        )
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Frequency (Mel)")
        fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Intensity (dB)")
        st.pyplot(fig)
