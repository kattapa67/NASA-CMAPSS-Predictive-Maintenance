
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import json
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="NASA C-MAPSS Predictive Maintenance",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"

# ---------------- LOAD MODEL ARTIFACTS ----------------

with open(MODEL_DIR / "combined_fd001_fd002_config.json") as f:
    config = json.load(f)

with open(MODEL_DIR / "combined_fd001_fd002_features.pkl", "rb") as f:
    import pickle
    features = pickle.load(f)

scaler = joblib.load(MODEL_DIR / "combined_fd001_fd002_scaler.pkl")

# ---------------- MODEL ARCHITECTURE ----------------

class CombinedLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


@st.cache_resource
def load_model():
    checkpoint = torch.load(
        MODEL_DIR / "combined_fd001_fd002_lstm.pth",
        map_location="cpu",
        weights_only=False
    )

    loaded_model = CombinedLSTM(
        config["input_size"],
        config["hidden_size"],
        config["num_layers"],
        config["dropout"]
    )

    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()

    return loaded_model


model = load_model()

# ---------------- PREDICTION FUNCTION ----------------

def predict_engine(history):
    history = history.sort_values("time_cycles")

    X = history[features].values[-config["window_size"]:]

    if len(X) < config["window_size"]:
        padding = np.repeat(
            X[:1],
            config["window_size"] - len(X),
            axis=0
        )
        X = np.vstack([padding, X])

    X = scaler.transform(X).astype(np.float32)

    with torch.no_grad():
        tensor = torch.tensor(X).unsqueeze(0)
        prediction = model(tensor).item()

    return float(np.clip(prediction, 0, config["rul_cap"]))


# ---------------- LOAD TEST DATA ----------------

columns = (
    ["unit_nr", "time_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

@st.cache_data
def load_test_data(dataset):
    return pd.read_csv(
        DATA_DIR / f"test_{dataset}.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )


@st.cache_data
def load_prediction_results(dataset):
    """Load per-engine predictions and ground-truth RUL for NASA test engines."""
    return pd.read_csv(RESULTS_DIR / f"{dataset.lower()}_predictions.csv")


# ---------------- DASHBOARD UI ----------------

st.title("✈️ NASA C-MAPSS Predictive Maintenance")
st.caption("LSTM-based Remaining Useful Life Prediction System")

st.markdown(
    "Analyze engine sensor histories and estimate "
    "the remaining useful life of an aircraft engine."
)

st.divider()

dataset = st.selectbox(
    "Select dataset",
    ["FD001", "FD002"]
)

test_data = load_test_data(dataset)

engine_ids = sorted(test_data["unit_nr"].unique())

engine_id = st.selectbox(
    "Select Engine ID",
    engine_ids
)

engine_history = test_data[
    test_data["unit_nr"] == engine_id
].copy()

prediction = predict_engine(engine_history)
prediction_results = load_prediction_results(dataset)
engine_result = prediction_results.loc[
    prediction_results["engine_id"] == engine_id
]

# ---------------- PREDICTION DISPLAY ----------------

if prediction <= 20:
    status = "Critical"
elif prediction <= 50:
    status = "Warning"
else:
    status = "Healthy"

# Ground-truth RUL is available for the labelled NASA test engines.
if not engine_result.empty:
    actual_rul = float(engine_result.iloc[0]["actual_rul"])
    signed_deviation = float(prediction - actual_rul)
    absolute_error = abs(signed_deviation)
    percentage_error = (
        absolute_error / abs(actual_rul) * 100
        if actual_rul != 0 else None
    )

    st.subheader("Prediction vs Actual RUL")
    metric_cols = st.columns(5)

    metric_cols[0].metric("Predicted RUL", f"{prediction:.1f} cycles")
    metric_cols[1].metric("Actual RUL", f"{actual_rul:.1f} cycles")
    metric_cols[2].metric(
        "Deviation",
        f"{signed_deviation:+.1f} cycles",
        help="Predicted RUL − Actual RUL. Positive means overprediction; negative means underprediction."
    )
    metric_cols[3].metric("Absolute Error", f"{absolute_error:.1f} cycles")
    metric_cols[4].metric(
        "Percentage Error",
        f"{percentage_error:.2f}%" if percentage_error is not None else "N/A"
    )

    comparison_df = pd.DataFrame({
        "RUL type": ["Predicted RUL", "Actual RUL"],
        "Cycles": [prediction, actual_rul]
    }).set_index("RUL type")
    st.bar_chart(comparison_df)

    if signed_deviation > 0:
        st.warning("The model overpredicted the engine's remaining useful life.")
    elif signed_deviation < 0:
        st.info("The model underpredicted the engine's remaining useful life.")
    else:
        st.success("The prediction exactly matches the actual RUL.")
else:
    st.info(
        "Actual RUL is not available for this engine in the labelled "
        "prediction results, so deviation cannot be calculated."
    )

col1, col2 = st.columns(2)

with col1:
    st.metric("Engine Status", status)

with col2:
    st.metric(
        "Observed Cycles",
        int(engine_history["time_cycles"].max())
    )

st.divider()

# ---------------- SENSOR HISTORY ----------------

st.subheader("Engine Sensor History")

sensor = st.selectbox(
    "Select sensor to visualize",
    [f"sensor_{i}" for i in range(1, 22)]
)

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    engine_history["time_cycles"],
    engine_history[sensor]
)

ax.set_xlabel("Operating Cycle")
ax.set_ylabel(sensor)
ax.set_title(f"{sensor} Trend")
ax.grid(alpha=0.3)

st.pyplot(fig)
plt.close(fig)

# ---------------- ENGINE DATA ----------------

with st.expander("View engine sensor data"):
    st.dataframe(engine_history, use_container_width=True)

st.divider()

st.caption(
    "Model trained on NASA C-MAPSS FD001 and FD002 datasets. "
    "Predictions are estimates for research and demonstration, "
    "not certified aircraft maintenance recommendations."
)


# ================= CSV UPLOAD =================

st.divider()
st.header("Upload Your Own Engine Data")

st.write(
    "Upload a CSV containing an engine's sensor history "
    "to estimate its Remaining Useful Life."
)

uploaded_file = st.file_uploader(
    "Upload engine sensor CSV",
    type=["csv"],
    key="engine_csv"
)

if uploaded_file is not None:

    uploaded_data = pd.read_csv(uploaded_file)

    required_columns = ["time_cycles"] + features
    missing_columns = [
        col for col in required_columns
        if col not in uploaded_data.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required columns: {missing_columns}"
        )

    elif uploaded_data.empty:
        st.error("The uploaded CSV is empty.")

    else:
        try:
            uploaded_data[required_columns] = (
                uploaded_data[required_columns]
                .apply(pd.to_numeric, errors="raise")
            )

            if not np.isfinite(
                uploaded_data[required_columns].to_numpy(dtype=float)
            ).all():
                raise ValueError("CSV contains missing or infinite values.")

            if (uploaded_data["time_cycles"] < 0).any():
                raise ValueError("Operating cycles cannot be negative.")

            uploaded_data = uploaded_data.sort_values("time_cycles")

            if len(uploaded_data) < 1:
                raise ValueError("No valid engine readings found.")

            prediction = predict_engine(uploaded_data)

            st.success("Prediction completed successfully!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Remaining Useful Life",
                    f"{prediction:.1f} cycles"
                )

            with col2:
                st.metric(
                    "Observed Cycles",
                    int(uploaded_data["time_cycles"].max())
                )

            if prediction <= 20:
                st.error("Estimated status: Critical")
            elif prediction <= 50:
                st.warning("Estimated status: Warning")
            else:
                st.success("Estimated status: Healthy")

            st.subheader("Uploaded Engine Sensor History")

            sensor_choice = st.selectbox(
                "Choose sensor",
                [f"sensor_{i}" for i in range(1, 22)],
                key="uploaded_sensor"
            )

            st.line_chart(
                uploaded_data.set_index("time_cycles")[sensor_choice]
            )

            with st.expander("View uploaded data"):
                st.dataframe(uploaded_data, use_container_width=True)

        except Exception as e:
            st.error(f"Could not process CSV: {e}")



# ================= MODEL PERFORMANCE =================

st.divider()
st.header("📊 Model Performance")

st.write("Evaluation on official NASA C-MAPSS test datasets.")

fd001 = pd.read_csv(RESULTS_DIR / "fd001_predictions.csv")
fd002 = pd.read_csv(RESULTS_DIR / "fd002_predictions.csv")

def calculate_metrics(df):
    actual = df["actual_rul"]
    predicted = df["predicted_rul"]
    errors = predicted - actual

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "R²": 1 - np.sum(errors ** 2) / np.sum((actual - actual.mean()) ** 2)
    }

m1 = calculate_metrics(fd001)
m2 = calculate_metrics(fd002)

for name, metrics, df in [
    ("FD001", m1, fd001),
    ("FD002", m2, fd002)
]:
    st.subheader(name)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['MAE']:.2f} cycles")
    c2.metric("RMSE", f"{metrics['RMSE']:.2f} cycles")
    c3.metric("R²", f"{metrics['R²']:.4f}")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(df["actual_rul"], df["predicted_rul"], alpha=0.65)
    ax.plot([0, 125], [0, 125], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")
    ax.set_title(f"{name}: Actual vs Predicted RUL")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

st.caption("Evaluation results are based on 359 NASA C-MAPSS test engines.")
