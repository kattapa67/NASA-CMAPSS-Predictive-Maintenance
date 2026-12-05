# 🚀 MachHigh — Predictive Maintenance with Deep Learning

<p align="center">
  <b>Predicting the Remaining Useful Life of Turbofan Engines</b>
  <br>
  NASA C-MAPSS | PyTorch | LSTM | Streamlit
</p>

---

## 🌐 Live Dashboard

**MachHigh — Interactive Predictive Maintenance Dashboard**

[Launch MachHigh](https://machigh.streamlit.app/)

Explore engine health, predict Remaining Useful Life (RUL),
analyse sensor trends, and upload custom engine data.

---

## 📌 Project Overview

MachHigh is an end-to-end predictive maintenance project
that estimates the Remaining Useful Life (RUL) of simulated
turbofan engines using multivariate sensor time-series data.

The project combines NASA C-MAPSS FD001 and FD002 datasets
to train a Long Short-Term Memory (LSTM) regression model.

The trained model is integrated into an interactive
Streamlit dashboard for engine-level predictions.

**Objective:** Estimate how many operating cycles an engine
has remaining before simulated failure.

---

## 🛠️ Tech Stack

- Python
- PyTorch
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Jupyter Notebook

---

## 📊 Dataset

Source: NASA Commercial Modular Aero-Propulsion System
Simulation (C-MAPSS).

| Dataset | Operating Conditions | Fault Modes |
|---|---|---|
| FD001 | One | One |
| FD002 | Multiple | One |

### Combined training data

| Dataset | Training Rows | Engines |
|---|---:|---:|
| FD001 | 20,631 | 100 |
| FD002 | 53,759 | 260 |
| **Combined** | **74,390** | **360** |

Each engine is represented by operating settings and
21 sensor measurements recorded over operating cycles.

---

## ⚙️ Data Preprocessing

1. Load and combine FD001 and FD002.
2. Calculate Remaining Useful Life for training engines.
3. Cap RUL targets at 125 cycles.
4. Split engines into training and validation sets.
5. Standardise input features using a fitted scaler.
6. Generate sliding-window sequences.
7. Prepare 24 input features for LSTM training.

### Input configuration

| Parameter | Value |
|---|---:|
| Operating settings | 3 |
| Sensor features | 21 |
| Total features | 24 |
| Sequence window | 30 cycles |
| RUL target cap | 125 cycles |

---

## 🧠 Model Architecture

The final model uses a two-layer LSTM network
for sequence-based regression.

| Parameter | Value |
|---|---:|
| Model | LSTM |
| Input features | 24 |
| Hidden size | 64 |
| LSTM layers | 2 |
| Dropout | 0.2 |
| Output units | 1 |
| Trainable parameters | 56,385 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |

The final LSTM representation is passed through a fully
connected layer to estimate the engine's capped RUL.

---

## 📈 Model Evaluation

The model is evaluated separately on FD001 and FD002.

Evaluation metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² score
- NASA scoring function

The dashboard includes model performance visualisations
and actual-versus-predicted comparisons.

---

## 💻 Interactive Dashboard

MachHigh provides an interactive interface for exploring
engine health and generating predictions.

### Features

- Switch between FD001 and FD002.
- Select individual engine IDs.
- View predicted Remaining Useful Life.
- View engine health status.
- Analyse sensor trends across operating cycles.
- Upload custom engine sensor CSV files.
- Generate predictions for uploaded engine histories.
- Explore model performance metrics and plots.

### Prediction pipeline

```text
Engine Sensor Data
        |
        v
Input Validation
        |
        v
Feature Extraction
        |
        v
Saved StandardScaler
        |
        v
Latest 30-Cycle Sequence
        |
        v
Trained LSTM Model
        |
        v
Predicted Remaining Useful Life
        |
        v
MachHigh Dashboard
```

---

## 📂 Repository Structure

```text
NASA-CMAPSS-Predictive-Maintenance/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── raw/
│       ├── test_FD001.txt
│       └── test_FD002.txt
│
├── models/
│   ├── combined_fd001_fd002_config.json
│   ├── combined_fd001_fd002_features.pkl
│   ├── combined_fd001_fd002_lstm.pth
│   └── combined_fd001_fd002_scaler.pkl
│
└── results/
    ├── fd001_predictions.csv
    └── fd002_predictions.csv
```

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/kattapa67/NASA-CMAPSS-Predictive-Maintenance.git

cd NASA-CMAPSS-Predictive-Maintenance
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard

```bash
streamlit run app.py
```

---

## 🔮 Future Improvements

- Extend modelling to FD003 and FD004.
- Experiment with Transformer-based time-series models.
- Explore operating-condition-aware normalisation.
- Implement prediction uncertainty estimation.
- Improve generalisation across operating conditions.
- Add more advanced engine degradation visualisations.

---

## ⚠️ Limitations

- Predictions are capped at 125 cycles.
- FD002 contains multiple operating conditions and
  presents a more challenging prediction problem.
- NASA C-MAPSS is a simulated dataset.
- Predictions are intended for research and educational
  demonstrations, not certified aircraft maintenance
  or safety decisions.

---

## 📚 Acknowledgements

Dataset: NASA Commercial Modular Aero-Propulsion
System Simulation (C-MAPSS).

---

<p align="center">
  <b>MachHigh — Predictive Maintenance, Taking Flight. ✈️</b>
</p>
