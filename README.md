# NASA C-MAPSS Predictive Maintenance Using Deep Learning

## 1. Project Overview

A deep learning-based predictive maintenance project that estimates the Remaining Useful Life (RUL) of simulated turbofan engines using multivariate sensor time-series data.

The project uses NASA C-MAPSS datasets FD001 and FD002 and implements a Long Short-Term Memory (LSTM) neural network using PyTorch.

The objective is to predict how many operating cycles an engine has remaining before simulated failure.

## 2. Project Objectives

- Analyse turbofan engine sensor data.
- Understand degradation patterns over operating cycles.
- Develop a sequence-based RUL prediction model.
- Evaluate generalisation across different operating conditions.
- Build a reusable engine RUL prediction pipeline.

## 3. Dataset

**Dataset:** NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS).

| Dataset | Operating Conditions | Fault Modes |
|---|---|---|
| FD001 | One | One |
| FD002 | Multiple | One |

The training datasets contain complete run-to-failure trajectories. The test datasets contain partial engine trajectories with corresponding RUL labels.

### Combined Dataset Statistics

| Dataset | Training Rows | Training Engines |
|---|---:|---:|
| FD001 | 20,631 | 100 |
| FD002 | 53,759 | 260 |
| **Combined** | **74,390** | **360** |

## 4. Data Preprocessing

1. Loaded and inspected FD001 and FD002.
2. Calculated RUL using the final observed cycle of each training engine.
3. Capped RUL targets at 125 cycles.
4. Split engines into training and validation sets.
5. Standardised features using a scaler fitted only on training data.
6. Generated sliding-window sequences of 30 cycles.
7. Used all 24 operating-setting and sensor features.

### Sequence Configuration

- Window length: 30 cycles
- Input features: 24
- Training sequences: 51,673
- Validation sequences: 12,277

## 5. Model Architecture

The final model is a two-layer LSTM regression network.

| Parameter | Value |
|---|---:|
| Input features | 24 |
| Hidden size | 64 |
| LSTM layers | 2 |
| Dropout | 0.2 |
| Output units | 1 |
| Trainable parameters | 56,385 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |

The final LSTM output is passed through a fully connected layer to estimate the engine's capped RUL.

## 6. Official Test Results

The following results are from the final selected Combined LSTM model. Metrics use capped RUL targets (maximum 125 cycles).

| Metric | FD001 | FD002 |
|---|---:|---:|
| MAE | 11.2132 | 14.7793 |
| RMSE | 14.4142 | 19.0910 |
| R² | 0.8706 | 0.8023 |
| NASA Score | 277.10 | 1676.61 |

### Interpretation

- FD001 achieved an MAE of approximately 11.21 cycles.
- FD002 achieved an MAE of approximately 14.78 cycles.
- The model performed across both single-condition and multi-condition datasets.
- FD002 remained more challenging due to its multiple operating conditions.
### Model Performance Visualization

![Final Model Performance](final_model_performance.png)
## 7. Reusable Prediction Pipeline

A reusable Python function was developed to predict RUL for an engine.

The function:

1. Accepts an engine's historical sensor readings.
2. Selects the trained 24 features.
3. Applies the saved standardisation scaler.
4. Extracts the latest 30 cycles.
5. Generates a prediction using the trained LSTM.

### Example Prediction

FD002 test engine 1:

| Measurement | Value |
|---|---:|
| Predicted RUL | 10.38 cycles |
| Actual RUL | 18 cycles |
| Absolute Error | 7.62 cycles |

## 8. Model Verification

The saved model was independently reloaded and evaluated against previously generated predictions.

| Dataset | Engines Verified |
|---|---:|
| FD001 | 100 |
| FD002 | 259 |

The maximum prediction difference was approximately 0.000004 cycles, confirming successful model reconstruction and reproducibility.

## 9. Saved Model Artifacts

The trained model and preprocessing artifacts are included in the repository:

- `combined_fd001_fd002_lstm.pth`
- `combined_fd001_fd002_scaler.pkl`
- `combined_fd001_fd002_features.pkl`
- `combined_fd001_fd002_config.json`

These files preserve the trained model and its preprocessing configuration.

## 10. Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- XGBoost
- Jupyter Notebook

## 11. Project Limitations

- The model predicts capped RUL, with a maximum target of 125 cycles.
- Predictions may be less accurate for certain engines and RUL ranges.
- Multiple operating conditions make FD002 more challenging.
- C-MAPSS is a simulated dataset and does not represent direct observations from commercial aircraft engines.
- This model is intended for research and educational purposes. It is not a certified aircraft maintenance or safety system.

## 12. Future Improvements

- Extend training and evaluation to FD003 and FD004.
- Investigate operating-condition-aware normalisation.
- Compare LSTM with Transformer-based time-series models.
- Develop an interactive RUL prediction dashboard.
- Evaluate performance using uncapped RUL targets.
- Explore uncertainty estimation for predictions.

## 13. Attribution

Dataset: NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS).

The dataset was obtained through a publicly available dataset mirror. Refer to the original dataset provider's terms and applicable licence before redistribution or commercial use.

---

**Project:** NASA C-MAPSS Predictive Maintenance  
**Model:** Combined FD001 + FD002 LSTM  
**Framework:** PyTorch
