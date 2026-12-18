# NASA SMAP Spacecraft Telemetry Anomaly Detection

A multivariate LSTM-based time-series anomaly detection system for spacecraft telemetry using NASA's SMAP dataset.

## Project Overview

This project detects anomalous spacecraft telemetry by learning normal temporal behavior and identifying unusually large prediction errors.

The primary experiment (Experiment D) uses two telemetry features to predict the next value of one target feature. Anomalies are identified using absolute prediction residuals and a threshold calibrated on validation data.

## Architecture

1. NASA SMAP telemetry input
2. Feature selection: features 0 and 6
3. Training-only normalization
4. Sliding-window sequence generation (100 time steps)
5. LSTM-based next-step forecasting
6. Absolute prediction residual calculation
7. Validation-derived anomaly threshold (99.5th percentile)
8. Anomaly classification and evaluation

## Model Configuration

| Parameter | Value |
|---|---|
| Dataset | NASA SMAP |
| Primary channel | S-1 |
| Input features | [0, 6] |
| Prediction target | Feature 0 |
| Window size | 100 |
| Train/validation split | Chronological 80/20 |
| LSTM layers | 1 |
| Hidden size | 64 |
| Output size | 1 |
| Trainable parameters | 17,473 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 30 |
| Early stopping patience | 6 |
| Anomaly score | Absolute prediction residual |
| Threshold | 99.5th percentile of validation residuals |

## Results

### Experiment D — S-1

Results across three independent random seeds:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| F1-score | 0.6213 | 0.0058 |
| Precision | 0.8968 | 0.0236 |
| Recall | 0.4754 | 0.0018 |
| False Positive Rate | 0.00364 | 0.00090 |

The threshold is calibrated using validation residuals and frozen before evaluation against expert-labelled test anomalies.

### Additional Experiments

- Compared multivariate feature configurations against the univariate LSTM baseline.
- Experiment D outperformed Experiment A in F1-score across all three evaluated seeds on S-1.
- Evaluated five additional telemetry channels using separate per-channel training.
- Cross-channel results varied substantially, indicating that detection performance is channel-dependent.

## Repository Structure

    spacecraft-anomaly-detection/
    ├── data/
    │   └── README.md
    ├── models/
    │   ├── multivariate_d/
    │   └── reproducibility/
    ├── outputs/
    ├── results/
    │   ├── metrics/
    │   └── plots/
    ├── src/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

Generated outputs, raw datasets, processed datasets, and virtual environments are excluded from Git.

## Dataset

This project uses the NASA SMAP spacecraft telemetry anomaly detection dataset.

Dataset source:
https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl

Original research repository:
https://github.com/khundman/telemanom

Research paper:
https://arxiv.org/abs/1802.04431

The dataset is not included in this repository. Download it separately and follow the instructions in `data/README.md`.

## Setup

### 1. Clone the repository

    git clone <YOUR_GITHUB_REPOSITORY_URL>
    cd spacecraft-anomaly-detection

### 2. Create a virtual environment

    python -m venv .venv

Activate it on Windows:

    .venv\Scripts\activate

### 3. Install dependencies

    python -m pip install --upgrade pip
    pip install -r requirements.txt

Install the PyTorch build appropriate for your CPU or CUDA environment using the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

### 4. Prepare the dataset

Download and extract the NASA SMAP dataset. Follow `data/README.md` to place the training data, test data, and anomaly labels in the expected directories.

## Reproducing the Primary Experiment

Run commands from the repository root.

Prepare Experiment D data:

    python src/multivariate_d_prepare_data.py

Train the model:

    python src/multivariate_d_train.py

Run anomaly detection and evaluation:

    python src/multivariate_d_detect.py

The scripts generate intermediate data and experiment outputs locally. These generated files are excluded from Git.

The reproducibility scripts require the original Experiment A and D processed datasets for their preprocessing consistency checks. Run the corresponding original preprocessing pipelines before the reproducibility preparation script.

## Results and Visualizations

The `results/` directory contains selected evaluation artifacts:

- Anomaly detection visualization
- Actual versus predicted telemetry
- Prediction error distribution
- Experiment F1-score comparison
- Precision-recall comparison
- Cross-channel comparison
- Reproducibility metrics
- Individual run metrics

## Limitations

- Recall is approximately 0.475, meaning a substantial fraction of expert-labelled anomaly points are missed.
- Evaluation is primarily based on the SMAP dataset and S-1 channel.
- Performance varies significantly across telemetry channels.
- Additional channel experiments use separate per-channel training; this is not transfer learning.
- The project has not been validated for deployment in an operational spacecraft system.

## Technologies

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- SciPy
- Seaborn
- LSTM Networks
- Time-Series Anomaly Detection

## Acknowledgements

The dataset and original anomaly detection research are credited to their respective authors and publishers. Refer to the dataset source and original research links above for attribution and applicable usage terms.
