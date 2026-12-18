# Dataset Information

## Dataset

This project uses the NASA SMAP (Soil Moisture Active Passive) spacecraft telemetry anomaly detection dataset.

Source: Kaggle — Patrick Fleith

https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl

Original research repository:
https://github.com/khundman/telemanom

Research paper:
https://arxiv.org/abs/1802.04431

## Directory Structure

The extracted dataset should be placed as follows:

    data/
    ├── raw/
    │   ├── train/
    │   │   ├── S-1.npy
    │   │   └── other channel files
    │   ├── test/
    │   │   ├── S-1.npy
    │   │   └── other channel files
    │   └── labeled_anomalies.csv
    └── README.md

## Dataset Usage

- S-1 is used for the primary anomaly detection experiments.
- Additional channels are used for cross-channel evaluation.
- labeled_anomalies.csv contains expert-provided anomaly intervals.

## Setup Instructions

1. Download the dataset from the Kaggle link above.
2. Extract the downloaded archive.
3. Place training .npy files inside data/raw/train/.
4. Place testing .npy files inside data/raw/test/.
5. Place labeled_anomalies.csv inside data/raw/.

## Attribution and Licensing

The dataset is not included in this repository. Users must obtain it from the original distribution and follow its applicable usage terms.
