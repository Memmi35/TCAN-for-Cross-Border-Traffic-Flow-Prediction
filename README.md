# TCAN for Cross-Border Traffic Flow Prediction

**Temporal Convolutional Attention Networks for Cross-Border Commuter Flow Forecasting**

This repository contains a **PyTorch** implementation of **TCAN (IJCNN 2021)**, adapted and extended for the task of predicting cross-border commuter traffic flows between Nordic countries. The original TCAN architecture has been applied to multi-sensor traffic data, incorporating temporal features like holidays, weekdays, and seasonal patterns to deliver accurate and interpretable forecasts.

<div style="text-align:center"><img src ="TCAN-IJCNN2021/TCAN.jpg" ,width=100/></div>

## Overview

The project provides a complete workflow for time series forecasting, from data preprocessing to model evaluation and visualization. It demonstrates how a state-of-the-art deep learning model can be customized for a specific real-world use case: analyzing and predicting the movement of commuters across national borders.

## Key Features

- **Cross-Border Analysis**: Specialized notebooks for Norway-Sweden, Denmark-Sweden, and Finland-Sweden traffic.
- **Multi-Sensor Support**: The architecture is designed to handle data from multiple traffic sensors simultaneously.
- **Attention Visualization**: Provides interpretable attention maps to show which historical time steps are most influential for the prediction.
- **Uncertainty Quantification**: Delivers probabilistic forecasts with 95% confidence intervals, crucial for risk assessment and planning.
- **Professional Notebooks**: A series of well-documented Jupyter notebooks guide you through the entire analysis pipeline.

## Repository Structure

The repository is organized into two main parts: the analysis notebooks at the root and the core TCAN framework inside the `TCAN-IJCNN2021` directory.

```
.
├── 01_data_preprocessing_and_splitting.ipynb    # Professional data preprocessing and feature engineering pipeline.
├── 02_norway_sweden_cross_border_evaluation.ipynb    # In-depth evaluation for Norway-Sweden traffic.
├── 03_denmark_sweden_cross_border_evaluation.ipynb   # In-depth evaluation for Denmark-Sweden traffic.
├── 04_finland_sweden_cross_border_evaluation.ipynb   # In-depth evaluation for Finland-Sweden traffic.
└── TCAN-IJCNN2021/                             # Core TCAN implementation.
    ├── model/                                  # TCAN model architecture files.
    │   ├── TCN.py                             # Core Temporal Convolutional Network.
    │   ├── Models.py                          # TCAN model definitions.
    │   └── Layers.py                          # Attention layers and sub-components.
    ├── train.py                               # Script for training new models.
    ├── evaluate.py                            # Script for evaluating trained models.
    ├── traffic_loader.py                      # Custom data loader for traffic sensor data.
    ├── experiments/                           # Contains pre-trained models.
    └── README.md                              # Original README from the TCAN authors.
```

## Cross-Border Traffic Analysis

This project focuses on analyzing traffic patterns between three pairs of Nordic countries.

### Supported Routes
- **Norway ↔ Sweden**: Bidirectional traffic flow analysis.
- **Denmark ↔ Sweden**: Commuter patterns across the Øresund Bridge and other routes.
- **Finland ↔ Sweden**: Traffic flow prediction between the two nations.

### Features Used for Prediction
- **Temporal Features**: Hour of the day, day of the week, and month.
- **Event-Based Features**: Flags for public holidays and summer months.
- **One-Hot Encoding**: Weekdays are one-hot encoded to capture weekly patterns.

## Quick Start

To get started with the analysis, follow these steps.

### 1. Data Preprocessing
Open and run the first notebook to process your raw traffic sensor data into the required format. This notebook handles feature creation, normalization, and splitting.
```bash
jupyter notebook 01_data_preprocessing_and_splitting.ipynb
```

### 2. Cross-Border Evaluation
Open any of the evaluation notebooks to see the complete analysis for a specific country pair. These notebooks load pre-trained models, run predictions, and visualize the results, including attention maps and uncertainty.
```bash
# Analyze traffic between Norway and Sweden
jupyter notebook 02_norway_sweden_cross_border_evaluation.ipynb

# Analyze traffic between Denmark and Sweden
jupyter notebook 03_denmark_sweden_cross_border_evaluation.ipynb

# Analyze traffic between Finland and Sweden
jupyter notebook 04_finland_sweden_cross_border_evaluation.ipynb
```

### 3. Training a New Model (Optional)
If you want to train a model on new data, you can use the provided `train.py` script.
```bash
cd TCAN-IJCNN2021
python train.py --dataset='your_dataset_name' --model-name='your_model_name'
```

## Data Format

The notebooks expect the input data to be in a CSV file with the following columns:
```csv
time,value,is_holiday,is_summer,hour,dow_0,dow_1,dow_2,dow_3,dow_4,dow_5,dow_6
2019-01-01 00:00:00,42,1,0,0,1,0,0,0,0,0,0
2019-01-01 01:00:00,28,1,0,1,1,0,0,0,0,0,0
...
```
- `time`: Timestamp of the reading.
- `value`: The traffic count for that hour.
- `is_holiday`, `is_summer`, `hour`, `dow_*`: Temporal features.

## Original TCAN Paper

This work is based on the original TCAN implementation by Lin et al.

> **Temporal Convolutional Attention Neural Networks for Time Series Forecasting.**  
> Yang Lin, Irena Koprinska, Mashud Rana.  
> *International Joint Conference on Neural Networks (IJCNN)*, 2021.  
> [[Paper]](https://www.researchgate.net/profile/Yang-Lin-27/publication/354797495_Temporal_Convolutional_Attention_Neural_Networks_for_Time_Series_Forecasting/links/61558599ab3c1324134c8883/Temporal-Convolutional-Attention-Neural-Networks-for-Time-Series-Forecasting.pdf)

## Citation

If you use this adapted work for cross-border traffic analysis in your research, please consider citing the original paper:

```bibtex
@inproceedings{Yang21TCAN,
    author    = {Yang Lin and Irena Koprinska and Mashud Rana},
    title     = {Temporal Convolutional Attention Neural Networks for Time Series Forecasting},
    year      = {2021},
    booktitle = {Proceedings of the IEEE International Joint Conference on Neural Networks (IJCNN)},
}
```

## Dependencies

- PyTorch (>= 1.8.0)
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- `entmax` (for sparse attention)
- Jupyter Notebook

## License

This project is licensed under the same terms as the original TCAN implementation.
