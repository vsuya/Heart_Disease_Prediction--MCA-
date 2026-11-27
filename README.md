# Heart Disease Prediction Using Machine Learning

An end-to-end Machine Learning web application that predicts the risk of heart disease based on clinical and demographic health parameters. Built with **Python, XGBoost, Scikit-learn, and Flask**.

## Overview
Early detection of cardiovascular disease is critical for timely medical intervention. This project analyzes **1,190 patient records** across **11 clinical features** (such as age, cholesterol, resting blood pressure, chest pain type, resting ECG, and ST slope) to predict heart disease risk and display real-time probability scores through an interactive web interface.

## Key Steps & Methodology
- **Data Cleaning & Preprocessing:** Checked for missing values, encoded categorical variables, applied feature scaling, and handled class imbalance.
- **Exploratory Data Analysis (EDA):** Visualized feature distributions and correlations using Matplotlib and Seaborn (notably identifying that ~76% of heart disease patients in the dataset had asymptomatic chest pain).
- **Outlier Detection:** Applied Z-score statistical analysis (threshold > 3) to detect and handle 17 extreme outliers.
- **Model Benchmarking:** Evaluated 5 classification algorithms using cross-validation and hyperparameter tuning (Grid Search).

## Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **90.21%** | **87.88%** | **94.31%** | **90.98%** | **93.79%** |
| Random Forest | 89.36% | 86.03% | 95.12% | 90.35% | 94.75% |
| Gradient Boosting | 85.96% | 83.09% | 91.87% | 87.26% | 93.32% |
| Logistic Regression | 82.13% | 79.56% | 88.62% | 83.85% | 88.84% |
| SVM | 72.34% | 74.17% | 72.36% | 73.25% | 78.10% |

## Tech Stack
- **Language:** Python
- **ML & Data Analysis:** Scikit-learn, XGBoost, Pandas, NumPy, Matplotlib, Seaborn
- **Web Framework:** Flask, HTML/CSS

## Project Files
- `app.py` — Flask backend application for serving predictions
- `Heart.ipynb` — Complete EDA, preprocessing, and model training notebook
- `Heart.csv` — Clinical dataset (1,190 records)
- `best_xgboost_heart_model.pkl` / `.json` — Saved XGBoost model files
- `Index.html`, `Test.html` — HTML frontend templates

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/vsuya/Heart_Disease_Prediction--MCA-.git](https://github.com/vsuya/Heart_Disease_Prediction--MCA-.git)
   cd Heart_Disease_Prediction--MCA-
