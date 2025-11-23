# Real Estate ML Challenge — Core Track

This repository contains three Jupyter notebooks implementing the full end-to-end machine learning workflow for the MedLaunch Concepts Real Estate ML Challenge. The workflow includes exploratory data analysis, model development with cloud-based hyperparameter tuning, and real-time deployment using AWS SageMaker.

## 01_EDA_and_Features.ipynb — Exploratory Data Analysis & Feature Engineering
### Purpose

This notebook establishes a clear understanding of the dataset and prepares the feature set used in all downstream modeling tasks.

### Key Components

- Data quality checks
Missing values, outliers, data types, skewness, and distribution properties.
- Exploratory analysis
Visualizations of price distribution, correlations, neighborhood patterns, square-footage relationships, and categorical feature behavior.
- Feature engineering
    - One-hot encoding for categorical columns
    - Standardization of numeric fields
    - Identification of predictive features
    - Creation of cleaned dataset: `homes_processed_for_hpo.csv`

This notebook ends with a dataset ready for hyperparameter tuning in Part 3.

## 03_Value_Prediction.ipynb — Model Training & Automatic Model Tuning
### Purpose

Train machine learning models to predict property values and identify the best model using AWS SageMaker Automatic Model Tuning (HPO).

### Models Included

- Random Forest Regressor

- Lasso Regression

- Neural Network (MLPRegressor)

### Highlights

- Uses a unified training script (train_script.py) that supports all three models with configurable hyperparameters.
- Preprocessing pipeline includes:
    - Imputation
    - Standard scaling
    - One-hot encoding
    - Cross-validated RMSE evaluation
- Hyperparameter tuning implemented for all models via SageMaker HyperparameterTuner.
- Automatic extraction of best-performing model artifact from S3.
- A comparison file (`model_comparison.csv`) summarizing all experiment results.

The best model identified in this notebook is used for deployment in Part 5.

## 05_Model_Deployment.ipynb — Real-Time Deployment on AWS SageMaker
### Purpose

Deploy the best model as a real-time inference endpoint on AWS SageMaker.

1. Deployment Workflow
- Model Registration
- Loads best model artifact from S3
- Creates a SageMaker SKLearnModel instance
- Packages the preprocessed pipeline + regressor

2. Endpoint Configuration
- Deploys to ml.t2.medium (free-tier eligible)
- Uses a prediction script embedded in the model object
- Ensures endpoint remains live for grading

3. Real-Time Prediction
- Sends property features as JSON
- Receives predicted value and latency measurement
- Tests performed on 5 different property samples

4. Documentation
- Includes deployment logs
- Includes instructions and endpoint name for graders
- Supports reproducible re-deployment

This notebook completes the cloud MLOps flow required for the Core Track.

## Additional Deliverables

`model_comparison.csv`
- Summary of all trained models and evaluation metrics.

`requirements.txt`
- Minimal set of packages required to reproduce the notebooks.

`Screenshots PDF`
- SageMaker Studio workspace
- Hyperparameter tuning dashboard
- Deployment console
- Inference examples

## Summary

These three notebooks form a complete machine learning workflow:

1. 01_EDA_and_Features: Understand and prepare data

2. 03_Value_Prediction: Build and tune ML models using SageMaker

3. 05_Model_Deployment: Deploy the best model to a live endpoint

The final result is a fully operational cloud-based valuation model accessible through direct real-time inference.