import argparse
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import joblib


def load_data(path, target_col):
    df = pd.read_csv(path)
    y = df[target_col]
    X = df.drop(columns=[target_col])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    return X, y, num_cols, cat_cols


def build_model(model_type, args):
    if model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            random_state=42,
            n_jobs=-1,
        )
    elif model_type == "lasso":
        model = Lasso(
            alpha=args.alpha,
            max_iter=5000,
            random_state=42,
        )
    elif model_type == "nn":
        model = MLPRegressor(
            hidden_layer_sizes=(args.hidden1, args.hidden2),
            activation="relu",
            solver="adam",
            learning_rate_init=args.learning_rate,
            batch_size=256,
            alpha=args.alpha,
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42,
        )
    else:
        raise ValueError("Unknown model_type")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, default="rf")
    parser.add_argument("--target-column", type=str, default="JustValue")

    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=15)
    parser.add_argument("--min-samples-split", type=int, default=2)
    parser.add_argument("--min-samples-leaf", type=int, default=1)

    parser.add_argument("--alpha", type=float, default=0.1)

    parser.add_argument("--hidden1", type=int, default=128)
    parser.add_argument("--hidden2", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.003)

    args = parser.parse_args()

    input_dir = "/opt/ml/input/data/train"
    data_path = os.path.join(input_dir, "homes_processed_for_hpo.csv")

    X, y, num_cols, cat_cols = load_data(data_path, args.target_column)

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    model = build_model(args.model_type, args)

    pipe = Pipeline([
        ("preprocess", preprocess),
        ("regressor", model),
    ])

    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    rmses = []

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe.fit(X_train, y_train)
        y_val_pred = pipe.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        rmses.append(rmse)

    mean_rmse = float(np.mean(rmses))
    print(f"VAL_RMSE: {mean_rmse}")

    pipe.fit(X, y)
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(pipe, os.path.join(model_dir, "model.joblib"))


if __name__ == "__main__":
    main()
