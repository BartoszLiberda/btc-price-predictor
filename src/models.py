# Name: Bartosz Liberda
# Student Number: C00295791

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def train_logistic_baseline(X_train, y_train):
    # Trains the baseline Logistic Regression classifier.
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train):
    # Trains the tuned XGBoost gradient boosting classifier.
    model = XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train):
    # Trains the LightGBM gradient boosting classifier.
    model = LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model


def run_time_series_cv(model_fn, X, y, n_splits: int = 5) -> dict:
    # Evaluates a model across sequential TimeSeriesSplit folds to prevent data leakage.
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val)

        model = model_fn(X_tr_scaled, y_tr)
        preds = model.predict(X_val_scaled)
        fold_scores.append(accuracy_score(y_val, preds))

    return {
        "mean_accuracy": float(np.mean(fold_scores)),
        "std_accuracy": float(np.std(fold_scores)),
        "fold_scores": fold_scores,
    }
