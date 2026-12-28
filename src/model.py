"""Candidate classifiers and evaluation helpers.

All candidates sit behind the same interface (fit / predict) and are compared
on validation actors only; the test actors are touched once, for the winner.
Neutral has half as many recordings as every other emotion (it has no
"strong" intensity), so class weighting is used where the estimator
supports it.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import LABELS


def candidates(seed: int = 42) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                               random_state=seed)),
        "svm_rbf": make_pipeline(
            StandardScaler(),
            SVC(C=10.0, gamma="scale", class_weight="balanced",
                random_state=seed)),
        "random_forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256, 128), alpha=0.01,
                          max_iter=500, early_stopping=True,
                          random_state=seed)),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, random_state=seed),
    }


def evaluate(y_true, y_pred) -> dict:
    report = classification_report(y_true, y_pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            } for label in LABELS
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "confusion_labels": LABELS,
    }
