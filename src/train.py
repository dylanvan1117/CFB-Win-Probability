"""
train.py
Trains XGBoost win-probability classifier and logistic regression baseline.
Train: 2015-2021  |  Test: 2022-2023

Usage:
    python src/train.py
    TUNE_XGB=1 python src/train.py   # run hyperparameter search first
"""

import json, os, warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FEATURES_PATH   = os.path.join(os.path.dirname(__file__), "..", "data", "features.csv")
MODEL_PATH      = os.path.join(os.path.dirname(__file__), "..", "models", "win_prob_model.pkl")
METADATA_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "model_metadata.json")
CALIB_PLOT_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "calibration_plot.png")

TRAIN_SEASONS = list(range(2015, 2022))
TEST_SEASONS  = [2022, 2023]

MODEL_FEATURES = [
    "score_diff", "seconds_remaining", "down", "yards_to_go", "yard_line",
    "is_home_team", "quarter", "score_diff_squared", "time_x_score",
]
TARGET = "did_home_team_win"


def load_splits(path):
    df = pd.read_csv(path)
    train = df[df["season"].isin(TRAIN_SEASONS)]
    test  = df[df["season"].isin(TEST_SEASONS)]
    X_train, y_train = train[MODEL_FEATURES].values, train[TARGET].values
    X_test,  y_test  = test[MODEL_FEATURES].values,  test[TARGET].values
    print(f"Train: {len(X_train):,} plays | Test: {len(X_test):,} plays")
    return X_train, y_train, X_test, y_test


def build_xgb():
    return XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
        gamma=1.0, reg_lambda=1.5, eval_metric="logloss",
        use_label_encoder=False, random_state=42, n_jobs=-1,
    )


def build_logreg():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])


def tune_xgb(X_train, y_train):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    param_grid = {"max_depth": [4, 5], "learning_rate": [0.05, 0.1], "n_estimators": [300, 400]}
    best_score, best_params = -float("inf"), {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    total = 8
    i = 0
    for md in param_grid["max_depth"]:
        for lr in param_grid["learning_rate"]:
            for ne in param_grid["n_estimators"]:
                i += 1
                clf = XGBClassifier(max_depth=md, learning_rate=lr, n_estimators=ne,
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                    gamma=1.0, reg_lambda=1.5, eval_metric="logloss",
                    use_label_encoder=False, random_state=42, n_jobs=-1)
                auc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc").mean()
                print(f"  [{i}/{total}] md={md} lr={lr} ne={ne} -> AUC={auc:.4f}")
                if auc > best_score:
                    best_score, best_params = auc, {"max_depth": md, "learning_rate": lr, "n_estimators": ne}
    print(f"\nBest CV params: {best_params}  (AUC={best_score:.4f})")
    return XGBClassifier(**best_params, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=20, gamma=1.0, reg_lambda=1.5, eval_metric="logloss",
        use_label_encoder=False, random_state=42, n_jobs=-1)


def evaluate(name, model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    brier  = brier_score_loss(y_test, y_prob)
    print(f"\n{name}\n  AUC-ROC: {auc:.4f}  |  Brier: {brier:.4f}")
    return {"auc": round(auc, 4), "brier": round(brier, 4), "y_prob": y_prob}


def plot_calibration(results, y_test, save_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, info in results.items():
        CalibrationDisplay.from_predictions(y_test, info["y_prob"], n_bins=15, name=name, ax=ax)
    ax.set_title("Calibration Curve - Win Probability Model")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nCalibration plot saved to {save_path}")


def print_importances(model):
    pairs = sorted(zip(MODEL_FEATURES, model.feature_importances_), key=lambda x: x[1], reverse=True)
    print("\nFeature importances (XGBoost):")
    for feat, imp in pairs:
        print(f"  {feat:<22} {imp:.4f}  {'x' * int(imp * 200)}")


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("=" * 60)
    print("CFB Win Probability - Model Training")
    print("=" * 60)

    X_train, y_train, X_test, y_test = load_splits(FEATURES_PATH)

    if os.environ.get("TUNE_XGB", "0") == "1":
        print("\nRunning hyperparameter search ...")
        xgb_model = tune_xgb(X_train, y_train)
    else:
        print("\nUsing default XGBoost hyperparameters (set TUNE_XGB=1 to search)")
        xgb_model = build_xgb()

    print("\nTraining XGBoost ...")
    xgb_model.fit(X_train, y_train)
    print("Training Logistic Regression baseline ...")
    lr_model = build_logreg()
    lr_model.fit(X_train, y_train)

    results = {
        "XGBoost":             evaluate("XGBoost",             xgb_model, X_test, y_test),
        "Logistic Regression": evaluate("Logistic Regression", lr_model,  X_test, y_test),
    }
    plot_calibration(results, y_test, CALIB_PLOT_PATH)
    print_importances(xgb_model)

    joblib.dump(xgb_model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    metadata = {
        "model_features": MODEL_FEATURES,
        "train_seasons": TRAIN_SEASONS, "test_seasons": TEST_SEASONS,
        "n_train": len(X_train), "n_test": len(X_test),
        "xgb_auc": results["XGBoost"]["auc"], "xgb_brier": results["XGBoost"]["brier"],
        "lr_auc": results["Logistic Regression"]["auc"], "lr_brier": results["Logistic Regression"]["brier"],
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {METADATA_PATH}")

    print("\n" + "=" * 60)
    print("MODEL CARD")
    print("=" * 60)
    print(f"  AUC-ROC (XGB):      {results['XGBoost']['auc']:.4f}")
    print(f"  Brier score (XGB):  {results['XGBoost']['brier']:.4f}")
    print(f"  AUC-ROC (LR):       {results['Logistic Regression']['auc']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
