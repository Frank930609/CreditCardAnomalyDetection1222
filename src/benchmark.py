"""Leak-free benchmark of 10 fraud/anomaly detection algorithms on creditcard.csv."""

import copy
import json
import math
import os
import random
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
DATA_PATH = r"D:\期末報告資料夾\creditcard.csv"
RESULTS_CSV = r"D:\期末報告資料夾\results.csv"
DETAILS_JSON = r"C:\Users\User\.gemini\antigravity-cli\brain\5764dae8-4ffc-442b-a178-0f75bfd90ee7\scratch\benchmark_details.json"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def evaluate_predictions(
    name: str,
    category: str,
    learning_type: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    train_time: float,
    infer_time: float,
    note: str = "",
) -> dict:
    threshold = find_best_f1_threshold(y_val, val_scores)
    y_pred = (test_scores >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_test, test_scores))
    roc_auc = float(roc_auc_score(y_test, test_scores))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test, y_pred).ravel()]

    row = {
        "model": name,
        "category": category,
        "learning_type": learning_type,
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "f1": round(f1, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "threshold_val": round(threshold, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "train_time_sec": round(train_time, 3),
        "infer_time_sec": round(infer_time, 4),
        "note": note,
    }
    print(
        f"  -> {name:28s} | PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} "
        f"| F1={f1:.4f} (P={prec:.4f}, R={rec:.4f}) "
        f"| train={train_time:.2f}s | infer={infer_time:.3f}s",
        flush=True,
    )
    return row


class FraudMLP(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FraudAutoencoder(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 20),
            nn.ReLU(),
            nn.Linear(20, 10),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, in_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    pos_weight_val: float,
    epochs: int = 20,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    set_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = FraudMLP(X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_val, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    best_pr = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience = 5
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).numpy()
        val_pr = average_precision_score(y_val, val_probs)
        if val_pr > best_pr:
            best_pr = val_pr
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_scores = torch.sigmoid(model(X_val_t)).numpy()
    t1 = time.perf_counter()
    with torch.no_grad():
        test_scores = torch.sigmoid(model(X_test_t)).numpy()
    infer_time = time.perf_counter() - t1

    return val_scores, test_scores, train_time, infer_time, best_epoch


def train_autoencoder(
    X_train_normal: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 20,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    set_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    model = FraudAutoencoder(X_train_normal.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    ds = TensorDataset(torch.tensor(X_train_normal, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    X_val_norm_t = torch.tensor(X_val[y_val == 0], dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience = 5
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for (xb,) in loader:
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            recon_val = model(X_val_norm_t)
            val_loss = float(criterion(recon_val, X_val_norm_t).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_recon = model(X_val_t)
        val_scores = ((X_val_t - val_recon) ** 2).mean(dim=1).numpy()

    t1 = time.perf_counter()
    with torch.no_grad():
        test_recon = model(X_test_t)
        test_scores = ((X_test_t - test_recon) ** 2).mean(dim=1).numpy()
    infer_time = time.perf_counter() - t1

    return val_scores, test_scores, train_time, infer_time, best_epoch


def main():
    set_seed(SEED)
    print(f"Loading dataset: {DATA_PATH}", flush=True)
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["Class"].to_numpy(dtype=np.int64)

    # Strict leak-free stratified split: 68% train / 12% val / 20% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15, stratify=y_trainval, random_state=SEED
    )

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    scale_pos_weight = n_neg / n_pos

    split_info = {
        "total_rows": int(len(df)),
        "total_fraud": int(y.sum()),
        "train_rows": int(len(y_train)),
        "train_fraud": n_pos,
        "val_rows": int(len(y_val)),
        "val_fraud": int(y_val.sum()),
        "test_rows": int(len(y_test)),
        "test_fraud": int(y_test.sum()),
        "scale_pos_weight": round(scale_pos_weight, 4),
    }
    print(f"Split info: {split_info}", flush=True)

    # Fit scaler strictly on X_train (with log1p on Amount column)
    amt_idx = feature_cols.index("Amount")

    def log_amt(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:, amt_idx] = np.log1p(np.clip(out[:, amt_idx], 0.0, None))
        return out

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(log_amt(X_train))
    X_val_sc = scaler.transform(log_amt(X_val))
    X_test_sc = scaler.transform(log_amt(X_test))

    results = []
    print("\nRunning 10 algorithms...", flush=True)

    # 01 Logistic Regression
    print("[01/10] Logistic Regression", flush=True)
    lr = LogisticRegression(
        C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=SEED
    )
    t0 = time.perf_counter()
    lr.fit(X_train_sc, y_train)
    train_time = time.perf_counter() - t0
    val_scores = lr.predict_proba(X_val_sc)[:, 1]
    t1 = time.perf_counter()
    test_scores = lr.predict_proba(X_test_sc)[:, 1]
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "01 Logistic Regression", "Statistical/Linear", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            "StandardScaler+log1p(Amount), class_weight=balanced",
        )
    )

    # 02 Gaussian Naive Bayes
    print("[02/10] Gaussian Naive Bayes", flush=True)
    gnb = GaussianNB()
    t0 = time.perf_counter()
    gnb.fit(X_train_sc, y_train)
    train_time = time.perf_counter() - t0
    val_scores = gnb.predict_proba(X_val_sc)[:, 1]
    t1 = time.perf_counter()
    test_scores = gnb.predict_proba(X_test_sc)[:, 1]
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "02 Gaussian Naive Bayes", "Statistical/Linear", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            "StandardScaler+log1p(Amount)",
        )
    )

    # 03 Random Forest
    print("[03/10] Random Forest", flush=True)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    t0 = time.perf_counter()
    rf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    val_scores = rf.predict_proba(X_val)[:, 1]
    t1 = time.perf_counter()
    test_scores = rf.predict_proba(X_test)[:, 1]
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "03 Random Forest", "Tree-based", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            "n_estimators=200, max_depth=16, balanced_subsample",
        )
    )

    # 04 XGBoost
    print("[04/10] XGBoost", flush=True)
    xgb_clf = XGBClassifier(
        tree_method="hist",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        n_jobs=-1,
        random_state=SEED,
    )
    t0 = time.perf_counter()
    xgb_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    train_time = time.perf_counter() - t0
    val_scores = xgb_clf.predict_proba(X_val)[:, 1]
    t1 = time.perf_counter()
    test_scores = xgb_clf.predict_proba(X_test)[:, 1]
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "04 XGBoost", "Tree-based", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            f"hist, scale_pos_weight={scale_pos_weight:.1f}, best_iter={xgb_clf.best_iteration}",
        )
    )

    # 05 LightGBM
    print("[05/10] LightGBM", flush=True)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    t0 = time.perf_counter()
    lgb_clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    train_time = time.perf_counter() - t0
    val_scores = lgb_clf.predict_proba(X_val)[:, 1]
    t1 = time.perf_counter()
    test_scores = lgb_clf.predict_proba(X_test)[:, 1]
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "05 LightGBM", "Tree-based", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            f"scale_pos_weight={scale_pos_weight:.1f}, best_iter={lgb_clf.best_iteration_}",
        )
    )

    # 06 KNN (top 10 features selected strictly on X_train/y_train correlation)
    print("[06/10] KNN", flush=True)
    corrs = np.abs(
        [np.corrcoef(X_train_sc[:, i], y_train)[0, 1] for i in range(X_train_sc.shape[1])]
    )
    top10_idx = np.argsort(corrs)[::-1][:10]
    top10_names = [feature_cols[i] for i in top10_idx]
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance", algorithm="kd_tree", n_jobs=-1)
    t0 = time.perf_counter()
    knn.fit(X_train_sc[:, top10_idx], y_train)
    train_time = time.perf_counter() - t0
    val_scores = knn.predict_proba(X_val_sc[:, top10_idx])[:, 1]
    t1 = time.perf_counter()
    test_scores = knn.predict_proba(X_test_sc[:, top10_idx])[:, 1]
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "06 KNN", "Distance/Density", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            f"k=5, kd_tree, train-top10={','.join(top10_names)}",
        )
    )

    # 07 Local Outlier Factor (unsupervised, fit on deterministic 50,000 normal train subsample)
    print("[07/10] Local Outlier Factor", flush=True)
    X_train_norm = X_train_sc[y_train == 0]
    rng = np.random.default_rng(SEED)
    lof_sample_size = min(50000, len(X_train_norm))
    lof_idx = rng.choice(len(X_train_norm), size=lof_sample_size, replace=False)
    X_lof_fit = X_train_norm[lof_idx]
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
    t0 = time.perf_counter()
    lof.fit(X_lof_fit)
    train_time = time.perf_counter() - t0
    val_scores = -lof.decision_function(X_val_sc)
    t1 = time.perf_counter()
    test_scores = -lof.decision_function(X_test_sc)
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "07 LOF", "Distance/Density", "Unsupervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            f"novelty=True, n_neighbors=20, normal_fit_n={lof_sample_size}",
        )
    )

    # 08 MLP (PyTorch)
    print("[08/10] MLP (PyTorch)", flush=True)
    mlp_pos_weight = float(math.sqrt(scale_pos_weight))
    val_scores, test_scores, train_time, infer_time, best_ep = train_mlp(
        X_train_sc, y_train, X_val_sc, y_val, X_test_sc, pos_weight_val=mlp_pos_weight
    )
    results.append(
        evaluate_predictions(
            "08 MLP (PyTorch)", "Neural Network", "Supervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            f"64-32-1, pos_weight={mlp_pos_weight:.1f}, best_epoch={best_ep}",
        )
    )

    # 09 Autoencoder (PyTorch, trained strictly on normal train rows)
    print("[09/10] Autoencoder (PyTorch)", flush=True)
    val_scores, test_scores, train_time, infer_time, best_ep = train_autoencoder(
        X_train_norm, X_val_sc, y_val, X_test_sc
    )
    results.append(
        evaluate_predictions(
            "09 Autoencoder (PyTorch)", "Neural Network", "Unsupervised/Semi",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            f"30-20-10-20-30, MSE, normal-only fit, best_epoch={best_ep}",
        )
    )

    # 10 Isolation Forest
    print("[10/10] Isolation Forest", flush=True)
    iso = IsolationForest(
        n_estimators=200, max_samples=256, random_state=SEED, n_jobs=-1
    )
    t0 = time.perf_counter()
    iso.fit(X_train_sc)
    train_time = time.perf_counter() - t0
    val_scores = -iso.decision_function(X_val_sc)
    t1 = time.perf_counter()
    test_scores = -iso.decision_function(X_test_sc)
    infer_time = time.perf_counter() - t1
    results.append(
        evaluate_predictions(
            "10 Isolation Forest", "Unsupervised", "Unsupervised",
            y_val, val_scores, y_test, test_scores, train_time, infer_time,
            "n_estimators=200, max_samples=256, unlabeled train",
        )
    )

    # Rank by PR-AUC descending
    res_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    res_df.insert(0, "rank", res_df.index + 1)
    res_df.to_csv(RESULTS_CSV, index=False, encoding="utf-8")

    with open(DETAILS_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split_info": split_info,
                "knn_top10_features_from_train": top10_names,
                "results": res_df.to_dict(orient="records"),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved results to {RESULTS_CSV}", flush=True)
    print(res_df[["rank", "model", "pr_auc", "roc_auc", "f1", "precision", "recall", "train_time_sec", "infer_time_sec"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
