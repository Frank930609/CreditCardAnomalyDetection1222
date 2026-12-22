# 信用卡欺詐／異常偵測演算法清單 (`algorithms/`)

本資料夾整理 10 種適用於 `creditcard.csv`（`284,807` 筆、異常率 `0.1727%`、不平衡比 `577.88 : 1`）的演算法，涵蓋五大類別，並預留後續實驗評估欄位。

---

## 總覽對照表

| 編號 | 演算法 | 類別 | 學習方式 | 是否需縮放 `Amount`/`Time` | 說明文件 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 01 | Logistic Regression | 統計／線性 | 監督式 | 是（必要） | [01_logistic_regression.md](01_logistic_regression.md) |
| 02 | Gaussian Naive Bayes | 統計／線性 | 監督式 | 建議 | [02_gaussian_naive_bayes.md](02_gaussian_naive_bayes.md) |
| 03 | Random Forest | 樹系集成 | 監督式 | 否 | [03_random_forest.md](03_random_forest.md) |
| 04 | XGBoost | 樹系集成 | 監督式 | 否 | [04_xgboost.md](04_xgboost.md) |
| 05 | LightGBM | 樹系集成 | 監督式 | 否 | [05_lightgbm.md](05_lightgbm.md) |
| 06 | K-Nearest Neighbors (KNN) | 距離／密度 | 監督式 | 是（必要） | [06_knn.md](06_knn.md) |
| 07 | Local Outlier Factor (LOF) | 距離／密度 | 非監督式 | 是（必要） | [07_local_outlier_factor.md](07_local_outlier_factor.md) |
| 08 | Multi-Layer Perceptron (MLP) | 神經網路 | 監督式 | 是（必要） | [08_mlp.md](08_mlp.md) |
| 09 | Autoencoder | 神經網路 | 非監督／半監督 | 是（必要） | [09_autoencoder.md](09_autoencoder.md) |
| 10 | Isolation Forest | 非監督式 | 非監督式 | 建議 | [10_isolation_forest.md](10_isolation_forest.md) |

---

## 實驗結果總表（依 PR-AUC 排序）

資料來源：[results.csv](../results.csv)（由 [src/benchmark.py](../src/benchmark.py) 執行產生，10 種演算法全數完成，無缺值）。

- **資料切分**：Stratified Split `68% / 12% / 20%`（`seed=42`）
  - 訓練集：`193,668` 筆（異常 `335` 筆，`scale_pos_weight ≈ 577.11`）
  - 驗證集：`34,177` 筆（異常 `59` 筆，用於 early stopping 與 F1 最佳閾值搜尋）
  - 測試集：`56,962` 筆（異常 `98` 筆、正常 `56,864` 筆）
- **防洩漏原則**：`log1p(Amount)` + `StandardScaler`、KNN 特徵相關性排序（train top-10）、閾值選擇皆僅於訓練／驗證集進行；`07 LOF` 與 `09 Autoencoder` 僅使用訓練集正常交易擬合，`10 Isolation Forest` 使用無標籤訓練集擬合。

| 排名 | 模型 | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | 閾值 (Val) | TP / FP / FN / TN | 訓練 (s) | 推論 (s) | 備註／參數摘要 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 04 XGBoost | **0.884024** | **0.978259** | **0.868132** | 0.940476 | 0.806122 | 0.973206 | 79 / 5 / 19 / 56859 | 12.477 | 0.1040 | `hist, scale_pos_weight=577.1, best_iter=793` |
| 2 | 03 Random Forest | 0.853924 | 0.969896 | 0.858639 | 0.881720 | 0.836735 | 0.378013 | 82 / 11 / 16 / 56853 | 34.058 | 0.1007 | `n_estimators=200, max_depth=16, balanced_subsample` |
| 3 | 06 KNN | 0.841904 | 0.938651 | 0.852792 | 0.848485 | 0.857143 | 0.270805 | 84 / 15 / 14 / 56849 | 0.851 | 4.9876 | `k=5, kd_tree, train-top10=V17,V14,V12,V10,V3,V16,V7,V11,V4,V18` |
| 4 | 08 MLP (PyTorch) | 0.736296 | 0.968478 | 0.816327 | 0.816327 | 0.816327 | 0.937207 | 80 / 18 / 18 / 56846 | 40.564 | 0.0080 | `64-32-1, pos_weight=24.0, best_epoch=11` |
| 5 | 01 Logistic Regression | 0.715357 | 0.972702 | 0.818653 | 0.831579 | 0.806122 | 1.000000 | 79 / 16 / 19 / 56848 | 0.363 | 0.0053 | `StandardScaler+log1p(Amount), class_weight=balanced` |
| 6 | 09 Autoencoder (PyTorch) | 0.284575 | 0.944957 | 0.406015 | 0.321429 | 0.551020 | 7.648459 | 54 / 114 / 44 / 56750 | 23.800 | 0.0055 | `30-20-10-20-30, MSE, normal-only fit, best_epoch=20` |
| 7 | 10 Isolation Forest | 0.232065 | 0.961321 | 0.271277 | 0.183453 | 0.520408 | 0.112946 | 51 / 227 / 47 / 56637 | 0.760 | 0.5922 | `n_estimators=200, max_samples=256, unlabeled train` |
| 8 | 07 LOF | 0.119948 | 0.956143 | 0.228188 | 0.146132 | 0.520408 | 0.546939 | 51 / 298 / 47 / 56566 | 4.133 | 3.0600 | `novelty=True, n_neighbors=20, normal_fit_n=50000` |
| 9 | 02 Gaussian Naive Bayes | 0.082671 | 0.964089 | 0.165380 | 0.092707 | 0.765306 | 1.000000 | 75 / 734 / 23 / 56130 | 0.093 | 0.0390 | `StandardScaler+log1p(Amount)` |
| 10 | 05 LightGBM | 0.002838 | 0.138260 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0 / 134 / 98 / 56730 | 0.697 | 0.0071 | `scale_pos_weight=577.1, best_iter=2`（異常崩潰，需調參） |

---

## 各指標排行榜

### 1. PR-AUC 排行榜（由高到低）

| 名次 | 模型 | PR-AUC |
| :---: | :--- | :---: |
| 1 | 04 XGBoost | 0.884024 |
| 2 | 03 Random Forest | 0.853924 |
| 3 | 06 KNN | 0.841904 |
| 4 | 08 MLP (PyTorch) | 0.736296 |
| 5 | 01 Logistic Regression | 0.715357 |
| 6 | 09 Autoencoder (PyTorch) | 0.284575 |
| 7 | 10 Isolation Forest | 0.232065 |
| 8 | 07 LOF | 0.119948 |
| 9 | 02 Gaussian Naive Bayes | 0.082671 |
| 10 | 05 LightGBM | 0.002838 |

### 2. ROC-AUC 排行榜（由高到低）

| 名次 | 模型 | ROC-AUC |
| :---: | :--- | :---: |
| 1 | 04 XGBoost | 0.978259 |
| 2 | 01 Logistic Regression | 0.972702 |
| 3 | 03 Random Forest | 0.969896 |
| 4 | 08 MLP (PyTorch) | 0.968478 |
| 5 | 02 Gaussian Naive Bayes | 0.964089 |
| 6 | 10 Isolation Forest | 0.961321 |
| 7 | 07 LOF | 0.956143 |
| 8 | 09 Autoencoder (PyTorch) | 0.944957 |
| 9 | 06 KNN | 0.938651 |
| 10 | 05 LightGBM | 0.138260 |

### 3. F1-Score 排行榜（由高到低）

| 名次 | 模型 | F1-Score | Precision | Recall |
| :---: | :--- | :---: | :---: | :---: |
| 1 | 04 XGBoost | 0.868132 | 0.940476 | 0.806122 |
| 2 | 03 Random Forest | 0.858639 | 0.881720 | 0.836735 |
| 3 | 06 KNN | 0.852792 | 0.848485 | 0.857143 |
| 4 | 01 Logistic Regression | 0.818653 | 0.831579 | 0.806122 |
| 5 | 08 MLP (PyTorch) | 0.816327 | 0.816327 | 0.816327 |
| 6 | 09 Autoencoder (PyTorch) | 0.406015 | 0.321429 | 0.551020 |
| 7 | 10 Isolation Forest | 0.271277 | 0.183453 | 0.520408 |
| 8 | 07 LOF | 0.228188 | 0.146132 | 0.520408 |
| 9 | 02 Gaussian Naive Bayes | 0.165380 | 0.092707 | 0.765306 |
| 10 | 05 LightGBM | 0.000000 | 0.000000 | 0.000000 |

### 4. 耗時排行榜（由快到慢）

| 總耗時名次 | 模型 | 訓練時間 (s) | 推論時間 (s) | 總耗時 (s) | 訓練名次 | 推論名次 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | 02 Gaussian Naive Bayes | 0.093 | 0.0390 | 0.1320 | 1 | 5 |
| 2 | 01 Logistic Regression | 0.363 | 0.0053 | 0.3683 | 2 | 1 |
| 3 | 05 LightGBM | 0.697 | 0.0071 | 0.7041 | 3 | 3 |
| 4 | 10 Isolation Forest | 0.760 | 0.5922 | 1.3522 | 4 | 8 |
| 5 | 06 KNN | 0.851 | 4.9876 | 5.8386 | 5 | 10 |
| 6 | 07 LOF | 4.133 | 3.0600 | 7.1930 | 6 | 9 |
| 7 | 04 XGBoost | 12.477 | 0.1040 | 12.5810 | 7 | 7 |
| 8 | 09 Autoencoder (PyTorch) | 23.800 | 0.0055 | 23.8055 | 8 | 2 |
| 9 | 03 Random Forest | 34.058 | 0.1007 | 34.1587 | 9 | 6 |
| 10 | 08 MLP (PyTorch) | 40.564 | 0.0080 | 40.5720 | 10 | 4 |

---

## 實驗觀察與注意事項

1. **最佳綜合表現**：`04 XGBoost` 同時包辦 **PR-AUC（0.8840）**、**ROC-AUC（0.9783）** 與 **F1（0.8681）** 三冠王，且 Precision 達 `0.9405`（測試集僅 `5` 筆誤報），推論時間僅 `0.1040s`。
2. **Recall 最高**：`06 KNN`（僅用訓練集相關性 top-10 特徵）在測試集抓出 `84 / 98` 筆異常（Recall `0.8571`），PR-AUC 高達 `0.8419`（第 3 名），但推論需 `4.9876s` 為最慢。
3. **極端不平衡下的 ROC-AUC 假象**：`02 Gaussian Naive Bayes` 的 ROC-AUC 達 `0.9641`（第 5 名），但 PR-AUC 僅 `0.0827`、誤報高達 `734` 筆（Precision `0.0927`），驗證報告中強調不可只看 ROC-AUC／Accuracy 的結論。
4. **非監督式表現分水嶺**：`09 Autoencoder`（PR-AUC `0.2846`）> `10 Isolation Forest`（`0.2321`）> `07 LOF`（`0.1199`）；整體低於監督式前段班，符合無標籤異常偵測的預期定位。
5. **待修正異常項目（`05 LightGBM`）**：在 `scale_pos_weight=577.1` 下於 `best_iter=2` 觸發 early stopping，導致 PR-AUC 僅 `0.002838`、ROC-AUC `0.138260`、F1 `0.000000`（`TP=0`）；後續可改測較小的 `scale_pos_weight`、調低 `learning_rate` 或移除極端權重後重新評估。

---

## 建議建模順序

1. **基準階段**：`01 Logistic Regression`、`02 Gaussian Naive Bayes`（快速確認管線無資料洩漏與基準 PR-AUC）。
2. **主力樹系階段**：`03 Random Forest`、`04 XGBoost`、`05 LightGBM`（通常取得最高 PR-AUC／F1）。
3. **非監督與異常偵測階段**：`10 Isolation Forest`、`07 LOF`、`09 Autoencoder`（評估無標籤／新型態詐欺偵測能力）。
4. **進階比較階段**：`06 KNN`、`08 MLP`（比較距離導向與深度學習之表現與計算成本）。
