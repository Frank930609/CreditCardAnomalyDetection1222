# CreditCardAnomalyDetection1222

信用卡交易欺詐／異常偵測專題（期末報告資料夾）。本專案針對 `creditcard.csv` 進行探索性資料分析（EDA），並規劃涵蓋五大類別共 10 種機器學習／異常偵測演算法之比較與評估。

---

## 目錄結構

```text
CreditCardAnomalyDetection1222/
├── .gitignore                 # 排除原始大檔 creditcard.csv、__pycache__/、虛擬環境等
├── README.md                  # 專案說明文件（本檔）
├── 20261222.md                # creditcard.csv 完整探索性資料分析 (EDA) 報告
├── 20261222B.md               # 基準實驗紀錄（防洩漏切分、排行榜、排障與 LightGBM 檢討）
├── slides.md                  # 期末教學簡報大綱與投影片草稿（Marp 相容格式）
├── results.csv                # 10 種演算法基準實驗結果（依 PR-AUC 排序）
├── src/
│   └── benchmark.py           # 防資料洩漏之 10 種演算法基準實驗程式
├── algorithms/                # 10 種建議演算法清單與個別說明文件
│   ├── README.md              # 演算法總覽、分類對照與實驗比較表
│   ├── 01_logistic_regression.md
│   ├── 02_gaussian_naive_bayes.md
│   ├── 03_random_forest.md
│   ├── 04_xgboost.md
│   ├── 05_lightgbm.md
│   ├── 06_knn.md
│   ├── 07_local_outlier_factor.md
│   ├── 08_mlp.md
│   ├── 09_autoencoder.md
│   └── 10_isolation_forest.md
└── creditcard.csv             # ⚠️ 原始資料檔（143.84 MB），由 .gitignore 排除，不推送至 GitHub
```

---

## 資料集說明

- **檔案名稱**：`creditcard.csv`（約 **143.84 MB**，超過 GitHub 單檔 100 MB 上限，請於本機自行放置，不納入版控）
- **資料規模**：`284,807` 筆交易、`31` 個欄位（`Time`、`V1`–`V28`、`Amount`、`Class`）
- **缺漏值／無限值**：皆為 `0` 筆（另含 `1,081` 筆完全重複列，其中異常交易 `19` 筆）
- **類別分布**：
  - 正常交易（`Class = 0`）：`284,315` 筆（`99.8273%`）
  - 異常交易（`Class = 1`）：`492` 筆（`0.1727%`）
  - 不平衡比例約 **577.88 : 1**
- 詳細統計結果請參閱 [20261222.md](20261222.md)。

---

## 主要 EDA 發現

1. **極度類別不平衡**：直接預測全為正常即可達 `99.83%` Accuracy，故不可依賴 Accuracy，需以 **PR-AUC（Average Precision）**、**F1-Score**、**Recall** 與 **Precision** 評估。
2. **交易金額（`Amount`）右偏且呈雙特徵**：異常交易中位數僅 `9.25`（正常 `22.00`），金額 `≤ 10` 佔異常交易 `50.61%`；零金額交易異常率達 `1.48%`。同時異常交易平均值（`122.21`）高於正常交易（`88.29`）。
3. **交易時間（`Time`）具日夜週期與離峰高風險**：跨度約 `48.00` 小時（2 天），離峰 `Hour 2` 異常率高達 `1.7127%`（約為平均值的 9.9 倍），`Hour 4` 達 `1.0412%`。
4. **最具線性區辨力的 PCA 特徵**：`V17`（`-0.3265`）、`V14`（`-0.3025`）、`V12`（`-0.2606`）、`V10`（`-0.2169`）、`V16`（`-0.1965`）、`V3`（`-0.1930`）、`V7`（`-0.1873`）、`V11`（`+0.1549`）、`V4`（`+0.1334`）。

---

## 規劃演算法清單

涵蓋統計／線性、樹系、距離／密度、神經網路與非監督式共 10 種演算法，完整總覽請見 [algorithms/README.md](algorithms/README.md)：

1. Logistic Regression（邏輯迴歸）
2. Gaussian Naive Bayes（高斯樸素貝氏）
3. Random Forest（隨機森林）
4. XGBoost（極限梯度提升樹）
5. LightGBM（輕量梯度提升機）
6. K-Nearest Neighbors（KNN，K 近鄰）
7. Local Outlier Factor（LOF，局部離群因子）
8. Multi-Layer Perceptron（MLP，多層感知機）
9. Autoencoder（自動編碼器）
10. Isolation Forest（孤立森林）

---

## 實驗基準結果摘要

10 種演算法已全數完成基準實驗（詳見 [results.csv](results.csv) 與完整排行榜 [algorithms/README.md](algorithms/README.md)），測試集共 `56,962` 筆（異常 `98` 筆）。

| PR-AUC 名次 | 模型 | PR-AUC | ROC-AUC | F1-Score | 訓練 (s) | 推論 (s) | 總耗時 (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 04 XGBoost | **0.884024** | **0.978259** | **0.868132** | 12.477 | 0.1040 | 12.5810 |
| 2 | 03 Random Forest | 0.853924 | 0.969896 | 0.858639 | 34.058 | 0.1007 | 34.1587 |
| 3 | 06 KNN | 0.841904 | 0.938651 | 0.852792 | 0.851 | 4.9876 | 5.8386 |
| 4 | 08 MLP (PyTorch) | 0.736296 | 0.968478 | 0.816327 | 40.564 | 0.0080 | 40.5720 |
| 5 | 01 Logistic Regression | 0.715357 | 0.972702 | 0.818653 | 0.363 | 0.0053 | 0.3683 |
| 6 | 09 Autoencoder (PyTorch) | 0.284575 | 0.944957 | 0.406015 | 23.800 | 0.0055 | 23.8055 |
| 7 | 10 Isolation Forest | 0.232065 | 0.961321 | 0.271277 | 0.760 | 0.5922 | 1.3522 |
| 8 | 07 LOF | 0.119948 | 0.956143 | 0.228188 | 4.133 | 3.0600 | 7.1930 |
| 9 | 02 Gaussian Naive Bayes | 0.082671 | 0.964089 | 0.165380 | 0.093 | 0.0390 | 0.1320 |
| 10 | 05 LightGBM | 0.002838 | 0.138260 | 0.000000 | 0.697 | 0.0071 | 0.7041 |

- **三項分類指標冠軍**：`04 XGBoost`（PR-AUC `0.8840`、ROC-AUC `0.9783`、F1 `0.8681`、Precision `0.9405`）。
- **速度冠軍**：訓練與總耗時最快為 `02 Gaussian Naive Bayes`（`0.093s`／`0.1320s`）；推論最快為 `01 Logistic Regression`（`0.0053s`）。
- **異常結果備註**：`05 LightGBM` 在 `scale_pos_weight=577.1` 下於 `best_iter=2` 即觸發 early stopping 崩潰（`TP=0`），後續應針對類別權重與學習率重新調參驗證。

---

## 評估與實驗原則

- **切分方式**：基準實驗採用 Stratified Split `68% / 12% / 20%`（`seed=42`：訓練 `193,668` 筆／異常 `335` 筆、驗證 `34,177` 筆／異常 `59` 筆、測試 `56,962` 筆／異常 `98` 筆）；後續亦建議額外加入時間切分（第 1 天訓練、第 2 天驗證）。
- **防止資料洩漏**：縮放器（`StandardScaler` + `log1p(Amount)`）、KNN 特徵相關性排序與 F1 最佳閾值搜尋皆僅在訓練／驗證集內完成。
- **重複資料**：實驗中可對比「保留重複列」與「移除重複列（1,081 筆）」之差異。
- **評估指標**：PR-AUC（Average Precision）、ROC-AUC、F1-Score、Precision、Recall、混淆矩陣、訓練／推論耗時。
