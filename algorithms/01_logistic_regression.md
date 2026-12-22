# 01. Logistic Regression（邏輯迴歸）

- **類別**：統計／線性模型（Statistical / Linear）
- **學習方式**：監督式分類
- **套件建議**：`scikit-learn` (`sklearn.linear_model.LogisticRegression`)

## 核心原理
透過線性加權特徵並經由 Sigmoid 函數輸出交易為異常（`Class = 1`）的機率。適合做為整個專案的第一個可解釋基準模型（Baseline）。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放**：`Amount`（右偏，最大值 `25,691.16`）與 `Time` 必須使用 `RobustScaler` 或 `StandardScaler` 縮放（僅於訓練集 `fit`）。
- **處理不平衡**：設定 `class_weight="balanced"`，或搭配訓練集內的欠採樣／SMOTE，並於驗證集調整分類閾值（Threshold）最佳化 F1 或 Recall。
- **建議起始參數**：`C=1.0`, `penalty="l2"`, `solver="lbfgs"`, `max_iter=1000`, `class_weight="balanced"`。

## 優點與限制
- **優點**：訓練與推論極快、係數具高度可解釋性（可對照 `V17`、`V14`、`V12` 等強相關特徵）、不易過度擬合。
- **限制**：僅能學習線性決策邊界，難以捕捉 `Amount` 雙峰特性或離峰時段交互作用。
