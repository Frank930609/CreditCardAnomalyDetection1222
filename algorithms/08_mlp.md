# 08. Multi-Layer Perceptron（MLP，多層感知機）

- **類別**：神經網路（Neural Networks）
- **學習方式**：監督式深度學習
- **套件建議**：`PyTorch`、`TensorFlow/Keras` 或 `scikit-learn` (`MLPClassifier`)

## 核心原理
由多層全連接層（Dense）、非線性激活函數（如 ReLU）與正則化機制組成，自動學習 `V1`–`V28`、`Amount` 與時間特徵之間的高階非線性組合。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放（必要）**：建議對所有特徵進行 `StandardScaler` 或 `RobustScaler` 縮放。
- **處理不平衡**：若使用 PyTorch/Keras，建議採用加權二元交叉熵（`BCEWithLogitsLoss(pos_weight=...)`）或 **Focal Loss**，搭配 Batch Normalization、Dropout 與 Early Stopping（監控驗證集 **PR-AUC**）。
- **建議參考架構**：`Input -> Dense(64, ReLU) -> Dropout(0.3) -> Dense(32, ReLU) -> Dropout(0.3) -> Dense(1, Sigmoid)`。

## 優點與限制
- **優點**：表達能力強，可彈性客製化損失函數（如結合金額加權的詐欺損失函數），利於與其他表徵學習結合。
- **限制**：在表格型中小型異常樣本（492 筆詐欺）上，超參數調整與收斂穩定度通常不如 XGBoost/LightGBM，且可解釋性較弱。
