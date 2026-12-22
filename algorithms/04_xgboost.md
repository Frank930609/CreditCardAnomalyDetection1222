# 04. XGBoost（極限梯度提升樹）

- **類別**：樹系集成（Tree-based Ensemble）
- **學習方式**：監督式 Gradient Boosting 集成
- **套件建議**：`xgboost` (`XGBClassifier`)

## 核心原理
循序建立多棵決策樹，每棵新樹專注於修正前一輪的殘差（一階與二階梯度資訊），並加入 L1/L2 正則化防止過擬合。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放**：不需要；可保留原始 `Amount`，或額外加入 `is_zero_amount` 與 `hour_of_day`（`sin/cos`）。
- **處理不平衡**：設定 `scale_pos_weight = 正常筆數 / 異常筆數`（約 `578`，僅依訓練集計算），並搭配 `eval_metric="aucpr"` 與 Early Stopping。
- **建議起始參數**：`tree_method="hist"`, `n_estimators=1000`, `learning_rate=0.05`, `max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="aucpr"`。

## 優點與限制
- **優點**：表格型詐欺偵測的強效主力，對 PR-AUC 優化表現優異，並支援 SHAP 值進行單筆交易可解釋性分析。
- **限制**：超參數較多；`scale_pos_weight` 設太高可能拉高 Recall 但損害 Precision，需透過驗證集校準閾值。
