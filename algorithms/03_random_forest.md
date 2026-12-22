# 03. Random Forest（隨機森林）

- **類別**：樹系集成（Tree-based Ensemble）
- **學習方式**：監督式 Bagging 集成
- **套件建議**：`scikit-learn` (`sklearn.ensemble.RandomForestClassifier`)

## 核心原理
透過 Bootstrap 抽樣與隨機特徵子集訓練多棵決策樹，並綜合所有樹的預測結果（多數決或平均機率）來降低變異數與過擬合風險。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放**：不需要（對 `Amount` 偏態與極端值天然穩健）。
- **處理不平衡**：設定 `class_weight="balanced_subsample"`，或比較 `BalancedRandomForestClassifier`（`imbalanced-learn`）。
- **建議起始參數**：`n_estimators=200`, `max_depth=None`（或 `12`–`20` 控制訓練時間）, `min_samples_leaf=2`, `n_jobs=-1`, `class_weight="balanced_subsample"`。

## 優點與限制
- **優點**：非線性建模能力強、穩定度高、可輸出特徵重要度（Feature Importance）驗證 `V17`/`V14`/`V12` 的貢獻。
- **限制**：28 萬筆資料訓練耗時較 LightGBM/XGBoost 長；極端類別不平衡下，若未調權重或閾值，葉節點容易被正常交易主導。
