# 07. Local Outlier Factor（LOF，局部離群因子）

- **類別**：距離／密度模型（Distance / Density-based）
- **學習方式**：非監督式密度異常偵測
- **套件建議**：`scikit-learn` (`sklearn.neighbors.LocalOutlierFactor`)

## 核心原理
比較每筆交易的局部可達密度（Local Reachability Density）與其 $K$ 個鄰居之平均密度；若某筆交易明顯比周圍鄰居稀疏，LOF 分數會顯著大於 1，判定為異常。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放（必要）**：所有輸入特徵須先以 `RobustScaler` 或 `StandardScaler` 縮放。
- **推論模式**：實務上若需對獨立測試集進行預測，**必須設定 `novelty=True`**（並在訓練集僅用正常交易或整體訓練集擬合，視實驗設定而定）。
- **建議起始參數**：`n_neighbors=20`, `contamination=0.0017`（對應 `creditcard.csv` 異常率約 `0.1727%`；僅供閾值參考，實務評估建議直接用 `decision_function` 計算 PR-AUC）, `novelty=True`, `n_jobs=-1`。

## 優點與限制
- **優點**：擅長偵測落在不同密度正常群落邊緣的「局部異常」，無須仰賴異常標籤。
- **限制**：在 28 萬筆資料上計算與推論成本高，且若重複交易過多（本資料集含 `1,081` 筆重複列），可能導致局部距離為 0，需先評估去重。
