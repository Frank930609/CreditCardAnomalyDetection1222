# 06. K-Nearest Neighbors（KNN，K 近鄰）

- **類別**：距離／密度模型（Distance / Density-based）
- **學習方式**：監督式實例學習（Instance-based）
- **套件建議**：`scikit-learn` (`sklearn.neighbors.KNeighborsClassifier`)

## 核心原理
計算新交易與訓練集中樣本的距離（如歐幾里得距離），依據最近的 $K$ 個鄰居類別投票或加權平均，判斷是否屬於異常交易。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放（必要）**：必須先對 `Amount` 與 `Time` 進行縮放，否則大尺度欄位會完全主導距離計算。
- **特徵挑選與效率**：28 萬筆、30 維的距離計算耗時高；建議精選高相關特徵（如 `V17`、`V14`、`V12`、`V10`、`V16`、`V3`、`V7`、`V11`、`V4` + 縮放後 `Amount`）或使用 `weights="distance"` 與欠採樣加速實驗。
- **建議起始參數**：`n_neighbors=5`（可比較 `3, 5, 7, 11`）, `weights="distance"`, `metric="minkowski"`, `n_jobs=-1`。

## 優點與限制
- **優點**：概念直觀、能捕捉局部不規則邊界與群聚盜刷樣態，無須參數化分布假設。
- **限制**：推論時間與記憶體開銷隨訓練集線性增長；對高維雜訊特徵與類別極度不平衡非常敏感。
