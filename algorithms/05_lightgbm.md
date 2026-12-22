# 05. LightGBM（輕量梯度提升機）

- **類別**：樹系集成（Tree-based Ensemble）
- **學習方式**：監督式 Histogram Gradient Boosting
- **套件建議**：`lightgbm` (`LGBMClassifier`)

## 核心原理
採用直方圖演算法（Histogram-based）與葉節點優先分裂（Leaf-wise growth），在維持高準確度的同時大幅提升大規模資料的訓練效率。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放**：不需要。
- **處理不平衡**：比較 `is_unbalance=True` 與自訂 `scale_pos_weight`（可於 `[1, 10, 50, 100, 578]` 間調整以取得最佳 PR-AUC 與 F1）。
- **建議起始參數**：`n_estimators=1000`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.8`, `colsample_bytree=0.8`, `metric="average_precision"`。

## 優點與限制
- **優點**：在 28 萬筆資料上訓練速度極快、記憶體低，最適合做大規模交叉驗證與特徵工程迭代。
- **限制**：Leaf-wise 生長在正樣本稀少（僅 492 筆異常）時容易對訓練集過擬合，需留意控制 `num_leaves` 與 `min_child_samples`。
