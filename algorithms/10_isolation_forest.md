# 10. Isolation Forest（孤立森林）

- **類別**：非監督式（Unsupervised）
- **學習方式**：非監督式樹系異常偵測
- **套件建議**：`scikit-learn` (`sklearn.ensemble.IsolationForest`)

## 核心原理
建立多棵隨機切分的孤立樹（iTree）。由於異常點「數量少且特徵值不同於多數正常樣本」，在隨機分割過程中往往只需**較少的切分次數（較短的路徑長度）**即可被單獨隔離。

## 針對 `creditcard.csv` 的前處理與參數建議
- **特徵縮放**：非絕對必要，但建議將 `Amount`／`Time` 做適當轉換（例如 `log1p(Amount)` 與週期化小時）。
- **異常分數與評估**：使用 `-model.score_samples(X)` 或 `-model.decision_function(X)` 取得連續異常分數並直接計算 **PR-AUC**／**ROC-AUC**。
- **建議起始參數**：`n_estimators=200`, `max_samples="auto"`（或 `256`–`1024`）, `contamination=0.0017`（僅影響 `.predict()` 預設二元切點）, `random_state=42`, `n_jobs=-1`。

## 優點與限制
- **優點**：計算效率極高（線性時間複雜度）、對大規模高維資料表現穩健、不需標籤即可當作異常預篩器或生成額外異常分數特徵（Stacking）。
- **限制**：因隨機切分不針對已知詐欺模式優化，在有大量歷史標籤可利用的情境下，單獨的 PR-AUC 通常低於監督式 XGBoost/LightGBM。
