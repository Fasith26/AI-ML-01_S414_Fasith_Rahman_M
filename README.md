# AI-ML-01: Will It Arrive Late? Predicting Shipping Time and Late-Delivery Risk

**Project Level:** Advanced (Core + Standard + Advanced + SQL Bonus)  
**Client (Fictional):** SwiftChain  
**Dataset:** DataCo Smart Supply Chain (`180,519` order lines, `65,752` unique orders)  
**Folder Naming:** AI-ML-01\_S414\_Fasith\_Rahman\_M

\---

## 1\. Deliverables \& Repository Structure

|Deliverable|Location|Level|
|-|-|-|
|End-to-end reproducible Jupyter Notebook|`notebooks/AI\_ML\_01\_SwiftChain.ipynb`|Core / Standard / Advanced|
|Python dependencies|`requirements.txt`|Core|
|Leakage Note, Data Quality Log, Metric Report \& Operations Summary|`README.md` (this file)|Core|
|Interactive Order Prediction UI (`ipywidgets`)|Inside notebook (final section)|Extra|
|SQL Feature Table Extraction (`sqlite3` + `pandas.read\_sql`)|Inside notebook (Section 1)|Bonus|

\---

## 2\. Data Quality Log \& Leakage Note (Q1)

### Known Data Issues Logged \& Resolved

1. **File Encoding:** Loaded `DataCoSupplyChainDataset.csv` using `encoding="latin-1"` to handle special characters cleanly.
2. **Masked / Irrelevant Columns:** Dropped masked PII columns (`Customer Email`, `Customer Password`) and non-order-time columns by selecting only the 13 required features plus `Order Id` via SQL (`sqlite3` + `pandas.read\_sql`).
3. **Multi-Line Orders (Group Leakage Risk):** The dataset contains `180,519` order lines across `65,752` unique `Order Id`s. We used `GroupShuffleSplit` (75% train / 25% test, `random\_state=42`) and `GroupKFold(n\_splits=5)` grouped by `order\_id` so lines from the same order never appear in both train and test sets.
4. **Date Parsing \& Types:** Parsed `order\_date\_dateorders` into `order\_day`, `order\_month`, and `order\_year`, and enforced numeric types on `late\_delivery\_risk` and `order\_item\_quantity`.

### Columns Excluded for Data Leakage

To ensure the models work **at the exact moment an order is placed**, all post-shipment columns were excluded from the feature matrix `X`:

* **`Days for shipping (real)`:** Only known after delivery; directly determines whether an order was late. *(Used only as the target for Regression, never as a feature.)*
* **`Delivery Status`:** Final delivery outcome (`Advance shipping`, `Shipping on time`, `Late delivery`, `Shipping canceled`), known only after shipment. *(Used only as the target for Multi-Class Classification.)*
* **`shipping date (DateOrders)`:** Only recorded once the package actually ships.
* **`Order Status`:** Updated throughout fulfillment/cancellation after checkout.

### Leakage Verification Experiment (Advanced)

Adding `days\_for\_shipping\_real` into the binary classifier artificially inflated **ROC-AUC from `0.7371` to `0.9796`** (`+0.2425`). Because actual shipping time does not exist at checkout, this score is misleading and unusable in production.

\---

## 3\. Metric Report (Q2–Q6)

### Model 1: Regression — Predicting Actual Shipping Days (Q2 \& Q5)

Evaluated on `44,875` unseen test order lines (grouped by `order\_id`):

|Model|MAE (days)|RMSE (days)|$R^2$|
|-|:-:|:-:|:-:|
|**Mean Baseline**|1.4342|1.6356|0.0000|
|**Linear Regression**|**0.9857**|**1.2659**|**0.4010**|
|**Ridge (`alpha=1.0`)**|0.9857|1.2659|0.4010|
|**Lasso (`alpha=0.01`)**|0.9833|1.2664|0.4005|
|**Polynomial (deg=2) + Linear**|0.9872|1.2660|0.4009|

* **Finding (Q2):** Linear Regression clearly beats the Mean Baseline, cutting average error from `1.43` days to `0.99` days and explaining `40.1%` of variance ($R^2 = 0.4010$).
* **Finding (Q5):** Ridge, Lasso, and degree-2 Polynomial features produce virtually identical scores because the model is not overfitting (`135,644` training rows vs. `89` encoded features).

### Model 2: Binary Classification — Predicting Late Delivery Risk (Q3 \& Advanced CV)

* **Test Accuracy:** `69.31%`
* **Test ROC-AUC (Probabilities):** `0.7371`
* **Test PR-AUC (Average Precision):** `0.8153`
* **5-Fold Grouped CV ROC-AUC:** `0.7381 ± 0.0045` (`\[0.7340, 0.7377, 0.7362, 0.7359, 0.7467]`)
* **Confusion Matrix:** `\[\[17409, 2708], \[11064, 13694]]`

  * **Late (`1`) Precision:** `0.83` | **Recall:** `0.55` | **F1:** `0.67`
  * **On-Time (`0`) Precision:** `0.61` | **Recall:** `0.87` | **F1:** `0.72`
* **PR Curve Note:** Because `late\_delivery\_risk` is near 50/50 (\~55% late), ROC-AUC and PR-AUC are both informative. On heavily imbalanced classes (such as `Shipping canceled` at \~4.5%), the PR curve is essential because ROC curves can look overly optimistic when True Negatives dominate.

### Model 3: Multi-Class Classification — Predicting Delivery Status (Q6)

|Variant|Overall Accuracy|Macro F1|`Shipping canceled` Recall|
|-|:-:|:-:|:-:|
|**Unbalanced Logistic Regression**|0.55|0.3364|0.00|
|**Balanced (`class\_weight="balanced"`)**|0.46|**0.3925**|**1.00**|

* **Finding:** Without class balancing, the model ignored `Shipping canceled` completely (`0.00` recall). Applying `class\_weight="balanced"` lifted **Macro F1** from `0.3364` to `0.3925` and achieved `1.00` recall on canceled orders (with lower precision of `0.16`).

\---

## 4\. Results Summary for the Operations Team

* **What Works Today:** Using only information available at checkout, SwiftChain can estimate actual shipping time within **±1 day on average** (`MAE = 0.99` days) and rank incoming orders by late-delivery risk with **0.74 ROC-AUC** (validated stably across 5 folds at `0.7381 ± 0.0045`).
* **Business Trade-Off:** At the default 50% threshold, the late-risk model is highly precise (**83%** of flagged orders are truly late) but misses **45%** of late deliveries (`11,064` orders).
* **Recommended Action:**

  1. **Proactive Customer Alerts:** Sort daily orders by predicted late probability and automatically warn customers in the top risk tier (where precision is 85–100%).
  2. **Threshold Tuning:** If customer service prefers fewer missed delays over occasional extra warning emails, lower the alert threshold from `0.50` to `0.35–0.40`.
  3. **Data Investment:** Because order-time features explain \~40% of shipping-time variance, adding warehouse backlog, carrier SLA, and weather/port delay feeds will be the fastest way to push accuracy higher.

\---

## 5\. How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/AI\_ML\_01\_SwiftChain.ipynb
```

