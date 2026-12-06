# Project 2 - Liquidity Stress Prediction

## Overview
Predict whether a mobile money customer will experience liquidity stress in the next 30 days, using 6 months of transaction history.

This helps banks / mobile money providers send early warnings and offer support before a customer runs out of cash.

## Dataset
- **Source:** `train.csv` - 40,000 customers, 184 columns
- **Target:** `liquidity_stress_next_30d` (1 = Stress, 0 = No Stress)
- **Class Imbalance:** Only 15% stressed (6,000 / 40,000) - 85% not stressed
- **Time Period:** m1 = most recent month, m6 = 6 months ago

## Exploratory Data Analysis (EDA) - Key Findings
1.  **Balance is falling:** Average daily balance drops from ~3,000 in m6 to ~1,800 in m1.
2.  **Money OUT > Money IN:** In m1, customers spend more than they receive.
3.  **Withdrawals are high:** Withdrawals + Paybill are the biggest outflows.
4.  **Stressed customers have much lower balances** than non-stressed customers across all 6 months.

## Feature Engineering
Created new features from the raw data to capture the *trend*, not just the snapshot:

- `bal_drop` = m6 balance - m1 balance
- `bal_pct_change` = % change in balance
- `bal_recent_avg` = average balance of m1-m3
- `bal_old_avg` = average balance of m4-m6
- `bal_trend_3v3` = recent_avg - old_avg
- `income_m1` = received + deposit + transfer from bank in m1
- `spend_m1` = paybill + merchantpay + withdraw + mm_send in m1
- `spend_to_income_m1` = spend / income in m1
- `net_flow_m1` = income - spend in m1

**Result:** All 8 new features appeared in the Top 10 most important features. Feature engineering worked.

## Models Compared

| Model | AUC | Accuracy |
| :--- | :--- | :--- |
| Logistic Regression | 0.751 | 0.85 |
| Decision Tree | 0.609 | 0.84 |
| Random Forest | 0.784 | 0.86 |

**Random Forest was chosen because it had the highest AUC (0.784) vs Logistic (0.751) and Decision Tree (0.609).**

## Final Model - Balanced Random Forest

Handled imbalance with `class_weight='balanced'` so the model pays more attention to the rare stressed customers.

**Final Results (Test Set - 8,000 customers):**

| Metric | Score |
| :--- | :--- |
| **AUC** | **0.851** |
| **Accuracy** | **0.87** |
| **Precision (Stress)** | **0.64** |
| **Recall (Stress)** | **0.34** |

AUC 0.851 means: If we pick 1 stressed and 1 non-stressed customer at random, 85% of the time the model will correctly rank the stressed one higher.

Recall improved from 0.11 to 0.34 - the model now catches 3x more stressed customers.

## Top 10 Features
1. `bal_trend_3v3`
2. `bal_recent_avg`
3. `bal_old_avg`
4. `spend_to_income_m1`
5. `bal_pct_change`
6. `income_m1`
7. `bal_drop`
8. `net_flow_m1`
9. `m6_daily_avg_bal`
10. `m5_daily_avg_bal`

**Conclusion:** A falling balance over 6 months is the strongest signal of liquidity stress in the next 30 days.

## How to Run
1. Clone this repo
2. Open `Project_2_Liquidity_Stress.ipynb` in Jupyter Notebook
3. Run all cells in order: `Kernel > Restart & Run All`
4. Make sure `train.csv` is in the same folder

## Files
- `Project_2_Liquidity_Stress.ipynb` - Full notebook with EDA, Feature Engineering, Models, Results
- `README.md` - Project summary

## Tools Used
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (Logistic Regression, Decision Tree, Random Forest)
- Jupyter Notebook
