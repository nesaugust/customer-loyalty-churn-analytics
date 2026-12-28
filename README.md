# Customer Loyalty & Churn Analytics

A Power BI report on which loyalty-program members bring in the revenue and which ones are leaving, with Python checks behind every headline figure.

Power BI, DAX, RFM segmentation, Python, scikit-learn

![Customer loyalty overview](Images/OVERVIEW.png)

## 1. The problem

A loyalty program has 3,214 members buying across several merchants. The team cannot give everyone the same attention.

**Questions**

- Which members account for most of the revenue?
- Who has stopped buying?
- Who is likely to stop, early enough to act?

## 2. The data

`data/Data_RFM_CLV_Logistic.xlsx` covers January 2018 to September 2019:

| Sheet | Rows | Content |
|---|---:|---|
| Customers_RFM | 3,214 | Member profile, satisfaction survey and RFM scores |
| Purchase Records | 128,799 | Individual purchases |
| Redeem Records | 3,700 | Points redemptions |
| Churn Probability | 3,214 | Original churn score used in the report |

**Churned** means a member bought in 2018 but not in 2019.

## 3. Data cleaning

- Purchases and redemptions are summarised to one row per member before joining, so revenue is not counted twice.
- Members are scored from 1 to 5 on **R**ecency, **F**requency and **M**onetary value. The total (3 to 15) sets their segment.
- The source tables have no missing values or duplicate sales. Some birth years are implausible (299 members would be over 100), so age is not used in the Python model.

## 4. Data validation

`analysis/data.py` runs 11 checks. Most importantly, it rebuilds recency, frequency, monetary value and churn from the 128,799 raw purchases and confirms that they match the customer table.

<!-- RESULTS:START -->
| Headline figure | Recomputed value |
|---|---:|
| Customers | 3,214 |
| Active / churned | 2,432 / 782 |
| Churn rate | 24.33% |
| Revenue | $4.45M |
| Revenue from the top 20% of customers | 79.14% |
| Points redeemed ÷ points earned | 71.1% |

| Segment (RFM score) | Customers | Share of revenue | Churn rate |
|---|---:|---:|---:|
| Champions (13–15) | 743 | 74.0% | 0.0% |
| Loyal (10–12) | 741 | 18.7% | 4.2% |
| Potential (7–9) | 802 | 5.5% | 16.6% |
| At Risk (4–6) | 591 | 1.5% | 47.5% |
| Lost (3) | 337 | 0.2% | 100.0% |

| Churn model using 2018 data only | ROC-AUC | Churners found by contacting the riskiest 20% |
|---|---:|---:|
| Purchase behaviour | 0.854 | 54.9% |
| Purchase behaviour + satisfaction survey | 0.923 | 65.0% |
<!-- RESULTS:END -->

## 5. Modelling

**The problem with the original churn score.** It used recency measured up to September 2019. Churn is defined as no purchase in 2019, so that recency already contains the answer. The score separates churners almost perfectly (ROC-AUC 0.999), but only because it looks back at customers who have already gone.

**The replacement.** A logistic regression sees only 2018 activity, then is checked against who stopped buying in 2019 using 5-fold cross-validation. Contacting the riskiest 20% of members by purchase behaviour would have reached more than half of those who left.

The survey date is not recorded. If it took place in 2019, the version with survey answers is optimistic, so the purchase-only result is the safer one to quote.

## 6. The final product

A three-page Power BI report, `dashboard/Customers churn.pbix`:

1. **Loyalty overview:** customers, revenue, churn and redemption
2. **RFM & CLV:** value by segment
3. **Churn & retention:** risk levels and churn by segment

![RFM and CLV analysis](Images/RFM_CLV.png)
![Churn and retention](Images/CHURN.png)

**Recommendations**

1. **Protect Champions first.** They are 23% of members and 74% of revenue.
2. **Focus retention on At Risk and Potential members.** They still buy sometimes. Lost members have already left and account for 0.2% of revenue.
3. **Test before scaling.** Offer the retention deal to a random half of high-risk members and compare the results.

**Known issues in the report**

- The overview page's "churn by segment" chart uses an older four-segment grouping, so it differs from the churn page. The table above has the correct figures.
- "67 customers" in the overview's key insights should read "67% of customers" under that older grouping.
- The risk levels on the churn page still come from the original score.

## Run it

Open the `.pbix` file in Power BI Desktop. For the Python checks:

```bash
pip install -r requirements.txt
python -m analysis.run      # validate, recompute, model, refresh this README
python -m pytest            # needs: pip install pytest
```

GitHub Actions repeats the checks on every push.

```text
data/                   source workbook
analysis/data.py        validation and KPI calculations
analysis/run.py         churn model and report
dashboard/              Power BI report
reports/metrics.json    every result shown above
tests/                  data, KPI and leakage tests
```

**Author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
