"""Validate the data, recompute the dashboard KPIs and test a churn model.

Run from the repository root:
    python -m analysis.run

The dashboard's original churn score used recency measured up to September
2019. Churn is defined as "no purchase in 2019", so that recency already
contains the answer. This model uses 2018 activity only, then checks who
stopped buying in 2019.
"""

import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis.data import ROOT, SEGMENTS, kpis, load, validate

CUTOFF = pd.Timestamp("2019-01-01")
BEHAVIOUR = ["Recency_2018", "Purchases_2018", "Spend_2018", "Merchants_2018", "Points_Redeemed_2018"]
SURVEY = ["Sat_Program", "NetPromoter"]
METRICS_PATH = ROOT / "reports" / "metrics.json"
README_PATH = ROOT / "README.md"


def features_before_2019(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Describe each member using transactions up to 31 December 2018 only."""
    purchases = data["purchases"][data["purchases"]["SalesDate"] < CUTOFF]
    redemptions = data["redemptions"][data["redemptions"]["RedeemDate"] < CUTOFF]
    features = purchases.groupby("MemberID").agg(
        Recency_2018=("SalesDate", lambda d: (CUTOFF - d.max()).days),
        Purchases_2018=("SalesID", "count"),
        Spend_2018=("SalesAmt", "sum"),
        Merchants_2018=("SalesFirm", "nunique"),
    )
    features["Points_Redeemed_2018"] = redemptions.groupby("MemberID")["RedeemPoint"].sum()
    skewed = ["Purchases_2018", "Spend_2018", "Points_Redeemed_2018"]
    features[skewed] = np.log1p(features[skewed].fillna(0))
    customers = data["customers"].set_index("MemberID")
    return features.join(customers[[*SURVEY, "Churned"]], how="inner")


def evaluate(table: pd.DataFrame, columns: list[str]) -> dict:
    model = make_pipeline(StandardScaler(), LogisticRegression())
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    churned = table["Churned"]
    probability = cross_val_predict(
        model, table[columns], churned, cv=folds, method="predict_proba"
    )[:, 1]
    contacted = np.argsort(-probability)[: round(len(table) * 0.2)]
    return {
        "roc_auc": round(roc_auc_score(churned, probability), 3),
        "churners_caught_in_top_20pct": round(churned.iloc[contacted].sum() / churned.sum(), 3),
        "precision_in_top_20pct": round(float(churned.iloc[contacted].mean()), 3),
    }


def results_markdown(report: dict) -> str:
    k = report["kpis"]
    lines = [
        "| Headline figure | Recomputed value |", "|---|---:|",
        f"| Customers | {k['customers']:,} |",
        f"| Active / churned | {k['active']:,} / {k['churned']:,} |",
        f"| Churn rate | {k['churn_rate']:.2%} |",
        f"| Revenue | ${k['revenue'] / 1e6:.2f}M |",
        f"| Revenue from the top 20% of customers | {k['top_20pct_revenue_share']:.2%} |",
        f"| Points redeemed ÷ points earned | {k['points_redeemed_share']:.1%} |",
        "", "| Segment (RFM score) | Customers | Share of revenue | Churn rate |", "|---|---:|---:|---:|",
    ]
    bands = dict(zip(SEGMENTS, ["3", "4–6", "7–9", "10–12", "13–15"], strict=True))
    for name in reversed(SEGMENTS):
        s = k["segments"][name]
        lines.append(
            f"| {name} ({bands[name]}) | {s['customers']:,} | {s['revenue_share']:.1%} | {s['churn_rate']:.1%} |"
        )
    lines += [
        "", "| Churn model using 2018 data only | ROC-AUC | Churners found by contacting the riskiest 20% |",
        "|---|---:|---:|",
    ]
    for label, key in (("Purchase behaviour", "behaviour_only"),
                       ("Purchase behaviour + satisfaction survey", "behaviour_and_survey")):
        m = report["churn_model"][key]
        lines.append(f"| {label} | {m['roc_auc']:.3f} | {m['churners_caught_in_top_20pct']:.1%} |")
    return "\n".join(lines)


def update_readme(markdown: str) -> None:
    """Refresh the results block so the README cannot drift from the data."""
    text = README_PATH.read_text(encoding="utf-8")
    block = f"<!-- RESULTS:START -->\n{markdown}\n<!-- RESULTS:END -->"
    text = re.sub(
        r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.DOTALL
    )
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    data = load()
    checks = validate(data)
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit("Data validation failed; nothing was written.")

    table = features_before_2019(data)
    report = {
        "validation": checks,
        "kpis": kpis(data),
        "churn_model": {
            "behaviour_only": evaluate(table, BEHAVIOUR),
            "behaviour_and_survey": evaluate(table, BEHAVIOUR + SURVEY),
        },
    }
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = results_markdown(report)
    update_readme(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
