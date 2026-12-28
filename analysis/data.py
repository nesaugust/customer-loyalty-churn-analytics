"""Load the workbook, check it, and recompute every headline dashboard figure
from the raw purchase and redemption records.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Data_RFM_CLV_Logistic.xlsx"

# RFM score bands used on the RFM & CLV page of the report.
SEGMENT_BINS = [2, 3, 6, 9, 12, 15]
SEGMENTS = ["Lost", "At Risk", "Potential", "Loyal", "Champions"]


def load() -> dict[str, pd.DataFrame]:
    sheets = pd.read_excel(DATA_PATH, sheet_name=None)
    return {
        "customers": sheets["Customers_RFM"],
        "purchases": sheets["Purchase Records"],
        "redemptions": sheets["Redeem Records"],
        "predictions": sheets["Churn Probability"],
    }


def rfm_from_purchases(purchases: pd.DataFrame) -> pd.DataFrame:
    """Rebuild recency, frequency and monetary value from single transactions."""
    day_after_last_sale = purchases["SalesDate"].max().normalize() + pd.Timedelta(days=1)
    return purchases.groupby("MemberID").agg(
        Recency=("SalesDate", lambda d: (day_after_last_sale - d.max().normalize()).days),
        Frequency=("SalesID", "count"),
        Monetary=("SalesAmt", "sum"),
    )


def validate(data: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """Return every data-quality check with a pass/fail result."""
    customers, purchases = data["customers"], data["purchases"]
    redemptions = data["redemptions"]
    members = set(customers["MemberID"])
    rebuilt = rfm_from_purchases(purchases).loc[customers["MemberID"]].reset_index()
    bought_in_2019 = customers["MemberID"].isin(
        purchases.loc[purchases["SalesDate"] >= "2019-01-01", "MemberID"]
    )
    return {
        "one row per member": customers["MemberID"].is_unique,
        "one row per sale": purchases["SalesID"].is_unique,
        "no missing values": not any(d.isna().any().any() for d in (customers, purchases, redemptions)),
        "every purchase belongs to a known member": set(purchases["MemberID"]) <= members,
        "every redemption belongs to a known member": set(redemptions["MemberID"]) <= members,
        "sales amounts are positive": bool((purchases["SalesAmt"] > 0).all()),
        "frequency matches the purchase records": bool(
            (rebuilt["Frequency"] == customers["Frequency"]).all()
        ),
        "monetary value matches the purchase records": bool(
            (rebuilt["Monetary"] - customers["Monetary"]).abs().max() < 0.01
        ),
        "recency matches the purchase records (within one day)": bool(
            (rebuilt["Recency"] - customers["Recency"]).abs().max() <= 1
        ),
        "RFM score is the sum of its three parts": bool(
            (customers[["R_SCORE", "F_SCORE", "M_SCORE"]].sum(axis=1) == customers["RFM_Score"]).all()
        ),
        "churned means no purchase in 2019": bool(
            (customers["Churned"] == (~bought_in_2019).astype(int)).all()
        ),
    }


def kpis(data: dict[str, pd.DataFrame]) -> dict:
    customers = data["customers"]
    revenue = data["purchases"]["SalesAmt"].sum()
    top = customers["Monetary"].nlargest(round(len(customers) * 0.2)).sum()
    segment = pd.cut(customers["RFM_Score"], SEGMENT_BINS, labels=SEGMENTS)
    by_segment = customers.groupby(segment, observed=True).agg(
        customers=("MemberID", "size"), revenue=("Monetary", "sum"), churn_rate=("Churned", "mean")
    )
    by_segment["revenue_share"] = by_segment["revenue"] / revenue
    return {
        "customers": len(customers),
        "active": int((customers["Churned"] == 0).sum()),
        "churned": int(customers["Churned"].sum()),
        "churn_rate": round(float(customers["Churned"].mean()), 4),
        "revenue": round(float(revenue), 2),
        "top_20pct_revenue_share": round(float(top / revenue), 4),
        "points_redeemed_share": round(
            float(data["redemptions"]["RedeemPoint"].sum() / data["purchases"]["PointReward"].sum()), 4
        ),
        "segments": by_segment.round(4).to_dict(orient="index"),
    }
