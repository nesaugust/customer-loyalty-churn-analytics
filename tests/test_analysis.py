import pandas as pd
import pytest

from analysis.data import kpis, load, validate
from analysis.run import CUTOFF, features_before_2019


@pytest.fixture(scope="module")
def data():
    return load()


def test_workbook_passes_every_check(data):
    failed = [name for name, ok in validate(data).items() if not ok]
    assert failed == []


def test_validation_catches_a_wrong_total(data):
    broken = data["customers"].copy()
    broken.loc[0, "Monetary"] += 100
    checks = validate({**data, "customers": broken})
    assert not checks["monetary value matches the purchase records"]


def test_kpis_match_the_published_dashboard(data):
    k = kpis(data)
    assert (k["customers"], k["active"], k["churned"]) == (3214, 2432, 782)
    assert k["revenue"] == pytest.approx(4_446_724.60)
    assert k["top_20pct_revenue_share"] == pytest.approx(0.7914, abs=1e-4)


def test_churn_features_ignore_everything_after_the_cutoff(data):
    past_only = {
        **data,
        "purchases": data["purchases"][data["purchases"]["SalesDate"] < CUTOFF],
        "redemptions": data["redemptions"][data["redemptions"]["RedeemDate"] < CUTOFF],
    }
    pd.testing.assert_frame_equal(features_before_2019(data), features_before_2019(past_only))
