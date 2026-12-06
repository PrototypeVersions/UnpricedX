"""Tests for cash-based operating profitability and the fixed-sign quality composite (research 2026-12-06)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from unpriced.features.context import Context
from unpriced.features.library import REGISTRY, cbop_assets, compute

ROOT = Path(__file__).resolve().parents[1]


def _ctx(fund: pd.DataFrame, dates: pd.DatetimeIndex, tickers=("AAA", "BBB")) -> Context:
    prices = pd.DataFrame(100.0, index=dates, columns=list(tickers))
    member = pd.DataFrame(True, index=dates, columns=list(tickers))
    empty = pd.DataFrame(columns=["ticker", "session", "form", "items"])
    mats = {"adj_close": prices, "adj_open": prices, "raw_close": prices, "dollar_volume": prices * 1e6}
    ind = pd.DataFrame(np.nan, index=dates, columns=list(tickers))
    return Context(mats=mats, member={"research": member}, market_ret=pd.Series(0.0, index=dates), industry=ind,
                   events=empty, filings=empty, fundamentals=fund)


def _fund(rows):
    cols = ["ticker", "end", "available", "operating_income_ttm", "cfo_ttm", "net_income_ttm", "assets"]
    f = pd.DataFrame(rows, columns=cols)
    f["end"], f["available"] = pd.to_datetime(f["end"]), pd.to_datetime(f["available"])
    return f


def test_new_family_leaves_existing_models_unchanged():
    f = REGISTRY["cbop_assets"]
    assert f.family == "cashprof" and f.sign == +1 and f.doc and "Ball" in f.ref
    from unpriced.lab.specs import ALL
    assert "cashprof" not in ALL


def test_value_removes_accruals_and_financing_items():
    dates = pd.bdate_range("2020-01-01", periods=60)
    # AAA: operating income 100, net income 60 (after interest and taxes), CFO 90 -> 100 + 90 - 60 = 130
    # BBB: same operating income, but earnings inflated by accruals: NI 80, CFO 20 -> 100 + 20 - 80 = 40
    f = _fund([("AAA", "2019-12-31", "2020-01-15", 100.0, 90.0, 60.0, 1000.0),
               ("BBB", "2019-12-31", "2020-01-15", 100.0, 20.0, 80.0, 1000.0)])
    x = cbop_assets(_ctx(f, dates))
    last = x.iloc[-1]
    assert np.isclose(last["AAA"], 0.13) and np.isclose(last["BBB"], 0.04)


def test_effective_only_after_the_filing_and_first_reported():
    dates = pd.bdate_range("2020-01-01", periods=80)
    f = _fund([("AAA", "2019-12-31", "2020-01-15", 100.0, 90.0, 60.0, 1000.0),     # Wednesday filing
               ("AAA", "2020-03-31", "2020-04-10", 50.0, 50.0, 50.0, 1000.0),
               ("BBB", "2019-12-31", "2020-01-15", 10.0, 10.0, 10.0, -5.0)])      # bad assets -> missing
    x = cbop_assets(_ctx(f, dates))
    assert x.loc[:"2020-01-15", "AAA"].isna().all()                  # nothing on or before the filing date
    assert np.isclose(x.at[pd.Timestamp("2020-01-16"), "AAA"], 0.13)  # the next session
    assert np.isclose(x.at[pd.Timestamp("2020-04-09"), "AAA"], 0.13)
    assert np.isclose(x.at[pd.Timestamp("2020-04-13"), "AAA"], 0.05)  # next filing, next session
    assert x["BBB"].isna().all()


def test_missing_inputs_give_missing_values_not_errors():
    dates = pd.bdate_range("2020-01-01", periods=30)
    f = _fund([("AAA", "2019-12-31", "2020-01-02", np.nan, 90.0, 60.0, 1000.0)])
    assert cbop_assets(_ctx(f, dates)).isna().all().all()
    assert cbop_assets(_ctx(pd.DataFrame(), dates)).isna().all().all()
    g = f.drop(columns=["operating_income_ttm"])                       # an old store without the column
    assert cbop_assets(_ctx(g, dates)).isna().all().all()
    out = compute(_ctx(_fund([("AAA", "2019-12-31", "2020-01-02", 1.0, 1.0, 1.0, 10.0)]), dates), ["cbop_assets"])
    assert out["cbop_assets"].dtypes.eq("float32").all()


def test_existing_fundamentals_features_are_unchanged_by_the_shared_helper(ctx):
    from unpriced.features.library import _fund_matrix
    fresh = Context(mats=ctx.mats, member=ctx.member, market_ret=ctx.market_ret, industry=ctx.industry,
                    events=ctx.events, filings=ctx.filings, fundamentals=ctx.fundamentals, sector=ctx.sector)
    a = compute(fresh, ["gp_assets", "accruals"])
    f = ctx.fundamentals
    b = _fund_matrix(fresh, "gp_assets", frame=f)          # explicit frame == default frame
    pd.testing.assert_frame_equal(a["gp_assets"], b.astype("float32"))
    c = compute(fresh, ["cbop_assets"])["cbop_assets"]
    assert c.notna().to_numpy().mean() > 0.2                # synthetic store carries the inputs


def _queued(name):
    q = ROOT / "lab" / "queue"     # the Saturday sweep moves evaluated specs to queue/done/
    for f in [*q.glob("2026-12-06-*.json"), *(q / "done").glob("2026-12-06-*.json")]:
        spec = json.loads(f.read_text())
        if spec["name"] == name:
            return spec
    raise AssertionError(name)


def test_queued_specs_are_well_formed_fixed_sign_and_unfitted(ctx):
    from unpriced.features.panel import build_panel
    from unpriced.lab.walkforward import PanelIndex, walk_forward
    from unpriced.models import resolve_features, spec_id
    fac = _queued("factor_cbop_assets")
    assert fac["kind"] == "factor" and fac["factor"] == "cbop_assets" and fac["sign"] == 1 and fac["horizon"] == 5
    assert fac["proposedBy"] == "ai-research-2026-12-06" and fac["notes"]
    ens = _queued("ens_quality")
    assert ens["kind"] == "ensemble" and ens["horizon"] == 5 and "weights" not in ens
    assert ens["proposedBy"] == "ai-research-2026-12-06" and ens["notes"]
    assert all(m["kind"] == "factor" and m["horizon"] == 5 for m in ens["members"])
    assert {m["factor"]: m["sign"] for m in ens["members"]} == \
        {n: REGISTRY[n].sign for n in ("cbop_assets", "gp_assets", "accruals", "issuance")}
    assert set(resolve_features(ens)) == {"cbop_assets", "gp_assets", "accruals", "issuance"}
    assert spec_id(fac) != spec_id(ens)
    # both run through the normal walk-forward on the synthetic store
    panel = build_panel(ctx, ["cbop_assets", "gp_assets", "accruals", "issuance"], horizons=[5])
    idx = PanelIndex(panel)
    for spec in (fac, ens):
        oos, blocks, _ = walk_forward(idx, spec, "all")
        assert len(blocks) > 0 and len(oos) > 0 and np.isfinite(oos["pred"]).mean() > 0.99
