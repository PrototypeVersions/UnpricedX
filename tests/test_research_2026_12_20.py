"""Tests for profitability growth and the quality+growth composite (research 2026-12-20),
and for the site's cumulative-IC series with a missing daily IC."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from unpriced.features.context import Context
from unpriced.features.library import REGISTRY, _op_growth_assets, compute, op_growth

ROOT = Path(__file__).resolve().parents[1]
TICK = ["A", "B", "C"]


def _ctx(fund: pd.DataFrame, dates: pd.DatetimeIndex) -> Context:
    prices = pd.DataFrame(100.0, index=dates, columns=TICK)
    member = pd.DataFrame(True, index=dates, columns=TICK)
    empty = pd.DataFrame(columns=["ticker", "session", "form", "items"])
    mats = {"adj_close": prices, "adj_open": prices, "raw_close": prices, "dollar_volume": prices * 1e6}
    return Context(mats=mats, member={"research": member}, market_ret=pd.Series(0.0, index=dates),
                   industry=pd.DataFrame(np.nan, index=dates, columns=TICK), events=empty, filings=empty,
                   fundamentals=fund)


def _quarters(ticker: str, oi: list[float], assets: list[float], start="2018-03-31") -> list[dict]:
    ends = pd.date_range(start, periods=len(oi), freq="QE")
    return [{"ticker": ticker, "end": e, "available": e + pd.Timedelta(days=30), "operating_income_ttm": o,
             "assets": a} for e, o, a in zip(ends, oi, assets)]


def test_new_family_leaves_existing_models_unchanged():
    f = REGISTRY["op_growth"]
    assert f.family == "profgrowth" and f.sign == +1 and f.doc and "Akbas" in f.ref
    from unpriced.lab.specs import ALL
    assert "profgrowth" not in ALL


def test_row_level_growth_uses_year_ago_quarter():
    rows = _quarters("A", [10, 11, 12, 13, 20, 21], [100, 100, 100, 100, 110, 120])
    f = pd.DataFrame(rows)
    g = _op_growth_assets(f)
    assert g.iloc[:4].isna().all()                              # no year-ago quarter yet
    assert np.isclose(g.iloc[4], (20 - 10) / 100) and np.isclose(g.iloc[5], (21 - 11) / 100)
    # a gap in the quarterly history (year-ago row is not ~1 year earlier) gives no value
    gap = f.drop(index=1).reset_index(drop=True)
    assert np.isnan(_op_growth_assets(gap).iloc[4])             # 2019-06 would compare with 2018-03 (15 months)
    # a later duplicate of a fiscal quarter (restatement) does not replace the first-reported value
    dup = pd.concat([f, f.iloc[[0]].assign(operating_income_ttm=99.0, available=pd.Timestamp("2021-01-01"))],
                    ignore_index=True)
    assert np.isclose(_op_growth_assets(dup).iloc[4], 0.10)
    # non-positive year-ago assets are not used
    bad = f.assign(assets=[0, 100, 100, 100, 110, 120])
    assert np.isnan(_op_growth_assets(bad).iloc[4])
    assert _op_growth_assets(pd.DataFrame()).empty


def test_feature_is_backward_looking_and_ranks_growth():
    rows = (_quarters("A", [10, 10, 10, 10, 30], [100] * 5) + _quarters("B", [10, 10, 10, 10, 10], [100] * 5)
            + _quarters("C", [10, 10, 10, 10, 0], [100] * 5))
    f = pd.DataFrame(rows)
    avail = f["available"].max()                                # the fifth quarters share one filing date
    dates = pd.bdate_range(avail - pd.Timedelta(days=20), periods=40)
    m = op_growth(_ctx(f, dates))
    assert m.loc[:avail].isna().all().all()                     # nothing effective on or before the filing date
    last = m.iloc[-1]
    assert last["A"] > last["B"] > last["C"]
    assert op_growth(_ctx(pd.DataFrame(), dates)).isna().all().all()
    assert compute(_ctx(f, dates), ["op_growth"])["op_growth"].dtypes.eq("float32").all()


def test_queued_spec_is_well_formed_and_runs(ctx):
    from unpriced.features.panel import build_panel
    from unpriced.lab.walkforward import PanelIndex, walk_forward
    from unpriced.models import resolve_features
    q = ROOT / "lab" / "queue"
    files = [*q.glob("2026-12-20-*.json"), *(q / "done").glob("2026-12-20-*.json")]
    spec = next(json.loads(f.read_text()) for f in files if json.loads(f.read_text())["name"] == "ens_quality_growth")
    assert spec["kind"] == "ensemble" and spec["horizon"] == 5 and "weights" not in spec
    assert spec["proposedBy"] == "ai-research-2026-12-20" and spec["notes"]
    # same members and signs as the champion's composite, plus profitability growth with its literature sign
    base = json.loads((ROOT / "lab" / "queue" / "done" / "2026-12-06-ens-quality.json").read_text())["members"]
    assert spec["members"][:4] == base
    assert spec["members"][4] == {"name": "factor_op_growth", "kind": "factor", "factor": "op_growth", "sign": 1, "horizon": 5}
    for m in spec["members"]:
        assert m["sign"] == REGISTRY[m["factor"]].sign
    feats = resolve_features(spec)
    assert feats == ["cbop_assets", "gp_assets", "accruals", "issuance", "op_growth"]
    c = compute(ctx, ["op_growth"])["op_growth"]
    assert c.notna().to_numpy().mean() > 0.2
    panel = build_panel(ctx, feats, horizons=[5])
    oos, blocks, _ = walk_forward(PanelIndex(panel), spec, "all")
    assert len(blocks) > 0 and len(oos) > 0 and np.isfinite(oos["pred"]).mean() > 0.99


def test_site_cumulative_series_skip_missing_values():
    from unpriced.site_build import _cum, _cumprod
    assert _cum([0.1, float("nan"), 0.2, None]) == [0.1, 0.1, 0.3, 0.3]
    assert _cumprod([0.1, float("nan"), None, 0.0]) == [1.1, 1.1, 1.1, 1.1]
    assert all(np.isfinite(_cum([np.nan] * 3)))
