"""Tests for the industry-relative quality composite (research 2026-12-13)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from unpriced.features.context import Context
from unpriced.features.library import QUALITY_MEMBERS, REGISTRY, compute, quality_ind

ROOT = Path(__file__).resolve().parents[1]
TICK = [f"T{i}" for i in range(12)]


def _ctx(fund: pd.DataFrame, dates: pd.DatetimeIndex, industry: pd.DataFrame | None = None) -> Context:
    prices = pd.DataFrame(100.0, index=dates, columns=TICK)
    member = pd.DataFrame(True, index=dates, columns=TICK)
    empty = pd.DataFrame(columns=["ticker", "session", "form", "items"])
    mats = {"adj_close": prices, "adj_open": prices, "raw_close": prices, "dollar_volume": prices * 1e6}
    ind = industry if industry is not None else pd.DataFrame(np.nan, index=dates, columns=TICK)
    return Context(mats=mats, member={"research": member}, market_ret=pd.Series(0.0, index=dates), industry=ind,
                   events=empty, filings=empty, fundamentals=fund)


def _fund(gp: dict, available="2020-01-15") -> pd.DataFrame:
    """Only gross profitability differs between firms; the other members are equal (neutral ranks)."""
    rows = [{"ticker": t, "end": pd.Timestamp("2019-12-31"), "available": pd.Timestamp(available),
             "gp_assets": g, "accruals": 0.0, "issuance": 0.0, "operating_income_ttm": 1.0, "cfo_ttm": 1.0,
             "net_income_ttm": 1.0, "assets": 10.0} for t, g in gp.items()]
    return pd.DataFrame(rows)


def test_new_family_leaves_existing_models_unchanged():
    f = REGISTRY["quality_ind"]
    assert f.family == "qualityind" and f.sign == +1 and f.doc and "Novy-Marx" in f.ref
    from unpriced.lab.specs import ALL
    assert "qualityind" not in ALL
    assert {n: s for n, s in QUALITY_MEMBERS} == {n: REGISTRY[n].sign for n in ("cbop_assets", "gp_assets", "accruals", "issuance")}


def test_industry_component_is_removed():
    dates = pd.bdate_range("2020-01-01", periods=40)
    # industry 0 (T0-T5) is structurally high-margin, industry 1 (T6-T11) low-margin; within each,
    # the same ordering. Raw quality ranks industry 0 above all of industry 1; relative quality does not.
    gp = {t: (1.0 if i < 6 else 0.1) + 0.01 * (i % 6) for i, t in enumerate(TICK)}
    ind = pd.DataFrame([[0.0] * 6 + [1.0] * 6] * len(dates), index=dates, columns=TICK)
    q = quality_ind(_ctx(_fund(gp), dates, ind)).iloc[-1]
    assert np.isclose(q[TICK[:6]].mean(), 0.0) and np.isclose(q[TICK[6:]].mean(), 0.0)
    assert np.allclose(q[TICK[:6]].to_numpy(), q[TICK[6:]].to_numpy())       # same within-industry position
    assert (np.diff(q[TICK[:6]].to_numpy()) > 0).all()
    # without industries (none assigned) the raw composite is kept
    raw = quality_ind(_ctx(_fund(gp), dates)).iloc[-1]
    assert raw[TICK[:6]].min() > raw[TICK[6:]].max()


def test_backward_looking_and_missing_is_neutral():
    dates = pd.bdate_range("2020-01-01", periods=40)
    gp = {t: float(i) for i, t in enumerate(TICK)}
    q = quality_ind(_ctx(_fund(gp), dates))
    assert q.loc[:"2020-01-15"].isna().all().all()            # nothing before the filing is effective
    assert q.loc["2020-01-16"].notna().all()
    assert quality_ind(_ctx(pd.DataFrame(), dates)).isna().all().all()
    out = compute(_ctx(_fund(gp), dates), ["quality_ind"])["quality_ind"]
    assert out.dtypes.eq("float32").all()


def test_queued_spec_is_well_formed_and_runs(ctx):
    from unpriced.features.panel import build_panel
    from unpriced.lab.walkforward import PanelIndex, walk_forward
    from unpriced.models import resolve_features
    q = ROOT / "lab" / "queue"
    files = [*q.glob("2026-12-13-*.json"), *(q / "done").glob("2026-12-13-*.json")]
    spec = next(json.loads(f.read_text()) for f in files if json.loads(f.read_text())["name"] == "ens_quality_ind")
    assert spec["kind"] == "ensemble" and spec["horizon"] == 5 and "weights" not in spec
    assert spec["proposedBy"] == "ai-research-2026-12-13" and spec["notes"]
    assert spec["members"] == [{"name": "factor_quality_ind", "kind": "factor", "factor": "quality_ind", "sign": 1, "horizon": 5}]
    assert resolve_features(spec) == ["quality_ind"]
    c = compute(ctx, ["quality_ind"])["quality_ind"]
    assert c.notna().to_numpy().mean() > 0.2
    panel = build_panel(ctx, ["quality_ind"], horizons=[5])
    oos, blocks, _ = walk_forward(PanelIndex(panel), spec, "all")
    assert len(blocks) > 0 and len(oos) > 0 and np.isfinite(oos["pred"]).mean() > 0.99
