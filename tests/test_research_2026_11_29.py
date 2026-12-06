"""Tests for residual momentum and the fast/slow ensemble spec (research 2026-11-29)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from unpriced.features.context import Context
from unpriced.features.library import REGISTRY, compute, resid_mom_12_1

ROOT = Path(__file__).resolve().parents[1]


def _ctx(prices: pd.DataFrame, market: pd.Series) -> Context:
    member = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    empty = pd.DataFrame(columns=["ticker", "session", "form", "items"])
    mats = {"adj_close": prices, "adj_open": prices, "raw_close": prices, "dollar_volume": prices * 1e6}
    ind = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    return Context(mats=mats, member={"research": member}, market_ret=market, industry=ind,
                   events=empty, filings=empty, fundamentals=pd.DataFrame())


def test_new_family_leaves_existing_models_unchanged():
    f = REGISTRY["resid_mom_12_1"]
    assert f.family == "residmom" and f.sign == +1 and f.doc and f.ref
    from unpriced.lab.specs import ALL
    assert "residmom" not in ALL


def _beta_market(seed=7, periods=800):
    dates = pd.bdate_range("2012-01-02", periods=periods)
    rng = np.random.default_rng(seed)
    m = pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)
    betas = np.array([0.5, 1.0, 2.0])
    idio = rng.normal(0, 0.01, (len(dates), 3))
    return dates, m, betas, idio


def test_residual_momentum_removes_market_exposure_in_the_window():
    dates, m, betas, idio = _beta_market()
    T = len(dates)
    win = slice(T - 252, T - 21)                     # formation window t-251 .. t-21 (inclusive of t-21)
    m.iloc[win] = 0.003                              # a strong bull market during the formation year
    idio[win] = 0.0
    idio[T - 252:T - 21, 1] = 0.0015                 # MID also has a positive stock-specific year
    r = pd.DataFrame(m.to_numpy()[:, None] * betas + idio, index=dates, columns=["LOW", "MID", "HIGH"])
    prices = 100 * (1 + r).cumprod()
    f = resid_mom_12_1(_ctx(prices, m)).iloc[-1]
    raw = prices.iloc[-22] / prices.iloc[-253] - 1
    assert raw["HIGH"] > raw["MID"] > raw["LOW"]          # total-return momentum just ranks beta
    assert abs(f["HIGH"]) < 1.5 and abs(f["LOW"]) < 1.5   # beta-driven gains are removed
    assert f["MID"] > 1.8 and f["MID"] == f.max()          # the stock-specific trend remains


def test_residual_momentum_skips_the_last_month():
    dates, m, betas, idio = _beta_market(seed=8)
    r = pd.DataFrame(m.to_numpy()[:, None] * betas + idio, index=dates, columns=["LOW", "MID", "HIGH"])
    prices = 100 * (1 + r).cumprod()
    base = resid_mom_12_1(_ctx(prices, m)).iloc[-1]
    r2 = r.copy()
    r2.iloc[-20:, 1] += 0.02                          # a huge last month for MID must not move the signal
    prices2 = 100 * (1 + r2).cumprod()
    after = resid_mom_12_1(_ctx(prices2, m)).iloc[-1]
    pd.testing.assert_series_equal(base, after)


def test_residual_momentum_needs_two_years_and_uses_no_future_data():
    dates, m, betas, idio = _beta_market(seed=9, periods=700)
    r = pd.DataFrame(m.to_numpy()[:, None] * betas + idio, index=dates, columns=["LOW", "MID", "HIGH"])
    prices = 100 * (1 + r).cumprod()
    full = resid_mom_12_1(_ctx(prices, m))
    assert full.iloc[:400].isna().all().all()          # betas need a full year before the formation year
    assert full.iloc[-1].notna().all()
    cut = 650
    part = resid_mom_12_1(_ctx(prices.iloc[:cut], m.iloc[:cut]))
    pd.testing.assert_frame_equal(full.iloc[:cut], part)
    out = compute(_ctx(prices, m), ["resid_mom_12_1"])["resid_mom_12_1"]
    assert out.dtypes.eq("float32").all()


def _queued(name):
    q = ROOT / "lab" / "queue"     # the Saturday sweep moves evaluated specs to queue/done/
    for f in [*q.glob("2026-11-29-*.json"), *(q / "done").glob("2026-11-29-*.json")]:
        spec = json.loads(f.read_text())
        if spec["name"] == name:
            return spec
    raise AssertionError(name)


def test_queued_specs_are_well_formed_and_differ_from_base_only_as_declared():
    from unpriced.models import resolve_features, spec_id
    base = json.loads((ROOT / "lab" / "queue" / "done" / "2026-11-22-gbm-all-season-residrev-tow.json").read_text())
    rm = _queued("gbm_all_season_residrev_tow_residmom")
    assert rm["horizon"] == 5 and rm["kind"] == "gbm" and rm["proposedBy"] == "ai-research-2026-11-29"
    assert rm["families"] == base["families"] and rm["features"] == base["features"] + ["resid_mom_12_1"]
    fs = _queued("ens_fast_slow")
    assert fs["kind"] == "ensemble" and fs["horizon"] == 5
    fast, slow = fs["members"]
    assert all(m["horizon"] == 5 for m in fs["members"])       # same horizon: the purge stays correct
    assert {k: fast[k] for k in ("kind", "families", "features", "horizon")} == \
        {k: base[k] for k in ("kind", "families", "features", "horizon")}
    sf = set(resolve_features(slow))
    fast_only = {"ret_1m", "ret_1w", "ind_rel_1m", "overnight_1m", "intraday_1m", "resid_rev_1m",
                 "nr_freq_1m", "pr_freq_1m", "ear", "days_since_earn", "earn_soon", "volume_trend", "amihud_1m"}
    assert not (sf & fast_only) and "resid_mom_12_1" in sf
    assert spec_id(fs) != spec_id(base) and spec_id(rm) != spec_id(base)
