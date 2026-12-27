"""Tests for the quality + residual-reversal blend (research 2026-12-27) and for setting the horizon of
nested ensembles (sweep neighbours and `with_horizon`)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from unpriced.features.library import REGISTRY
from unpriced.models import effective_signature, fit, resolve_features, with_horizon

ROOT = Path(__file__).resolve().parents[1]
STRIP = ("notes", "proposedBy")


def _spec() -> dict:
    q = ROOT / "lab" / "queue"
    files = [*q.glob("2026-12-27-*.json"), *(q / "done").glob("2026-12-27-*.json")]
    return next(json.loads(f.read_text()) for f in files if json.loads(f.read_text())["name"] == "ens_quality_resrev")


def test_queued_spec_nests_the_champion_unchanged():
    spec = _spec()
    assert spec["kind"] == "ensemble" and spec["horizon"] == 5 and spec["weights"] == [1.0, 1.0]
    assert spec["proposedBy"] == "ai-research-2026-12-27" and spec["notes"]
    champ = json.loads((ROOT / "lab" / "queue" / "done" / "2026-12-06-ens-quality.json").read_text())
    inner, rev = spec["members"]
    assert inner == {k: v for k, v in champ.items() if k not in STRIP}
    assert rev == {"name": "factor_resid_rev_1m", "kind": "factor", "factor": "resid_rev_1m", "sign": -1, "horizon": 5}
    assert REGISTRY["resid_rev_1m"].sign == -1
    assert resolve_features(spec) == ["cbop_assets", "gp_assets", "accruals", "issuance", "resid_rev_1m"]
    # a new trial: no existing ledger line has this effective model
    sig = "cashprof,events,fundamentals,leadlag,liquidity,momentum,news,profgrowth,qualityind,residmom,residual," \
          "reversal,risk,seasonal,tugofwar,turnover,valuation"
    eff = effective_signature(spec, sig)
    seen = {json.loads(line).get("effSig") for line in (ROOT / "lab" / "ledger.jsonl").read_text().splitlines()}
    assert eff not in seen


def test_blend_gives_each_block_equal_weight():
    """The prediction is the mean of the z-scored inner composite and the z-scored (signed) reversal."""
    spec = _spec()
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({f: rng.uniform(-0.5, 0.5, n) for f in resolve_features(spec)})
    df["date"] = np.repeat(pd.bdate_range("2020-01-01", periods=4), n // 4)
    m = fit(spec, df)
    pred = m.predict(df)

    def z(x):
        s = pd.Series(x)
        g = s.groupby(df["date"].to_numpy())
        return ((s - g.transform("mean")) / g.transform("std")).to_numpy()
    comp = z(df["cbop_assets"]) + z(df["gp_assets"]) - z(df["accruals"]) - z(df["issuance"])
    expect = (z(comp / 4) + z(-df["resid_rev_1m"])) / 2
    assert np.allclose(pred, expect)


def test_spec_runs_on_the_synthetic_market(ctx):
    from unpriced.features.panel import build_panel
    from unpriced.lab.walkforward import PanelIndex, walk_forward
    spec = _spec()
    feats = resolve_features(spec)
    panel = build_panel(ctx, feats, horizons=[5])
    oos, blocks, _ = walk_forward(PanelIndex(panel), spec, "all")
    assert len(blocks) > 0 and len(oos) > 0 and np.isfinite(oos["pred"]).mean() > 0.99


def test_horizon_reaches_every_level_of_a_nested_ensemble():
    from unpriced.lab.specs import neighbors
    spec = {k: v for k, v in _spec().items() if k not in STRIP}

    def horizons(s):
        yield s["horizon"]
        for m in s.get("members", []):
            yield from horizons(m)
    assert set(horizons(with_horizon(spec, 21))) == {21}
    h21 = [s for s in neighbors(spec) if s["name"].endswith("~h21")]
    assert len(h21) == 1 and set(horizons(h21[0])) == {21}
    assert set(horizons(spec)) == {5}                       # the original is not modified


def test_flat_ensembles_are_unchanged_by_the_horizon_fix():
    from unpriced.lab.specs import initial_specs, neighbors
    ens_all = next(s for s in initial_specs() if s["name"] == "ens_all")
    old = json.loads(json.dumps(ens_all))
    old["horizon"] = 21
    for m in old["members"]:
        m["horizon"] = 21
    assert with_horizon(ens_all, 21) == old
    n = next(s for s in neighbors(ens_all) if s["name"].endswith("~h21"))
    assert [m["horizon"] for m in n["members"]] == [21, 21]
