"""A quote printed on an exchange holiday (Yahoo's ^VIX on Thanksgiving) must not become a session."""
import numpy as np
import pandas as pd

from unpriced.calendar import sessions
from unpriced.data.prices import drop_non_sessions, price_matrices
from unpriced.live import scoring


def _prices(with_holiday_vix: bool) -> pd.DataFrame:
    days = sessions("2026-11-02", "2026-12-11")
    rng = np.random.default_rng(0)
    rows = []
    for t in [f"S{i}" for i in range(40)] + ["SPY", "^VIX"]:
        px = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
        rows.append(pd.DataFrame({"date": days, "ticker": t, "open": px, "high": px, "low": px, "close": px,
                                  "adj_close": px, "volume": 1e6, "split": 0.0}))
    if with_holiday_vix:
        rows.append(pd.DataFrame({"date": [pd.Timestamp("2026-11-26")], "ticker": "^VIX", "open": 27.18, "high": 27.5,
                                  "low": 26.5, "close": 26.8, "adj_close": 26.8, "volume": 0.0, "split": 0.0}))
    return pd.concat(rows, ignore_index=True)


def test_holiday_row_is_dropped_and_matrices_match_clean_data():
    assert pd.Timestamp("2026-11-26") not in sessions("2026-11-20", "2026-11-30")
    dirty, clean = price_matrices(_prices(True)), price_matrices(_prices(False))
    assert pd.Timestamp("2026-11-26") not in dirty["adj_open"].index
    pd.testing.assert_frame_equal(dirty["adj_open"], clean["adj_open"])
    # one-week return on 2026-12-03 must exist for every stock (it was all missing before the fix)
    c = dirty["adj_close"]
    assert (c / c.shift(5)).loc["2026-12-03"].notna().all()


def test_five_session_score_window_spans_the_holiday_correctly():
    o = price_matrices(_prices(True))["adj_open"]
    tickers = [f"S{i}" for i in range(40)]
    r = scoring.realized(o, pd.Timestamp("2026-11-20"), 5, tickers)
    expected = o.loc["2026-11-30", tickers] / o.loc["2026-11-20", tickers] - 1   # 11-23,24,25,27,30
    pd.testing.assert_series_equal(r, expected, check_names=False)
    # the forecast whose window ended on the holiday is scoreable again
    assert scoring.realized(o, pd.Timestamp("2026-11-19"), 5, tickers).notna().all()


def test_real_sessions_are_never_dropped():
    p = _prices(False)
    assert len(drop_non_sessions(p)) == len(p)
    # a full cross-section on a date the calendar calls closed is kept (calendar error guard)
    extra = p[p["date"] == p["date"].max()].assign(date=pd.Timestamp("2026-12-12"))   # a Saturday
    both = pd.concat([p, extra], ignore_index=True)
    assert len(drop_non_sessions(both)) == len(both)
