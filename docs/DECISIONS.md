# Decisions

Append-only log of choices that affect how results should be read.

## 2026-11-03: UnpricedX design (replaces the V1 prototype in PrototypeVersions/Unpriced)
- **Discovery on history, proof only live.** V1 tried to learn everything from a forward record of
  40 megacaps, which would take years to show anything. The lab now uses ~20 years and ~1,000
  stocks; the forward record is for confirmation.
- **Cross-sectional ranks, not 120 binary bets vs SPY.** Removes the shared market-timing bet that
  made every V1 forecast on a given day move together.
- **Next-open execution from frozen files.** No intraday job; robust to GitHub schedule delays.
- **Time-ordered early stopping.** V1's boosted model used scikit-learn's random validation split,
  which leaks with overlapping labels; on pure noise it produced 20-day probabilities from 0.27 to 0.67.
- **Statistical industries.** Avoids applying today's classification to the past and works without SEC access.
- **Pre-registered initial experiments and provisional champion (`ens_all`)**, fixed before any
  real-data result was seen.
- **Gates**: IC t ≥ max(3, Bonferroni over trials); PSR of net long–short ≥ 0.95; holdout IC t ≥ 2
  and positive net. Deflated Sharpe is reported but not gated (with heterogeneous trials, including
  single factors, its trial-variance term made every realistic signal fail).
- **Promotion** by asymptotic confidence sequences on weekly paired blocks, minimum 26 blocks. The
  finite-sample empirical-Bernstein version was tried first: with ICs bounded only by [−1, 1] it would
  need about ten years to confirm an IC of 0.02, so it is kept for reference only.
- **AI filing reader is forward-only**, because a language model has seen the outcomes of filings
  before its training cutoff.

## 2026-11-03 (evening): accounting change after the first real-data sweep
Made after seeing the first real-data results, so recorded here in full.
- **What we saw:** learned models rank stocks with real skill (development IC ≈ 0.016, t ≈ 4.5; the
  provisional champion's sealed-holdout IC 0.026, t 3.5, positive in every holdout year), but a weekly
  top-minus-bottom decile rebuilt from scratch each week replaced ~60% of each leg, and costs of
  ~14% a year erased a 6–14% gross spread.
- **Change:** the primary economic test now uses the same hysteresis the live portfolio always used
  (enter in the top/bottom 10%, keep until a name leaves the top/bottom 30%; long-only keeps names until
  rank 40). The from-scratch version is still reported as `longShortFull`. Gates, eras and thresholds
  are unchanged. `metricsVersion` 2 marks entries scored this way; earlier entries remain in the ledger.
- **Why it is not moving the goalposts:** the lab was scoring a portfolio the live system never trades.
  Re-scoring the same model is not counted as a new trial; the holdout re-looks it causes are logged and
  capped like any other.
- **Also:** trials are now counted by the model actually fit (`effSig`), so specs that collapse to the
  same features when data is missing are not double-counted (36 → 30), and the search explores around
  the three best models instead of stopping when the single best one's neighbors are exhausted.

## 2026-11-03 (night): stricter search, holdout and live statistics; inputs saved with every forecast
Prompted by the second real-data sweep and by GPT's cross-review of the design.
- **Search discipline.** The automatic search spent ~30 trials chaining small hyperparameter tweaks of one
  model (each raising the significance bar for everything after it). Now: at most 6 automatic trials per
  sweep, only around models with an IC t-stat ≥ 2, at most two modifications deep, structural changes
  (drop a feature family, change horizon) before hyperparameters, and readable names (`root~mod~mod`).
- **Live slots.** One slot per distinct fitted model (duplicates retired); exploratory challengers that failed
  the gates must be pre-registered models, not tweaked variants.
- **Holdout looks.** Every distinct model scored on the sealed 2022+ years raises the holdout bar
  (Bonferroni over looks, never below t = 2) and looks are capped at 3 a week and 30 a year.
- **Live bands.** The confidence sequence now uses a Newey-West long-run variance so persistent market
  regimes cannot make it too narrow; tested on autocorrelated null data (≤ 8% false alarms over ten years
  of weekly looks at ρ = 0.4). Median time to confirm IC 0.02 moved from ~119 to ~126 weeks.
- **Null controls.** Each sweep runs pre-registered models on data whose outcomes are shuffled among the
  stocks of each day and logs how often the gates pass (lab/null_controls.jsonl). Not counted as trials.
- **Recomputable forecasts.** Each snapshot now stores the exact ranked inputs every model saw, plus a
  fingerprint of that session's price rows and of the price store (idea borrowed from UnpricedZ).
- **SEC identification.** The first SEC attempt was refused (HTTP 403); the User-Agent now follows SEC's
  documented "<name> <email>" format, and refusals log SEC's explanation.

## 2026-11-03 (late): the paper portfolio holds at most 3 names from one statistical sector
- **What prompted it.** The first portfolio decision (from the 2026-11-03 forecast, filled at the
  2026-11-04 open) picked ten chip and hardware makers (MU, AMD, LRCX, AMAT, MRVL, WDC, TER, ASX, GLW,
  ALAB). That is one bet on one theme, not a test of stock selection. The decision was made after
  seeing the portfolio's composition and before any of its returns were known.
- **Change.** From the next rebalance decision on (expected from the 2026-11-10 forecast), at most 3 of
  the 10 holdings may come from one *statistical sector*: groups of about 50 stocks whose market-residual
  returns moved together over the past year, built the same way and on the same calendar-anchored
  January/July refresh as the statistical industries, so they use only past data. Held names count
  toward the cap and the lowest-ranked excess holding is sold. Names with too little history to be
  grouped are not capped. The 2026-11-04 orders stay exactly as decided.
- **Why sectors, not the existing industries.** The ~40 statistical industries (about 25 stocks each)
  split the theme across three groups, so a cap of 3 per industry would still have held six chip names.
  With groups of about 50 (~20 groups) the whole complex is one group and a cap of 3 gives MU, AMD,
  LRCX, BHP, JCI, FCX, CAT, STT, CCJ, NUE; groups of about 120 (~8) start merging unrelated industries
  (e.g. JCI and CAT with semiconductors). The size was chosen by looking at that night's groups, not at
  any backtest result, and will not be tuned on results.
- **Lab.** The lab's long-only test now calls the live portfolio's own selection function, so history and
  live follow the same rule. `metricsVersion` 3 marks entries scored this way; version-2 entries remain in
  the ledger. The primary tests (IC and the hysteresis long-short) do not change, so gates are unaffected.
  This Saturday's sweep re-scores everything anyway, because SEC data now adds fundamental families
  (new `dataSig`); re-scoring the same model is not a new trial.
- **Forecasts are untouched.** The cap changes which ranked names the paper portfolio buys, not the
  ranks that are frozen and scored. Each order now records the cap and the sector of every target.

## 2026-11-05: operational repair of timing and publication
- **Observed:** the November 4 morning schedules ran hours after the open. The latest daily job
  stayed green even though Pages waited ten minutes, timed out, and canceled its deployment.
  The forecast code would choose a later entry session if an unfrozen forecast ran late, changing
  the next-open task relative to the training labels.
- **Timing:** add 18:23 and 20:23 ET weekday attempts and 02:23 ET Tuesday–Saturday retries, keeping
  the existing morning attempts. The first complete, timely run freezes the same daily task;
  later attempts remain no-ops. GitHub cron remains best effort.
- **Deadline:** fix entry to the next exchange session after the data session. Check the open both
  before fetching and immediately before freezing. Missing it produces a visible operational error
  (exit 78), no new forecast, and no new paper order; no retroactive or shifted-entry forecast.
  Paper-account mutation follows the final check so a slow forecast cannot append orphan fills.
- **Publication:** one serialized Pages workflow, outside the state-job lock, checks out current main,
  deploys with an explicit environment and a twenty-minute timeout, and then checks hashes of the
  actual public HTML, assets, JSON and Hub export against the uploaded artifact. Errors are failures,
  not ignored steps. A public deployment manifest distinguishes a site rebuild from a forecast issue.
  Queued state jobs also check out current main; integrity must pass before their commits are saved.
- **Scope:** no model, feature, holdout, gate, or promotion-policy changes. No historical forecast,
  experiment, score, initial order, or registered result is rewritten. Regression tests cover late
  starts, crossing the deadline during computation, holiday/DST calendars, and stale public files.

## 2026-11-05: duplicate challenger; site wording
- **Bug.** Two live challengers, `gbm_all` and `gbm_all_h21-h5`, are the same fitted model: the
  neighbour tweak "h5" turned the 21-day variant back into `gbm_all` (same spec hash `d90c9d52`). The
  one-slot-per-model check only looked at models re-scored under the current accounting, and
  `gbm_all_h21-h5` never was, so it kept a slot. The check now identifies every live model from its
  spec, and the next registry update retires the duplicate. Its frozen forecasts stay in the record
  as they are; they are identical in substance to `gbm_all`'s, so no comparison was affected.
- **Lab page.** It listed every past evaluation of a model (91 rows for 66 ideas); it now shows each
  experiment's latest evaluation. Years with fewer than 60 out-of-sample sessions are no longer drawn
  in the by-year chart (the champion's "2007" bar was two December days).
- **Wording.** The site now says what it does in plain language ("Can it pick stocks better than
  chance?"), describes the evening timing introduced on 2026-11-05, names models by what they are,
  and links to UnpricedHub. No rule, gate or record changed.

## 2026-11-05: review fixes from the Risk Lab's author; benchmark; narrower AI reader
Prompted by an outside review (GPT, author of UnpricedZ). All points below were checked and accepted.
- **Missing-exit look-ahead (bug, research only).** The backtest portfolios dropped stocks whose
  5-day exit price was missing *before* choosing holdings, i.e. they knew in advance which stocks
  would stop trading. Now holdings are chosen from every ranked stock, a missing exit counts as a 0%
  return for that slot, and a day is skipped only if most exits are missing (a data gap, not a stock
  event). `METRICS_VERSION` 3 → 4. Old ledger lines stay as they were; the Saturday sweep re-scores
  every idea under version 4, and the site shows the version beside each result so both are visible.
  The ranking measure (IC) is computed separately and did not change; the gates that use long-short
  net returns can move either way under version 4, and the gate rules themselves are unchanged.
  Live forecasts and the live paper account were not affected (they never see future prices).
- **Benchmark.** The simple rule "favor last week's losers" (`factor_ret_1w`) scored nearly the same
  development IC as the champion blend (0.0154 vs 0.0156). It now runs live with role `benchmark`:
  forecast, frozen and scored like every model, exported to the Hub as role `baseline`, never
  promoted. If the champion cannot beat it live, that is the finding.
- **Hub export cutoff.** `informationCutoff` was a fixed 17:30 ET; it is now the forecast's own
  `decidedAt`, which is the true moment after which nothing else can enter it.
- **AI filing reader narrowed before its first read.** One question, on earnings releases only
  (8-K item 2.02): did management raise, maintain, lower, withdraw or first give guidance, with the
  supporting sentence quoted, and an explicit "unclear". A keyword rule reads the same text. Two
  shadow challengers (champion + AI guidance; champion + rule guidance) test whether the AI adds
  anything beyond the rule. Each reading records model, prompt version, read time, size and tokens.
  A reading counts only for forecasts frozen after it finished, is graded from the first open after
  it finished (previously: from the filing's reaction session), and reading has a 15-minute budget so
  it cannot delay the forecast. No reading has happened yet (no API key), so nothing is rewritten.
- **Not changed:** gates, eras, promotion rule, holdout. The three tree challengers that gave
  identical scores on Nov 3–4 are handled by the duplicate fix above plus Saturday's re-score.

## 2026-11-06: AI reader was missing most press releases (bug)
- **Bug.** The reader found an earnings 8-K's press release only when its file name contained
  "ex99"/"ex-99". Many companies name it otherwise (e.g. `q3pressrelease.htm`, `exhibit991.htm`),
  so on the first night 71 of 150 readings saw only the 8-K cover page and correctly answered
  "unclear" (median 4,000 characters of text versus 22,000 overall). The reader now takes the
  exhibits whose declared document type is EX-99.x from the filing's EDGAR index page, with the
  file-name guess only as a fallback, and gives the cover page a smaller share of the text budget.
- **Effect on the record.** The 2026-11-05 readings stay as they were (append-only). An "unclear"
  reading contributes 0 to the guidance challengers, so the Nov 5 forecast's AI and rule challengers
  simply had less coverage than intended; no champion, benchmark or portfolio forecast was affected.
  Those filings are not re-read. The prompt is unchanged (`guidance-1`).

## 2026-11-06: daily-cycle schedule written in UTC
GitHub ran the daily workflow's `timezone: America/New_York` crons as UTC times. The intended
18:23 and 20:23 ET evening attempts fired at 13:23 and 15:23 ET (before the close, so no-ops), and
the first real evening attempt was "02:23", which ran at 21:23 ET plus queue delay. On 2026-11-05 the
forecast was frozen at 19:16 ET only because the evening check dispatched the cycle by hand. The crons
are now plain UTC times, with ET equivalents in comments, giving attempts from 17:40 ET onward.
Timing only: no forecast, rule, gate or frozen file changed. The cycle's own deadline check is unchanged.
The Hub's `hub.yml` uses the same `timezone:` form and probably has the same problem; that is the Hub's
repository to fix.

## 2026-11-08: two research features in new families (proposal, PR from the weekly research session)
- **What.** `news` (`ret_1w_nonews`, `news_ret_1m`: last week's return on sessions without an SEC filing,
  and last month's market-adjusted return on filing sessions) and `seasonal` (`season_amn`: same calendar
  month minus other months, years 1–10). Two queued specs, `gbm_all_news` and `gbm_all_season`, each equal
  to the pre-registered `gbm_all` plus the new features. Two new trials.
- **Why new families.** Adding a feature to an existing family would silently change the features of the
  champion and every challenger at the next refit. In new families no existing model changes (checked:
  every metrics-v4 ledger entry keeps its `effSig`).
- **Side effect.** The data signature gains `news,seasonal`, so the first sweep after merge re-scores the
  pre-registered specs on it (re-scores, not new trials) and gives the provisional champion its usual
  holdout look on the new signature (same model, so the holdout look count does not rise; it uses one of the
  three weekly slots).
- **Bug fix found on the way (`models.fit`).** A gbm fit crashed when a feature had values only in the
  validation block (all-missing in the training part). Such features are now dropped from that fit. Any fit
  that worked before is unchanged; no live forecast was affected (a crash would have been visible).

## 2026-11-11: no repository links on the site; dates shown in New York time
- **Site.** At the owner's request the site no longer links to the GitHub repository. The forecast file's
  details (path, lock-in time, full SHA-256 and how the hash chain works) open in a popup instead.
- **Dates.** Timestamps are now shown in New York time for every viewer; previously a viewer outside US
  time zones could see the evening's lock-in date as the next day. Display only.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-11-15: two research features in new families (proposal, PR from the weekly research session)
- **What.** `residual` (`resid_rev_1m`: last month's return net of market and statistical-industry exposure,
  betas from the year before the month, divided by residual volatility) and `turnover` (`turnover_1m`: average
  dollar volume over market value; `stmom_1m`: rank of last month's return times rank of turnover). Two queued
  specs, `gbm_all_season_residrev` and `gbm_all_season_stmom`, each equal to the best development model
  `gbm_all_season` plus the new feature(s). Two new trials.
- **Why.** The evidence says the models rank stocks (dev IC t ≈ 5.6, holdout t ≈ 3) but costs take nearly all of
  the long-short edge. Both ideas are published as surviving costs better than raw reversal (Blitz et al. 2013;
  Medhat & Schmeling 2022).
- **New families**, so no existing model's features change (every existing `effSig` is unchanged). As on
  2026-11-08 the data signature gains `residual,turnover`, so the next sweep re-scores the pre-registered specs on
  it (re-scores, not trials) and gives the provisional champion its usual holdout look.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-11-22: two research features in new families (proposal, PR from the weekly research session)
- **What.** `tugofwar` (`nr_freq_1m`: share of last month's sessions with a positive overnight and a negative daytime
  return; `pr_freq_1m`: the mirror pattern, as a control) and `leadlag` (`ind_lead_1w`: last week's market-adjusted
  return of the biggest third of the stock's statistical industry, excluding the stock). Two queued specs,
  `gbm_all_season_residrev_tow` and `gbm_all_season_residrev_leadlag`, each equal to `gbm_all_season_residrev` (best
  development model by net hysteresis long-short) plus the new feature(s). Two new trials.
- **Why.** Dev IC is strong but the edge is short-horizon reversal with ~78% turnover per rebalance, so costs leave a net
  long-short too small for the PSR gate. The tug-of-war count is slow-moving (Akbas, Boehmer, Jiang & Koch 2022, JFE);
  the lead-lag is a weekly cross-stock channel not yet tried (Hou 2007, RFS).
- **New families**, so no existing model's features change. As on 2026-11-08 and 2026-11-15 the data signature gains
  `leadlag,tugofwar`, so the next sweep re-scores the pre-registered specs on it (re-scores, not trials) and gives the
  provisional champion its usual holdout look.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-11-23: pre-registered trading-rule trials (written before any result was computed)
- **Why.** The models rank stocks (holdout IC ≈ 0.02, t ≈ 3) but trading costs take the edge: the hysteresis
  long-short makes about +3% a year gross on the holdout and −1.7% net. Promised to the owner on 2026-11-05: test a
  small, pre-declared set of portfolio rules that trade less, each counted as a trial and gated on after-cost returns.
- **What is tested.** Only *how the champion's ranks are traded*, never the ranks. Every rule is applied to the same
  out-of-sample walk-forward predictions of the current champion (`ens_all-c3743f03`, spec frozen, recomputed by the
  normal walk-forward on the current data), through the lab's long-only test, which calls the live portfolio's own
  `select_holdings`. The current rule (10 names, keep until rank 40, at most 3 per statistical sector, trade every
  5 sessions) stays the default and its results do not change (regression test); it is the comparison, not a trial.
- **The four rules (and no others):**
  1. `rule_hold10`: trade every 10 sessions instead of 5 (holdings are left alone at the in-between rebalance).
     Novy-Marx & Velikov (2016, RFS, "A taxonomy of anomalies and their trading costs"): lower rebalancing frequency
     is the first-order cost mitigation for high-turnover signals; Gârleanu & Pedersen (2013, JF): trade slowly
     toward the aim portfolio when costs are large relative to the signal's decay.
  2. `rule_exit80`: keep a held name until it falls below rank 80 (instead of 40). Novy-Marx & Velikov's buy/hold
     spread; DeMiguel, Martin-Utrera, Nogales & Uppal (2020, RFS): with costs, the optimal policy has a no-trade
     region and trades only names whose signal has moved a lot.
  3. `rule_n20`: 20 names, keep until rank 80, at most 6 per sector (the current 10/40/3 scaled to 20 names).
     More names dilute stock-specific noise so a weak signal is held more steadily; DeMiguel et al. (2020) find
     cost-aware portfolios spread over more names.
  4. `rule_hold10_exit80`: rules 1 and 2 together (Gârleanu & Pedersen: trade both less often and less per trade).
- **Not tested, and why.** Volatility-scaled exposure: scaling the money invested by a volatility estimate holds
  cash part of the time, so the "excess over SPY" would mix market timing into a stock-selection test, and the
  champion's walk-forward output does not carry the raw volatility estimate (adding it would change shared
  code). Sector-cap variants: the cap of 3 was set on 2026-11-03 for concentration, not cost, with a promise not
  to tune it on results.
- **Trials and gates (unchanged rules, applied to the rule's after-cost excess over SPY).** Each rule is one
  development trial in `lab/ledger.jsonl` (status `rule-evaluated`, so it raises the trial count and, if it is
  looked at on the holdout, the holdout-look count, exactly like a model). Development gate: positive annual
  after-cost excess over SPY and PSR of the per-period excess ≥ `devNetPsrMin` (0.95). Holdout gate: annual
  after-cost excess over SPY > `holdoutNetSpreadMin` (0), scored by `lab/runner.py` on the sealed 2022+ years,
  development passers best first, within the weekly (3) and yearly (30) holdout caps. The IC gates do not apply
  because a rule does not change the ranks (the champion's IC is what it is).
- **Decision rule, fixed now.** If exactly one rule passes both gates, it runs live as a *second* paper portfolio
  beside the current one (own files, from the next rebalance, never backfilled, shown separately). If several
  pass, the one with the highest development Sharpe of after-cost excess over SPY is chosen. If none pass, that is
  recorded here and nothing live changes. The current paper portfolio is never replaced by this test.
- **How it is run.** `python -m unpriced.cli rules` (ops request `{"command": "rules"}`) evaluates the rules in
  `lab/rules/*.json` once per data signature; it does not run the model sweep, refit live models, or touch any
  forecast. Its report is `lab/rules/last_run.json`. The Saturday sweep ignores these files.

## 2026-11-23 (result): no trading rule passed; nothing live changes
Run by ops request `rules` on the real store (`lab/rules/last_run.json`, four `rule-evaluated` ledger lines; development
2006–2021, 705 five-session periods, champion `ens_all-c3743f03`). Annual figures; excess is after costs, over SPY.

| Rule | Gross | Costs | Excess | Sharpe of excess | PSR | Turnover / rebalance | Dev gate |
|---|---|---|---|---|---|---|---|
| current rule (comparison, not a trial) | 18.6% | 3.3% | +3.2% | 0.18 | 0.76 | 50% | – |
| `rule_exit80` | 17.3% | 2.5% | +2.8% | 0.17 | 0.74 | 37% | fail (PSR) |
| `rule_n20` | 16.8% | 2.7% | +2.1% | 0.13 | 0.70 | 40% | fail (PSR) |
| `rule_hold10` | 13.8% | 2.0% | −0.2% | −0.01 | 0.48 | 29% | fail |
| `rule_hold10_exit80` | 13.1% | 1.5% | −0.4% | −0.03 | 0.46 | 22% | fail |

- **Reading.** Every rule cut costs, as intended, but gave up more gross return than it saved: the champion's edge
  decays within about a week (it is mostly short-term reversal), so holding names longer or keeping weaker names
  costs more than the trading it avoids. None reaches PSR ≥ 0.95, so none was looked at on the holdout (no
  holdout look used). The current rule itself (PSR 0.76) would not pass either.
- **Consequences.** No second paper portfolio. The current paper portfolio, gates, eras and promotion are unchanged.
  The development trial count rises by four (102 → 106), which slightly raises the IC bar for later models.
  These rules are not re-tuned; a future rule idea needs its own pre-registered entry here.

## 2026-11-29: residual momentum and a fast/slow ensemble (proposal, PR from the weekly research session)
- **What.** One feature in a new family, `residmom` (`resid_mom_12_1`: return from 12 months to 1 month ago net of market
  and statistical-industry exposure, betas and residual volatility from the year *before* that window, divided by
  residual volatility). Two queued specs: `gbm_all_season_residrev_tow_residmom` (the best development model by net
  long-short, `gbm_all_season_residrev_tow`, plus this feature) and `ens_fast_slow` (equal-weight z-score ensemble of
  `gbm_all_season_residrev_tow` and a slow gbm on momentum, risk, fundamentals, valuation, `season_amn` and
  `resid_mom_12_1`; both members on the 5-session target, so the walk-forward purge is the same as for any h5 model).
  Two new trials.
- **Why.** Costs, not ranking skill, are the binding problem: dev IC t ≈ 6 but net long-short +3.5%/yr at 77% turnover,
  PSR 0.77 < 0.95; the 2026-11-23 rules trial showed that trading the same ranks more slowly loses more gross return than
  it saves. Residual momentum is slow and is published as about twice as profitable, risk-adjusted, as total-return
  momentum (Blitz, Huij & Martens 2011), which fails here. Blending a fast with a slow signal is the textbook cost lever
  (Gârleanu & Pedersen 2013; Novy-Marx & Velikov 2016).
- **Mixed-horizon ensembles were considered and not used**: the walk-forward purge uses the ensemble's own horizon, so an
  h21 member inside an h5 ensemble would train on labels that overlap the test block. Not needed here; noted for later.
- **New family**, so no existing model's features change. As before, the data signature gains `residmom`, so the next
  sweep re-scores the pre-registered specs on it (re-scores, not trials) and gives the provisional champion its usual
  holdout look.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-12-06: cash-based operating profitability and a fixed-sign quality composite (proposal, PR from the weekly research session)
- **What.** One feature in a new family, `cashprof` (`cbop_assets`: trailing-twelve-month operating income plus operating
  cash flow minus net income, over total assets; first-reported XBRL values, effective the session after the filing). Two
  queued specs: `factor_cbop_assets` (the feature alone with its literature sign, a benchmark) and `ens_quality`
  (equal-weight z-score average of the fixed-sign factors `cbop_assets`, `gp_assets`, `accruals`, `issuance`; nothing is
  fitted). Two new trials.
- **Why.** The learned models rank stocks but lose the edge to ~77% turnover, and their after-cost long-short is unstable
  between weekly re-runs of the same spec (`gbm_all`: from −3.7% to +2.1% a year over the last five sweeps, as refit blocks
  and the sampled training dates move with each new week). The fixed-sign fundamentals factors are the only signals that are
  positive after costs in every sweep (`factor_gp_assets` +3.2% to +3.9% a year, PSR 0.95–0.98, IC t ≈ 3.3, just under the
  bar), but gross profit is tagged by only ~55% of filers. Cash-based operating profitability subsumes accruals and beats
  accrual-based profitability (Ball, Gerakos, Linnainmaa & Nikolaev 2016, JFE), and the proxy covers ~78% of filer-quarters;
  quality composites are more reliable than their parts (Asness, Frazzini & Pedersen 2019).
- **Proxy, stated plainly.** The paper builds the measure from balance-sheet working-capital changes and adds back R&D. We
  have the cash flow statement, so the numerator is operating income + CFO − net income: CFO − NI removes accruals, and
  operating income in place of net income undoes interest, taxes and non-operating items. It does not add back R&D and
  scales by current, not lagged, assets.
- **Shared code.** `_fund_matrix` gains an optional `frame` argument (default unchanged; regression test). The synthetic
  market gains `operating_income_ttm` and `cfo_ttm` columns derived from existing values, with no new random draws.
- **Test fix.** `tests/test_research_2026_11_29.py` looked for its specs only in `lab/queue/`; the 2026-12-05 sweep moved them
  to `lab/queue/done/`, so the test failed on main (workflow commits do not trigger CI, so nothing showed it). It now looks in
  both places; the assertions are unchanged.
- **New family**, so no existing model's features change. As before, the data signature gains `cashprof`, so the next sweep
  re-scores the pre-registered specs on it (re-scores, not trials) and gives the provisional champion its usual holdout look.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-12-13: exchange-holiday price rows became phantom sessions (bug; affected live forecasts and scores)
Found by the weekly research session while checking the Hub's independent scores against the lab's own.
- **Bug.** Yahoo prints index quotes on NYSE holidays; the price store holds one `^VIX` row on each of 2026-05-25,
  2026-09-07 and 2026-11-26. Every date x ticker matrix is built on the union of dates, so each such row became an
  empty "session" for all ~1,000 stocks. Lookbacks and forward windows that crossed it counted one session too few,
  and a lookback that landed exactly on it was missing for every stock. Older history has no such rows.
- **Effect on the frozen live record (not rewritten; append-only).**
  - Forecasts: inputs that looked back exactly onto a phantom row were missing for every stock (treated as neutral) on
    2026-11-04 (42-session lookbacks), 2026-11-19 (126-session: six-month momentum family), 2026-11-27 (previous-day
    return), 2026-12-03 (one-week return; the benchmark `factor_ret_1w` forecast that day is a constant, i.e. carries no
    information) and 2026-12-10 (10-session lookbacks). Rolling-window inputs crossing 2026-11-26 used one fewer real day.
  - Lab scores (`live/scores.jsonl`): the 5-session scores of the forecasts from 2026-11-19, 11-20, 11-23 and 11-24 were
    measured over 4 real sessions (exit one session early), so they differ from the Hub's scores of the same forecasts
    (e.g. `gbm_all` 2026-11-20: lab +0.097, Hub −0.132). The Hub's scores are the correct ones for those four forecasts.
    The 5-session score of 2026-11-18 and the 1-session score of 2026-11-24 ended on the holiday and could not be computed;
    after this fix the next daily cycle appends them once, measured over the correct windows (scoring a frozen forecast
    late is not a backfill; no forecast is added or changed). The wrong rows stay in the file and in the live confidence
    sequences (at most one of the 4-5 weekly blocks per comparison so far, e.g. the 2026-11-24 block of `factor_ret_1w` vs
    `ens_all`); every comparison is still "undecided" with intervals far wider than these differences, so no verdict
    depends on them.
  - The paper portfolio counts its own cycle runs, not price rows, so its rebalance schedule was not affected.
- **Effect on the lab.** All three dates are in the sealed holdout era (2022+). Holdout labels and features crossing them
  were slightly off (3 of ~1,230 holdout sessions); this week's holdout results (including `ens_quality`'s pass) are not
  re-run because of this, and the next scheduled re-score uses the corrected data. No gate, era or rule changes.
- **Fix.** `drop_non_sessions` removes rows on dates the NYSE calendar says were closed, but only if fewer than half the
  usual number of tickers have a row that day (so a calendar error cannot delete a real session). It is applied when
  matrices are built, when the store is written, and in the site's AI-reader check. Regression tests:
  `tests/test_holiday_rows.py`. Without the fix, a 21-session lookback (one-month reversal, a core input of every model)
  would have been missing for every stock on about 2026-12-28.
## 2026-12-13: industry-relative quality composite (proposal, PR from the weekly research session)
- **What.** One feature in a new family, `qualityind` (`quality_ind`: the same fixed-sign composite as `ens_quality` —
  `cbop_assets`, `gp_assets`, −`accruals`, −`issuance`, each a within-date percentile rank among research-universe members,
  missing counted as neutral, averaged over all four — minus the stock's statistical-industry mean, at least 5 members).
  One queued spec, `ens_quality_ind`: a one-member ensemble of that factor (the lab treats single factors as benchmarks
  that never reach the holdout or live; fixed-sign composites run as ensembles, as `ens_quality` does). One new trial.
- **Why.** `ens_quality` is the first model to pass every gate (2026-12-13 sweep), with thin margins (dev IC t 3.69 vs
  bar 3.54; holdout t 2.42 vs 2.39; holdout IC negative in 2025). Its raw composite is partly an industry bet (gross
  profitability is structurally high or low by industry, and banks often lack the tag), and the live portfolio caps holdings
  at 3 per statistical sector. Novy-Marx (2013, JFE, section 6): controlling for industries "dramatically improves" value
  and profitability strategies; Asness, Porter & Stevens (2000): industry-relative characteristics predict better.
- **Chosen without looking at any backtest of it.** Success and failure criteria are in the spec; the composite is not
  re-weighted or pruned on the result.
- **Considered and deferred:** a blend of quality with residual momentum (`resid_mom_12_1` has never been scored as a
  stand-alone factor here, so the case for it rests on outside evidence only).
- **New family**, so no existing model's features change. The data signature gains `qualityind`, so the next sweep
  re-scores the pre-registered specs on it (re-scores, not trials) and gives the champion its usual holdout look.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-12-19 (result): `ens_quality_ind` failed the development gate
Recorded by the weekly research session of 2026-12-20 from `lab/ledger.jsonl` (2026-12-19 sweep, 130 trials, IC bar 3.55).
`ens_quality_ind`: dev IC 0.0056, t 4.07 (above the bar and above `ens_quality`'s 3.69 of 2026-12-13, so its stated IC
criterion was met), but net long-short +2.0% a year with PSR 0.91 < 0.95, so it failed the gate and was not looked at on the
holdout. Reading: removing the industry component made the ranking steadier but took away part of the after-cost return, so
here some of the quality premium is industry-level. As promised, it is not re-tuned.

## 2026-12-20: profitability growth and a quality+growth composite (proposal, PR from the weekly research session)
- **What.** One feature in a new family, `profgrowth` (`op_growth`: trailing-twelve-month operating income minus its value
  four fiscal quarters earlier, over total assets four quarters earlier; first-reported XBRL values, effective the session
  after the filing). One queued spec, `ens_quality_growth`: the champion's composite (`cbop_assets`, `gp_assets`, −`accruals`,
  −`issuance`) plus `op_growth` with its literature sign, equal-weight z-scores, nothing fitted. One new trial.
- **Why.** The champion passes every gate with thin margins, and the industry-relative variant has just failed on after-cost
  returns. All four members measure the profit *level* (or financing); the change in profits is a separate, slow,
  documented predictor (Akbas, Jiang & Koch 2017, TAR; Hou, Mo, Xue & Zhang 2021, RoF, dRoe; Asness, Frazzini & Pedersen 2019,
  quality "growth" pillar). Stated risk: Lim, Sotes-Paladino, Wang & Yao (2023) find the effect weaker for large firms.
- **Proxy, stated plainly.** No 8-quarter regression on quarterly gross profit (gross profit covers ~55% of filers, quarterly
  values are not stored): year-over-year change in TTM operating income, scaled by assets (not book equity) so firms with small
  or negative equity are not extreme.
- **Chosen without looking at any backtest of it.** Success/failure criteria are in the spec; members are not re-weighted,
  dropped or swapped on the result.
- **Considered and not proposed:** a second idea this week. Leverage/distress ("safety") signals are flattered or distorted by
  the survivors-only price history, and residual momentum still has no stand-alone record here; one trial is better than two.
- **Bug fix (site only).** `site_build._cum` and `_cumprod` treated a NaN daily value as a number, so one missing IC (the constant
  `factor_ret_1w` forecast of 2026-12-03) turned every later point of that model's cumulative-IC series on the site into null.
  Missing values now add nothing. No record file changes; `site/data/*.json` is rebuilt by the next cycle.
- **New family**, so no existing model's features change. The data signature gains `profgrowth`, so the next sweep re-scores
  the pre-registered specs on it (re-scores, not trials) and gives the champion its usual holdout look.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.

## 2026-12-26 (result): `ens_quality_growth` passed development, failed the holdout
Recorded by the weekly research session of 2026-12-27 from `lab/ledger.jsonl` (2026-12-26 sweep, 131 trials at its
evaluation, IC bar 3.55). Development: IC 0.0085, t 4.11 (above `ens_quality`'s 3.69 of 2026-12-13), net long-short +3.1% a year,
PSR 0.96, turnover 4%, so its stated success criteria were met. Holdout (4th look this period): IC 0.0111, t 2.42 below the holdout
bar 2.50; net long-short positive (+5.6%). It does not run live; `ens_quality` stays champion. As promised, it is not re-tuned.

## 2026-12-27: quality + residual-reversal blend (proposal, PR from the weekly research session)
- **What.** One queued spec, `ens_quality_resrev`: an ensemble with two equally weighted blocks, (1) the champion `ens_quality`
  nested unchanged (`cbop_assets`, `gp_assets`, −`accruals`, −`issuance`) and (2) `resid_rev_1m` with its literature sign (−1).
  Each block is z-scored by date; nothing is fitted. No new feature, so the data signature does not change and no re-scores are
  triggered. One new trial.
- **Why.** The binding problem is unchanged: the slow quality composite survives costs but has a thin IC (it and both of its
  variants sit right at the gates), while the fast models rank much better but lose the edge to ~77% turnover; slowing the fast
  ranks (2026-11-23 rules) and blending two learned gbms (`ens_fast_slow`) did not fix that. Combining characteristics lowers
  costs because rebalancing trades cancel out (DeMiguel, Martín-Utrera, Nogales & Uppal 2020, RFS); the residual part is the only
  significant part of short-term reversal (Da, Liu & Schaumburg 2014, MS; Blitz, Huij, Lansdorp & Verbeek 2013, JFM).
- **Partner chosen on the literature, not on a backtest**: `factor_ind_rel_1m` has a positive-net development record here and was
  deliberately not used; `resid_rev_1m` has no stand-alone record. Weights are fixed at 1:1; success/failure criteria are in the spec.
- **Bug fix (lab, no effect on any existing model).** `with_horizon` and the sweep's horizon neighbour set the horizon only one
  level deep, so the h21 neighbour of a nested ensemble would have kept h5 inner members (a learned inner member would then have
  trained on the wrong target). Both now recurse. Flat ensembles (`ens_all`, `ens_quality`, all ledger specs so far) get exactly the
  same specs as before (regression test in `tests/test_research_2026_12_27.py`).
- **Hub.** This session had no access to PrototypeVersions/UnpricedHub or UnpricedZ, so Hub notes, Risk Lab exports, the Hub/lab
  score comparison and `docs/HUB_SITE_PLAN.md` were not handled this week.
- **Not changed:** gates, eras, promotion, portfolio rules, holdout, any frozen file.
