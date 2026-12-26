# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(with the usual 0.x caveat: minor versions may break the API).

## [Unreleased]

## [0.7.0] - 2026-12-26

A diagnostics release for conformal inference: two guards against the CWZ
refit absorbing the effect it is meant to test (the interpolating-ridge
regime, I-5, and the absorbed-share diagnostic, I-6), both documented in
`docs/known-issues.md` and `docs/methodology.md` §5.9–5.10. It also makes
the cross-validated `AugSynth` fit several times faster on wide panels
(many donors, few pre-periods). No tolerance changes; estimates and
p-values move only by rounding. The one API change is a new field on the
frozen `ConformalTestResult` dataclass, which breaks hand-construction of
that result (hence a minor bump under the 0.x caveat). The R parity suite
drops its `pandas`/`pyarrow` dependency, and two exploratory case-study
notebooks are removed.

### Added

- A `UserWarning` from `conformal_pvalue` / `conformal_test` (and therefore
  `conformal_interval`) when the CWZ refit under `h0` absorbs the null
  instead of testing it: the residuals keep under 5 % of the RMS a synthetic
  control that cannot reproduce a post-period level shift must leave. This
  is the signature of a ridge-augmented `AugSynth` whose donor pool is as
  large as the window (roughly `J >= T`) or whose `lambda_` is tiny relative
  to `var(y)`: the refit interpolates every `h0`, the p-value stops
  responding to `h0`, the interval runs to its search bounds and
  `placebo_in_space` ratios explode, while the classical `Synth` is
  unaffected. The `conformal_interval` truncation warning now names the
  regime. Documented in `docs/known-issues.md` I-5, `docs/methodology.md`
  §5.9 and the `conformal_interval` docstring; reproduced synthetically in
  `tests/unit/test_inference_interpolation.py`. No estimate, p-value or
  tolerance changes.
- `docs/methodology.md` §5.10 and `docs/known-issues.md` I-6: the conformal
  refit under the null can absorb the effect it is testing. On trending
  (cumulative-sum) outcomes with a rich donor pool the full-window refit
  follows an injected step through simplex re-weighting (and, for
  `AugSynth` with as many donors as periods, ridge interpolation), on top of
  the fixed-effect share `T1/T` of §5.6, so `conformal_pvalue` can fail to
  reject effects that `placebo_in_space` ranks first and `simulate_power`
  reports a flat-zero curve. Confirmed faithful to CWZ 2021 and R
  `augsynth`; documented with a synthetic reproduction, the decomposition
  of the absorbed share, its moderators, and the identity
  `p(panel - delta on post, h0=0) == p(panel, h0=delta)` that makes a
  non-monotone p-value in the injected effect the already-known §5.5
  curve. Two unit tests pin the identity and the absorbed share.
- `ConformalTestResult.absorbed_share`: the share of the gap under test,
  `att_ - h0`, that the refit under the null explained away before the
  statistic read the residuals (`1 - mean(post residuals) / (att_ - h0)`,
  `nan` at `h0 == att_`). `conformal_test` now emits a `UserWarning` once
  it reaches 0.75 while the gap exceeds the point fit's pre-period RMSPE —
  the regime of §5.10 in which a large p-value is weak evidence against the
  tested effect; skipped when the absorbed-null guard above already fired
  on the same call. `conformal_pvalue` is unchanged and stays silent on it,
  being the per-refit primitive of `conformal_interval` and
  `simulate_power`. The field is appended to the frozen dataclass; code
  constructing `ConformalTestResult` by hand must now pass it.
- `docs/spec-desempenho-augsynth.md` — performance specification (in
  Portuguese) for `AugSynth.fit` and the LOO-CV of lambda in particular, for
  the one-treated × 500-donor case. Stage 1 is implemented (see Changed); the
  rest is a proposal.
  It carries the measured baseline and profile, the two proposed internal
  changes (dual-form ridge with one decomposition per fold; NNLS with a
  uniqueness certificate and the current Clarabel path as fallback), the
  candidate table, acceptance criteria, a staged plan and the decisions left
  to the maintainer. Measured against 0.6.0, before stage 1.

### Changed

- The R parity suite converts R data.frames to Polars directly
  (`tests/validation_against_r/_r_frames.py`, adapted from
  [#22](https://github.com/mrcsvg/augsynth-py/pull/22) by @GuiMarthe) instead
  of going R -> pandas -> polars. The `validation` extra now installs `rpy2`
  alone; `pandas` and `pyarrow` are dropped from it. Column schemas seen by
  the tests are unchanged except that R integers arrive as `Int64` rather
  than `Int32`. Library code was never affected: `src/` has no pandas.
- `AugSynth.fit` with a cross-validated `lambda_` does one eigendecomposition
  per fold, on the smaller of the two Gram matrices, instead of one `J x J`
  solve per fold and grid point (stage 1 of the performance specification).
  With the default 50-point grid and 500 donors the fit is 8x to 21x faster
  (48 and 12 pre-periods); at 39 donors x 75 periods, 1.2x. Same
  estimator and same selected `lambda_`; results move only by rounding.
  `lambda_ = 0` keeps the previous direct solve. When the factorization
  itself fails, the LOO-CV error names the held-out period but no `lambda`,
  since one factorization serves the whole grid.

### Removed

- The NR-35 (`04_nr35_trabalho_em_altura`) and Jericoacoara airport
  (`04_jericoacoara_airport`) case-study notebooks, their builder and fetch
  scripts, and the AEAT panel CSVs under `notebooks/_data/`. Both were
  exploratory applications, not part of the package; the NR-35 work that
  mattered is already in the library (the post-dominated-window warning,
  `docs/methodology.md` §5.6, and the robustness module it motivated, §7).
  Last tracked at commit `096737a`. `brazil_states.geojson` stays: the
  showcase notebook uses it.

### Fixed

- The R parity workflow installs the R `GeoLift` oracle from
  `facebookincubator/GeoLift-Legacy`. In December 2026 upstream turned
  `facebookincubator/GeoLift` into Meta's Python package and moved the R
  package (2.7.5, unchanged) to the `-Legacy` repository, so
  `remotes::install_github("facebookincubator/GeoLift")` fails for want of a
  `DESCRIPTION` at the repository root. The README link and the local
  install instructions in `tests/validation_against_r/README.md` follow.

## [0.6.0] - 2026-10-08

The v0.6 milestone: refit-based robustness checks on a fitted estimator
(`augsynth_py.robustness`), plus two conformal-inference changes that landed
on `main` while it was being built: the post-dominated-window diagnostic and
the strict `p > alpha` acceptance rule in `conformal_interval` (#29), a
deliberate divergence from R `augsynth` and a behaviour change where
`p == alpha` is attainable. Existing estimator results are unchanged; the R
parity suite gains a third oracle, `SCtools` (with `Synth`, which it
consumes).

### Added

- **`augsynth_py.robustness`** — refit-based robustness checks on a fitted
  `Synth` / `AugSynth`, the v0.6 milestone:
  - `placebo_in_space(fit, *, mspe_limit=None, n_jobs=1, on_error="raise")`:
    in-space placebo test (ADH 2010 §III.B). Reassigns treatment to each
    donor with the real treated unit out of the pool, refits, and ranks the
    treated unit's post/pre RMSPE ratio among the placebos. The p-value
    counts the treated unit in the denominator (Abadie 2021 §5; equal to
    `SCtools::mspe.test`), so its floor is `1/(J+1)`. It has the form of a
    permutation p-value, not an exact test: excluding the real treated unit
    from the placebo pools means the units are not strictly exchangeable
    (`docs/methodology.md` §7.1). Optional ADH/SCtools pre-MSPE discard rule
    (`mspe_limit`), off by default; the treated row is never discarded.
    Undefined ratios are handled explicitly: a perfect pre-fit gives `inf`
    and ranks first, a `0/0` placebo is excluded from rank and p-value, a
    `0/0` treated statistic gives `pvalue = nan` with a warning, and when no
    placebo survives the discard rule / refit errors the p-value is 1 with a
    warning that it is uninformative. Returns `PlaceboInSpaceResult` with the
    per-unit `ratios` frame (ratio, rank, discarded flag, `lambda_`,
    `error`) and the long `gaps` frame for the spaghetti plot.
  - `leave_one_out(fit, *, donors="nonzero", tol=1e-6, n_jobs=1, on_error="raise")`:
    drops each contributing donor in turn and refits (ADH 2015 §4.4; Abadie
    2021 §6). "Contributing" is `|w| > tol`, negative `AugSynth` weights
    included; the `1e-6` default exists because Clarabel leaves ~1e-7 on
    weights that are zero in exact arithmetic. Returns `LeaveOneOutResult`
    with `att_full`, the per-donor `att` frame (ATT, delta to the full fit,
    weight, `lambda_`, `error`), the `att_range` envelope, `sign_stable`,
    the counterfactual `paths`, and `most_influential` — the donor whose
    removal moves the ATT most, so a contaminated donor is named rather than
    averaged into a range.
  - Both refit a `copy.deepcopy` of the fitted estimator, so its
    configuration carries over: a CV-selected `AugSynth` penalty is
    re-selected in every refit; `AugSynth(lambda_=x)` keeps `x`. Donors are
    reported by the string labels in `fit.units_`; the period column of
    `gaps` / `paths` keeps the user's time dtype. `joblib` parallelism via
    `n_jobs`; `on_error="record"` keeps failed refits as rows with an
    `error` column. `AugSynth`'s λ-at-grid-edge warning is aggregated into
    one summary per call and listed on the result as `lambda_at_boundary`.
  - Validation in three layers (`docs/methodology.md` §7.4): refits by
    composition against R `augsynth` on the same modified panel (paths and
    ATT at the documented `1e-4` tolerances); aggregation **exact** against
    `SCtools::mspe.test` fed with our fitted series, with R recomputing the
    pre-MSPE denominators from the series before the test runs (ratios
    within 6.3e-16 relative, p-values equal, with and without the discard
    rule); and a characterization run against genuine `Synth`/ipop placebos
    via `SCtools::generate.placebos` (`Synth(fixedeff=False)`, Spearman
    ρ = 0.97, marked `slow`), recorded, not asserted beyond ρ > 0.9.
    `leave_one_out` has no external oracle beyond composition. Clean-room
    audit in `docs/clean-room-audit-2026-10-08-robustness.md`; the claim is
    qualified — two `SCtools` source files were read to build the oracle
    harness, not translated.
- `augsynth_py.synth._panel.wide_to_long` (internal): inverse of
  `long_to_wide`, used to rebuild the panel a fitted estimator saw; and
  `periods_to_series`, which keeps the period dtype (`Datetime("ns")` no
  longer degrades to epoch integers) on the way back.
- Conformal inference now warns (`UserWarning`) on a **post-dominated
  window** — `n_post >= n_pre` with `fixedeff=True`. In that regime the CWZ
  full-window refit re-centres the treated unit on its full-window mean,
  which splits a constant effect between the blocks in the ratio
  `n_post : n_pre`; since the statistic scores the post positions only, it
  reads the smaller share while the permuted blocks pick up the inflated
  pre-period residuals. The test then loses power in the *wrong* direction —
  its p-value rises monotonically with the true effect — so a large p-value
  there is not evidence against a large effect. Verified on the NR-35 panel
  (`T0 = 5`, `T1 = 7`): injected reductions of 25/50/75/90 % move the block
  p-value 0.750 -> 0.833 -> 0.917 -> 0.917 -> 0.917, and the observed
  pre/post residual ratio is 1.400 against a predicted `T1/T0 = 1.400`.
  Both conditions are necessary: `fixedeff=False` removes the relocation on
  the same panels (the residual ratio falls to ~1.08), and the donor pool is
  not the moderator (reproduced from 2 to 30 donors). It is not automatically
  a remedy, though — dropping the re-centring can degrade the pre-period fit
  enough that the test still cannot reject; the reliable fixes change
  `T1/T0` itself (shorter window, longer pre-period). See
  `docs/methodology.md` §5.6. The check reads `fixedeff` off the fitted
  estimator with a `False` default, so a third-party estimator that does not
  expose it never triggers it, and it fires at parity rather than strictly
  past it because at `T1 == T0` there is no margin left.

### Changed

- **Behaviour change** (#29): `conformal_interval` now accepts `h0` iff
  `p(h0) > alpha`, not `>= alpha`. This is the set CWZ 2021 define
  (Algorithm 1) and prove coverage for, and it is exactly the acceptance
  region of the `p <= alpha` test that `simulate_power` counts as a
  detection. Before this change the two entry points could give opposite
  answers on the same fit, same data and same `alpha`. Output changes only
  where `p == alpha` is attainable: under the block scheme, when `alpha * T`
  is an integer (`T` in {20, 40, 60, ...} at `alpha = 0.05`; the
  `GeoLift_PreTest` fixture at `alpha = 0.10`). There the interval loses
  one grid step per side that sat on `p == alpha`, and its coverage moves
  from an undeclared `1 - alpha + 1/T` to the nominal `1 - alpha` (95%
  instead of 97.5% at `T = 40`). At `T == 1/alpha` the region is no longer
  unbounded for every dataset. This **deliberately diverges from R
  `augsynth`**, whose `compute_permute_ci` accepts `p >= alpha` (BFR 2021,
  Appendix A); the divergence is pinned by a new parity test. No API change;
  the power contract is untouched. The docs claim that `T <= 1/alpha` forces
  an unbounded interval is corrected to `T < 1/alpha` (`inference.py`,
  `methodology.md` §5.3), and the 2026-07-07 inference audit gets a dated
  note correcting its quotation of CWZ.
- `docs/methodology.md` gains §7 (robustness checks): the equation-level
  mapping of both diagnostics, the undefined-ratio and discard conventions,
  the warning/error policy, and the three-layer validation design.
- `SCtools` (and `Synth`, which it consumes) joins the R validation job
  (`.github/workflows/validation.yml`) as the oracle for the placebo
  aggregation; `augsynth` remains the oracle for every refit.
- `PlaceboInSpaceResult` and `LeaveOneOutResult` are declared
  `@dataclass(frozen=True, eq=False)`, like `ConformalTestResult`: they hold
  DataFrames, so the generated value `__eq__` raised `TypeError`; instances
  now compare by identity and are hashable.
- `docs/methodology.md` gains §5.6 for the post-dominated warning; the former
  §5.6 and §5.7 shift to §5.7 and §5.8.
- `tests/validation_against_r/test_conformal.py` silences the new warning at
  module level: the canonical `GeoLift_PreTest` window (90 days split at
  2021-02-15) is exactly 45 pre / 45 post, so every `fixedeff=True` fit on it
  is on the boundary. Those are parity tests — both implementations compute
  the same quantity in the same regime, which is the assertion — so the
  diagnostic is expected there. `test_power.py` is unaffected (15 post
  against 74-75 pre) and the Basque fixtures use `fixedeff=False`.
- `tests/unit/test_inference_interval.py::test_empty_acceptance_region_returns_nan_nan`
  now splits its `T = 60` panel at `t0 = 40` instead of `t0 = 30`. The test's
  mechanism is driven by `T` and the post-period ramp, not by the split (the
  acceptance region is empty at either), and the pre-dominated split keeps it
  out of the regime the new warning flags.

### Fixed

- `adjust_pvalues` no longer pushes a mathematically tied adjusted p-value
  past `alpha` (issue #29, scenario S4b). Raw conformal p-values are exact
  rationals (`k/T` under the block scheme), and `k/T == alpha` holds in float
  whenever it holds as a rational; the old floating-point adjustment broke
  that. Benjamini-Hochberg rounded `m/j` before multiplying, so e.g.
  `p = 1/83` at rank 20 of `m = 83` came out `0.05000000000000001` and
  silently failed the `p <= alpha` rule — 1,389 such cases at
  `alpha in {0.05, 0.10}` for `T <= 1000`, `m <= 200`. Bonferroni/Holm
  products such as `7 * (1/140)` landed an ulp *below* the tie
  (`0.049999999999999996`; the issue's report that they land above does not
  reproduce, and no Bonferroni/Holm case lands above at those alphas), which
  is harmless for `<= alpha` but not exact. The adjustment now reads each
  input as the smallest-denominator rational (denominator up to `10**6`)
  that rounds back to it, computes in exact `fractions.Fraction`
  arithmetic, and rounds once, so a tied adjusted value is `== alpha`.
  Inputs with no small-denominator rational behind them are used at their
  exact binary value. No API change; results differ from R's `p.adjust`
  (plain floating point, and it shows the same BH artefact) by at most a few
  ulps. New R parity test `tests/validation_against_r/test_adjust_pvalues.py`
  — `adjust_pvalues` had none — asserts agreement to `rtol=1e-14`.

## [0.5.0] - 2026-08-30

The accepted bundle of `docs/power-api-contract-review.md`, freezing the
`augsynth_py.power` public surface as the cross-package contract before the
`geoexp` sibling starts depending on it. Two deliberate breaking changes
(the estimator-hook rename and the strict `rng`), taken now while no
external code exists — hence a minor bump under the 0.x policy.

### Added

- `PowerEstimator`, `EffectType` and `DEFAULT_EFFECT_SIZES` are exported
  from `augsynth_py` (review R-1): downstream code — `geoexp` first — can
  type its own `estimator:` parameters and reference the documented default
  effect grid without reaching into `augsynth_py.power` internals.
- `PowerResults.params` / `PowerParams` (review R-2): every
  `simulate_power` result now carries a frozen record of the design that
  produced it (`treated`, `durations`, `effect_sizes`, `lookback_window`,
  permutation scheme, `side`, `ns`, and the estimator's `repr`), so
  per-candidate results are self-describing when market selection
  concatenates them. `alpha` and `effect_type` stay where they were, on
  `PowerResults` itself. The field defaults to None for direct
  construction, so rebuilding a `PowerResults` from a filtered
  `simulations` frame keeps working unchanged.
- `simulate_power`'s Notes now document the multi-run reproducibility
  pattern (`rng.spawn(n)` — one child generator per candidate, order
  independent) and the nested-parallelism split (parallelize across calls
  with `n_jobs=1` inside, since joblib does not nest workers)
  (review R-3).
- `docs/power-api-contract-review.md` — pre-freeze review of the
  `augsynth_py.power` public surface before it is frozen as the
  cross-package contract for the `geoexp` sibling. Its recommended bundle
  (R-1 through R-4) was accepted and is what this release implements.
- `docs/geoexp-bootstrap-spec.md` — bootstrap specification for the
  `geoexp` repository (project milestone v0.5, market selection): identity,
  first-release scope, repository skeleton, dependency and CI decisions,
  and the one-time PyPI trusted-publishing checklist. Moves to the new
  repo once it exists.

### Changed

- **Breaking**: the conformal estimator hook is now public —
  `_conformal_null_residuals(h0)` is renamed `conformal_null_residuals(h0)`
  on `Synth`, `AugSynth`, and the `_FittedSC` / `PowerEstimator` protocols
  (review R-1). It was already the documented extension point of the
  inference module; the underscore contradicted that role, and any object
  implementing the conformal-inference contract had to implement a
  private-named method. Third-party estimators implementing the old name
  must rename the method; behaviour is unchanged.
- **Breaking**: `simulate_power` now raises `ValueError` when a random
  permutation scheme (`permutation_type="iid"`, or `"block"` with a
  `block_size`) is requested without `rng`, matching `conformal_pvalue`'s
  existing stance (review R-4). Previously it silently substituted an
  unseeded generator, making the one output that feeds go/no-go decisions
  irreproducible. The deterministic default scheme still needs no `rng`.

## [0.4.0] - 2026-08-26

The v0.4 milestone: simulation-based power analysis and MDE for a given
treated set (`augsynth_py.power`), plus the inference-layer extensions it
builds on. Existing estimator results are unchanged; the numerical parity
suite against R is unaffected.

### Added

- `conformal_test` / `ConformalTestResult` — the transparent counterpart of
  `conformal_pvalue`: same test, bit-identical p-value, but returning the
  intermediate quantities between the refit-under-null residuals and the
  scalar p-value — the observed statistic, the permutation reference
  distribution it is ranked against (one statistic per permutation), the null
  residuals, and the p-value convention — so the observed post-period
  behaviour can be *shown* against the permutation distribution (histogram +
  observed line) instead of collapsing straight to `p`.
- Flexible permutation blocks: `conformal_pvalue`, `conformal_test`,
  `conformal_interval` and `simulate_power` accept `block_size`. With
  `permutation_type="block"`, an integer `block_size` switches from the
  deterministic cyclic-shift scheme to `ns` random shuffles of contiguous
  length-`block_size` blocks (within-block order preserved, add-one p-value
  convention, requires `rng`) — a caller-tunable middle ground between `iid`
  (`block_size=1` is equivalent) and the cyclic shifts, for serially
  dependent residuals when the `1/T` granularity of the deterministic scheme
  is too coarse. `block_size=None` (default) keeps the existing deterministic
  scheme, unchanged and still exactly R-parity-tested.
- `adjust_pvalues` — multiple-testing adjustment for collections of conformal
  p-values (per placebo window, candidate treated set, or outcome): Holm
  (default), Bonferroni, and Benjamini-Hochberg, matching R's `p.adjust`
  (`"holm"`, `"bonferroni"`, `"BH"`) and returned in input order.

- `augsynth_py.power` — simulation-based power analysis for a given treated
  set (v0.4 milestone). `simulate_power` runs GeoLift-style placebo-in-time
  simulations: sliding pseudo-treatment windows at the end of the panel
  (`lookback_window`), multiplicative effect injection by default
  (`1 + effect_size`, GeoLift's fractional-lift convention; additive
  available), a fresh estimator fit per simulation, and detection via
  `conformal_pvalue(h0=0)` at `pvalue <= alpha`. `PowerResults.power_curve()`
  aggregates detection rates (the zero-effect row is the empirical size) and
  `PowerResults.mde()` reads off the minimum detectable effect at a target
  power. The grid parallelizes with joblib (`n_jobs`), is reproducible under
  `permutation_type="iid"` for a given `rng` regardless of `n_jobs`, and
  R-compatible defaults follow `GeoLiftPower` (effect grid `0..0.25` by
  `0.05`, `lookback_window=1`, `alpha=0.1`). Parity is asserted against
  `GeoLiftPower` (`model="none"`, deterministic block scheme) in
  `tests/validation_against_r/test_power.py`; the estimator itself was
  already parity-tested, so that test isolates the simulation harness.

### Changed

- The planned sibling package is now named `geoexp` throughout the docstrings
  and docs that reference it, replacing the working name `geolift-py`. That
  name implied an association with Meta's GeoLift that this clean-room MIT
  project does not have. Documentation only — no code, API or behaviour
  changed.
- The package description no longer advertises "geo-experimentation tooling"
  (`pyproject.toml`, `README.md`). Per the package boundary recorded in
  `CLAUDE.md`, geo-experiment orchestration lands in the sibling; what ships
  here is generic synthetic control, and the description now says so.
- `AugSynth.fit` is roughly 35x faster when the ridge penalty is chosen by
  cross-validation (39.1s -> 1.1s on a 40-unit, 90-day panel with the 50-point
  auto-grid). `_loo_cv_lambda` was re-solving the simplex QP inside the lambda
  loop, but `Synth._solve_simplex_qp` takes no penalty argument, so each fold's
  `omega` is identical at every grid point: 3750 QP solves where 75 suffice.
  The solve is now hoisted to one per fold. This is caching, not a change of
  algorithm — `cv_path`, the selected `lambda_`, and every downstream estimate
  are bit-for-bit identical, which
  `test_loo_cv_omega_is_lambda_invariant` pins against the un-hoisted form.
  The cost mattered because power analysis (v0.4) refits in a loop, and market
  selection multiplies that by each candidate treated set.
- The `RuntimeError` raised when a CV fold fails now distinguishes the two
  steps: the simplex half reports the fold only (`LOO-CV simplex fit failed at
  held-out t=...`), since it is lambda-invariant and no longer runs inside the
  grid loop, while the ridge half still reports both (`LOO-CV ridge fit failed
  at lambda=..., held-out t=...`). Callers matching on the previous combined
  message need to update.

## [0.3.1] - 2026-08-09

Packaging and documentation only — no estimator behaviour changed, and the
numerical parity suite against R is unaffected.

### Added

- `numpy1` optional-dependency extra (`pip install "augsynth-py[numpy1]"`),
  resolving the dependency set against the numpy 1.x ABI for environments
  shared with libraries that cannot move to numpy 2 yet.
- `docs/compatibility.md`: supported dependency ranges, the cvxpy/numpy version
  boundary, and the constraints-file recipe for co-installing augsynth-py into
  an already-pinned environment.
- CI job `unit-tests-min-deps`, running the unit suite against the exact
  declared dependency floors on Python 3.11.
- README section "Treating more than one market", showing the treated-group
  form of `treated` with a runnable example.
- Regression test covering every iterable container accepted by `treated`
  (`list`, `tuple`, `set`, `frozenset`, `np.ndarray`, `pl.Series`, generator)
  across both estimators.

### Changed

- Lowered the `cvxpy` floor from `>=1.5` to `>=1.4.1`. cvxpy 1.4.1 already
  ships the CLARABEL solver `Synth` targets, and the previous floor made
  augsynth-py uninstallable alongside a `cvxpy<1.5` pin. Because cvxpy >= 1.8
  requires `numpy>=2.0.0`, the old floor also pulled numpy 2 into environments
  that were pinned to numpy 1.x.
- `treated` is annotated `Any | Iterable[Any]` instead of `Any` on `Synth.fit`,
  `AugSynth.fit` and `long_to_wide`. No behaviour change — multi-treated fits
  have worked since 0.3.0 — but neither the signature nor the README quickstart
  showed that a group was accepted, and it was reported as the feature being
  missing. The union collapses to `Any` for a type checker: it documents the
  group form where a reader looks first, it does not enforce it.

## [0.3.0] - 2026-08-03

First public release on PyPI. Everything below is new in the sense that no
earlier version was ever published; internally this tree evolved through the
v0.1 (classical SCM) and v0.2 (ridge ASCM) design milestones.

### Added

- `Synth`: classical simplex-constrained synthetic control
  (Abadie, Diamond & Hainmueller 2010; outcome-only Doudchenko & Imbens 2016
  form, analogue of R `augsynth(progfunc = "None", scm = TRUE)`), with
  optional unit fixed effects (`fixedeff=True` default).
- `AugSynth`: ridge-augmented synthetic control (Ben-Michael, Feller &
  Rothstein 2021, §2.3–2.4), with leave-one-out cross-validation of the
  ridge penalty (auto-grid or user grid) or a fixed `lambda_`.
- `conformal_pvalue` / `conformal_interval`: exact conformal inference for a
  constant post-period effect (Chernozhukov, Wuthrich & Zhu 2021, §3), with
  moving-block (default) and iid permutation schemes and refit-under-the-null
  residuals.
- Multi-treated fits: `treated` accepts an iterable of units; the effect is
  estimated on the treated-group mean.
- `conformal_interval` detects a non-contiguous acceptance region (accepted
  grid points with interior rejected gaps — demonstrated on the Basque panel,
  where the gap contains the point estimate itself) and emits a `UserWarning`
  clarifying that the returned bounds are the conservative min/max envelope
  (clean-room audit D-6, Recommendation 4).
- Numerical parity suite against R `augsynth` (`tests/validation_against_r/`),
  including exact p-value-curve parity on the Basque panel.
- PEP 561 `py.typed` marker; `mypy --strict` clean on `src/`.

[Unreleased]: https://github.com/mrcsvg/augsynth-py/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/mrcsvg/augsynth-py/releases/tag/v0.7.0
[0.6.0]: https://github.com/mrcsvg/augsynth-py/releases/tag/v0.6.0
[0.5.0]: https://github.com/mrcsvg/augsynth-py/releases/tag/v0.5.0
[0.4.0]: https://github.com/mrcsvg/augsynth-py/releases/tag/v0.4.0
[0.3.1]: https://github.com/mrcsvg/augsynth-py/releases/tag/v0.3.1
[0.3.0]: https://github.com/mrcsvg/augsynth-py/releases/tag/v0.3.0
