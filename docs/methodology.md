# Methodology

This document maps the code in `src/augsynth_py/` to the published literature.
Every public estimator should have an entry here citing the paper, the
specific equations, and any deviations from the original formulation.

This is the document the dissertation chapter is built from later. Keep it
honest and current.

## 1. Classical synthetic control (Abadie, Diamond & Hainmueller, 2010)

**Paper:** Abadie, A., Diamond, A., & Hainmueller, J. (2010). Synthetic
Control Methods for Comparative Case Studies: Estimating the Effect of
California's Tobacco Control Program. *Journal of the American Statistical
Association*, 105(490), 493–505.

**Code location:** [`src/augsynth_py/synth/classical.py`](../src/augsynth_py/synth/classical.py)
— class `Synth`.

**Estimator.** Given a treated unit $j=1$ and $J$ donor units, the synthetic
control assigns weights $w \in \Delta^J$ (the simplex) that minimize the
pre-period MSE between the treated outcome and the weighted donor outcomes.

Formally, with $X_1 \in \mathbb{R}^k$ denoting the pre-period feature vector
of the treated unit and $X_0 \in \mathbb{R}^{k \times J}$ the donor matrix:

$$
w^* = \arg\min_{w \in \Delta^J} (X_1 - X_0 w)^\top V (X_1 - X_0 w)
$$

where $V$ is a positive semi-definite weighting matrix over predictors. In
the canonical Abadie-Diamond-Hainmueller (2010) implementation $V$ is itself
optimized via a nested minimization (see Abadie et al., Section 2.2).

**Implementation notes.**

The shipped `Synth` estimator implements the **outcome-only, simplex-constrained
formulation** analyzed in Doudchenko & Imbens (2016) and adopted by the R
`augsynth` package with `progfunc = "None"`. Concretely, $X_1$ and $X_0$ are the
pre-treatment outcome trajectories themselves (no predictor optimization) and
$V$ is the identity, so the optimization reduces to

$$
w^* = \arg\min_{w \geq 0,\; \mathbf{1}^\top w = 1} \big\| y_1^{\text{pre}} - Y_0^{\text{pre}} w \big\|_2^2.
$$

The QP is solved with `cvxpy` using the Clarabel solver. Returned weights are
clipped at zero and renormalized so the simplex constraints hold to machine
precision.

When `fixedeff=True` (the default), each unit's pre-treatment mean is subtracted
from its full trajectory before the QP, then the treated unit's pre-period mean
is added back to the counterfactual. This is the analogue of
`augsynth(fixedeff = TRUE)` and is the form used throughout the showcase
notebook.

The Abadie-Diamond-Hainmueller (2010) form with predictor selection and nested
$V$ optimization is **not** implemented in this estimator; it will live in a
separate class if and when needed by an MVP user. It is not on the critical path
for the augmented variant (Ben-Michael, Feller & Rothstein 2021), which builds
directly on the simplex form above.

**Validation.** [`tests/validation_against_r/test_classical_synth.py`](../tests/validation_against_r/test_classical_synth.py)
asserts numerical agreement with
`augsynth(progfunc = 'None', scm = TRUE, fixedeff = TRUE)` on the `GeoLift_PreTest`
panel. The **counterfactual path** is compared strictly (`atol=1e-4, rtol=1e-4`,
i.e. ~1e-9 relative agreement on sales-scale data).

**Weights are not compared element-wise.** The simplex QP can have a flat
minimum along an affine subspace of equivalent convex combinations whenever
donor outcome trajectories are linearly dependent in the pre-period — common on
real geo panels with multiple similar markets. R `augsynth` and our Clarabel
solver land on different argmins of the *same* minimum, producing different
weight vectors that map to the same counterfactual. The invariants tested are
therefore the constraints (`w >= 0`, `sum(w) == 1`) and the synthetic path
itself.

**Numerical scaling.** Internally `_solve_simplex_qp` divides the outcome
matrix by its max absolute value before calling Clarabel. The simplex
constraint is scale-invariant, so this is purely a conditioning step — without
it, Clarabel falsely reports infeasibility on data with natural scales above
~10^6 (e.g. daily sales in BRL).

---

## 2. Augmented synthetic control (Ben-Michael, Feller & Rothstein, 2021)

**Paper:** Ben-Michael, E., Feller, A., & Rothstein, J. (2021). The
Augmented Synthetic Control Method. *Journal of the American Statistical
Association*, 116(536), 1789–1803.

**Code location:** [`src/augsynth_py/synth/augmented.py`](../src/augsynth_py/synth/augmented.py)
— class `AugSynth`, plus the private helpers `_ridge_augment`,
`_period_demean_pre`, `_fit_at_lambda`, `_loo_cv_lambda`, and
`_build_auto_lambda_grid`.

**Estimator.** AugSynth corrects the bias of classical synthetic control when
the pre-period fit is imperfect, by composing the simplex SCM weights
$\omega \in \Delta^J$ with a ridge augmentation $\gamma \in \mathbb{R}^J$
fit on the SCM residual. The effective AugSynth weights are
$\omega + \gamma$ (BFR 2021 §2.4 Lemma 1). They are real-valued and need
not lie on the simplex.

Given the pre-period donor matrix $Y_{0,\text{pre}} \in \mathbb{R}^{T_0 \times J}$,
the pre-period treated vector $Y_{1,\text{pre}} \in \mathbb{R}^{T_0}$, and
the simplex SCM solution $\omega$, the ridge augmentation solves

$$
\gamma \;=\; \arg\min_{\gamma \in \mathbb{R}^J} \big\| Y_{1,\text{pre}} \;-\; Y_{0,\text{pre}} (\omega + \gamma) \big\|_2^2 \;+\; \lambda \|\gamma\|_2^2
$$

with closed form

$$
\gamma \;=\; \big(Y_{0,\text{pre}}^\top Y_{0,\text{pre}} + \lambda I_J\big)^{-1} Y_{0,\text{pre}}^\top \big(Y_{1,\text{pre}} - Y_{0,\text{pre}} \omega\big).
$$

The counterfactual at every period $t$ is then

$$
\hat Y_{1,t}(0) \;=\; Y_{0,t}^\top (\omega + \gamma) \;+\; \mu_1
$$

where $\mu_1$ is the treated unit's pre-period mean (added back when
`fixedeff=True`). The bias decomposition `weights_ = scm_weights_ +
augmentation_weights_` is the BFR Lemma 1 surface and is asserted in
unit test U3 at `atol=1e-10`.

**Implementation notes.**

`AugSynth` composes the existing classical `Synth` estimator for $\omega$
(via `Synth._solve_simplex_qp`) with the ridge step in `_ridge_augment`,
then projects across the full period. This composition is the per-design-doc
D2 architectural choice: separate class, not inheritance, since the fitted-
object surface differs (`AugSynth` adds `lambda_`, `lambda_cv_path_`,
`synthetic_scm_`, `ridge_correction_`, `scm_weights_`,
`augmentation_weights_`).

Before the SCM and ridge solves, both donor and treated pre-period matrices
are **period-demeaned** by `_period_demean_pre`: at each pre-period column,
the donor-mean across donors is subtracted from every unit's value. This
absorbs time fixed effects in the ridge step. The simplex SCM is invariant
to this subtraction (since $\omega$ sums to 1, the period-mean cancels in
the objective); the ridge $\gamma$ is not. This is the M3.5 fix documented
in [`docs/clean-room-audit-2026-05-26-augsynth.md`](clean-room-audit-2026-05-26-augsynth.md)
§4.1 (deviation D-1). Without it, the augmented path diverges from R
`augsynth(progfunc='Ridge')` by orders of magnitude exceeding the D8
tolerance; with it, Test A passes strict on all three documented λ regimes.

The ridge is stated above as a $J \times J$ primal system. R `augsynth`
uses the equivalent $T_0 \times T_0$ dual; the two formulations produce
identical $\gamma$ under the Woodbury identity
$(X^\top X + \lambda I_p)^{-1} X^\top = X^\top (X X^\top + \lambda I_n)^{-1}$.
The primal is how the estimator is stated, because the $J \times J$ matrix is
the natural home of the donor-weight interpretation that BFR §2.4 Lemma 1
calls out. It is *computed* on whichever side is smaller: `_ridge_factor`
eigendecomposes the Gram matrix of dimension $\min(T_0, J)$ and `_ridge_solve`
rescales it for each $\lambda > 0$. The case $\lambda = 0$ solves the primal
normal equations directly, so a singular system still raises.

**Cross-validation.** Per BFR 2021 §3.2, $\lambda$ is selected by leave-one-
out CV over pre-treatment periods. For each candidate $\lambda$ and each
held-out pre-period $t$, `_loo_cv_lambda` refits $\omega$ and $\gamma$ on
the remaining $T_0 - 1$ rows and records the squared prediction error at
$t$. Neither $\omega$ nor the ridge factorization depends on $\lambda$, so each
fold costs one simplex solve and one eigendecomposition whatever the grid
size. The argmin over the grid is returned. The default grid (per design-doc
D6) is

$$
\Lambda \;=\; \mathrm{logspace}(-4, 4, 50) \cdot \mathrm{Var}(Y_{1,\text{pre}}),
$$

constructed by `_build_auto_lambda_grid`. The variance scaling mirrors the
numerical-scaling rationale used in classical `Synth` (see §1 above):
without it, a grid fixed in raw units misbehaves on series whose natural
scale differs by orders of magnitude. A `UserWarning` fires when CV selects
a grid endpoint, indicating the auto-grid was too narrow.

**Validation.** Three layers:

1. **Unit tests** ([`tests/unit/test_augsynth.py`](../tests/unit/test_augsynth.py)) cover the U1–U10 inventory from the design doc: closed-form `_ridge_augment` (U1), effective-weights-can-be-negative (U2), Lemma 1 decomposition (U3), large-λ limit collapses onto `Synth` (U4), small-λ OLS limit in the period-demeaned space (U5), boundary warning (U6), determinism (U7), perfect-donor regime (U8), input validation (U9), and CV interior-selection (U10). All green.
2. **Parity tests** ([`tests/validation_against_r/test_augsynth.py`](../tests/validation_against_r/test_augsynth.py)) compare `AugSynth` to `augsynth(progfunc='Ridge', scm=TRUE, fixedeff=TRUE)` on `GeoLift_PreTest`. Test A pins $\lambda$ at three regimes ($\{0.1, 1.0, 10.0\} \times \mathrm{Var}(Y_{1,\text{pre}})$) and asserts strict path agreement plus per-donor effective-weight agreement; Test B pins an 11-entry log-spaced grid and asserts the CV-chosen $\lambda$ matches R within one grid cell. On `GeoLift_PreTest`, both implementations select the same cell.
3. **Replication notebook.** Optional M6 milestone; not required for the v0.2 audit.

See [`docs/clean-room-audit-2026-05-26-augsynth.md`](clean-room-audit-2026-05-26-augsynth.md)
for the full deviation ledger (D-1 period demeaning; D-2 R-side CV argument
convention; D-3 `ridge_correction_` tolerance refinement; U4 / U5 unit-test
rewrites) and the empirical max-delta table.

---

## 3. Multi-treated pooling and L2 imbalance (P0.1)

Two cross-cutting facilities added for the geo-experimentation surface. Neither
introduces a new estimator: both are shared infrastructure consumed by
`Synth` (§1) and `AugSynth` (§2). They live in
[`src/augsynth_py/synth/_panel.py`](../src/augsynth_py/synth/_panel.py).

### 3.1 Multi-treated pooling

**References:** Doudchenko & Imbens (2016) and Ben-Michael, Feller & Rothstein
(2021) both frame synthetic control for a treated *unit*; the pooled-group
extension for a block treatment applied to several units at a common
intervention time is the standard reduction used by the R `augsynth` package.
R `augsynth` is the parity **oracle** here, not the definitional source.

**Code location:** [`long_to_wide`](../src/augsynth_py/synth/_panel.py) in
`_panel.py`. `treated` accepts either a single unit value or an iterable of unit
values.

**Method.** When `treated` names a group $G = \{g_1, \dots, g_m\}$, the treated
units are collapsed into a single fit target: their **elementwise mean** across
units at each time period,

$$
\bar y_{G,t} \;=\; \frac{1}{m} \sum_{g \in G} y_{g,t},
$$

placed at column 0 of the outcome matrix, with all $g \in G$ removed from the
donor pool. The estimator then fits this pooled series exactly as it would a
single treated unit. Consequently `actual_`, `synthetic_`, `att_`, and
`att_pct_` all refer to the treated-**group mean**; for a flow outcome the total
incremental effect is `att_` $\times\, m \times T_{\text{post}}$ (number of
treated units times number of post periods). `units_[0]` is the comma-joined,
string-sorted label of the treated group (e.g. `[2, 10]` labels as `"10,2"`).

**Why collapsing before demeaning is valid.** `Synth` subtracts each unit's
pre-period mean (`apply_unit_fixedeff`) before the QP. It would be equally
correct to demean every treated unit first and then average the demeaned
columns; the shipped code averages first and demeans once. These give the
identical result because **per-unit demeaning is a linear map applied
identically to each column, so it distributes over the cross-column average**
(collapse-then-demean equals demean-then-collapse). Averaging first is the
cheaper of the two equivalent orders. (This is a distributivity property of a
shared linear operator over an average — not a claim that two different
operations commute.)

**Validation.**
[`tests/validation_against_r/test_multitreated.py`](../tests/validation_against_r/test_multitreated.py)
designates `chicago` and `portland` as a hypothetical treated group on
`GeoLift_PreTest` and asserts the pooled counterfactual path matches
`augsynth`'s block-treatment fit strictly. Unit coverage for the pooling logic
(mean collapse, donor-pool removal, label formatting, order invariance) is in
[`tests/unit/test_multitreated.py`](../tests/unit/test_multitreated.py).

### 3.2 L2 imbalance diagnostics

**Paper:** Ben-Michael, Feller & Rothstein (2021), §3 — the pre-treatment fit /
imbalance quantity. The exact scalar reported (`l2_imbalance`,
`scaled_l2_imbalance`) mirrors what R `augsynth` surfaces; R is the parity
oracle, not the definitional source.

**Code location:** [`imbalance`](../src/augsynth_py/synth/_panel.py) in
`_panel.py`, exposed as the fitted attributes `l2_imbalance_` and
`scaled_l2_imbalance_` on both `Synth` and `AugSynth`.

**Definitions.** For a treated pre-period vector $y_{1,\text{pre}}$, donor
pre-period matrix $Y_{0,\text{pre}} \in \mathbb{R}^{T_0 \times J}$, and fitted
weights $w$,

$$
\text{l2} \;=\; \big\| y_{1,\text{pre}} - Y_{0,\text{pre}}\, w \big\|_2,
\qquad
\text{scaled} \;=\;
\frac{\big\| y_{1,\text{pre}} - Y_{0,\text{pre}}\, w \big\|_2}
     {\big\| y_{1,\text{pre}} - Y_{0,\text{pre}}\, w_{\text{unif}} \big\|_2},
\qquad w_{\text{unif}} = \tfrac{1}{J}\mathbf{1}.
$$

`l2_imbalance_` is the plain (unnormalized) residual norm in the space the
weights were fit in. `scaled_l2_imbalance_` divides it by the imbalance of the
uniform $1/J$ donor average. Because the scaled version is a **ratio of two
norms in the same space**, it is invariant to any constant normalization of the
norm — R's `l2_imbalance` uses the plain, unnormalized norm (so the two agree at
ratio 1.0 on the scaled quantity regardless of that convention).

**Zero-denominator (IEEE) convention.** When the uniform baseline fits
$y_{1,\text{pre}}$ exactly, the denominator is 0. The code follows the IEEE
semantics that an unguarded R division produces: denominator $> 0$ gives
$\text{l2}/\text{denom}$; denominator $= 0$ with $\text{l2} > 0$ gives `inf`;
$0/0$ gives `nan`.

**Space and weights per estimator.** `imbalance` is space-agnostic — the caller
supplies $y_{1,\text{pre}}$, $Y_{0,\text{pre}}$, and $w$ in whatever space the
weights were fit:

- **`Synth`** computes it in the **unit-fixed-effect-demeaned** space
  (`apply_unit_fixedeff`, §1) using the **simplex** weights $w^\ast$.
- **`AugSynth`** computes it in the **period-demeaned** space
  (`_period_demean_pre`, §2) using the **effective** weights $\omega + \gamma$
  (SCM plus ridge augmentation), matching R `augsynth(progfunc='Ridge')`. The
  choice of *weights* (effective, not SCM-only $\omega$) is what the parity test
  pins; the choice of *space* is immaterial for AugSynth because $\gamma$ sums to
  0 whenever $\lambda > 0$ and $\omega$ sums to 1, so the period-mean term
  cancels in the residual — only the weights choice is load-bearing.

**Validation.**
[`tests/validation_against_r/test_imbalance.py`](../tests/validation_against_r/test_imbalance.py)
asserts both `l2_imbalance_` (raw) and `scaled_l2_imbalance_` match
`augsynth` for `Synth` (`progfunc='None'`) and `AugSynth` (`progfunc='Ridge'`)
on `GeoLift_PreTest`. The AugSynth case is the one that pins the effective-weights
choice: had R used SCM-only $\omega$, both the raw and scaled numbers would
disagree. Unit coverage (the IEEE inf/nan branches, the ratio invariance) is in
[`tests/unit/test_imbalance.py`](../tests/unit/test_imbalance.py).

---

## 4. Generalized synthetic control (Xu, 2017)

**Paper:** Xu, Y. (2017). Generalized Synthetic Control Method: Causal
Inference with Interactive Fixed Effects Models. *Political Analysis*, 25(1),
57–76.

**Status:** Out of scope for v0.1; planned for v0.2.

---

## 5. Conformal inference for synthetic controls (Chernozhukov, Wüthrich & Zhu, 2021)

**Paper:** Chernozhukov, V., Wüthrich, K., & Zhu, Y. (2021). An Exact and
Robust Conformal Inference Method for Counterfactual and Synthetic Controls.
*Journal of the American Statistical Association*, 116(536), 1849–1864
(hereafter CWZ 2021).

**Code location:** [`src/augsynth_py/inference.py`](../src/augsynth_py/inference.py)
— public functions `conformal_pvalue`, `conformal_test`, `conformal_interval`
and `adjust_pvalues`, built on the private permutation core
(`_post_statistic`, `_permutation_distribution`, `_pvalue_from_distribution`,
`_permutation_pvalue`) and the estimator hook `conformal_null_residuals` on
both `Synth` (§1) and `AugSynth` (§2). None of these is a new estimator: they
operate on an already-fitted `Synth` or `AugSynth` (or, for `adjust_pvalues`,
on plain p-values).

**Estimator surface.** Three functions operating on any fitted estimator, plus
one p-value utility:

- `conformal_pvalue(fit, h0=0.0, *, permutation_type="block", block_size=None,
  side="two-sided", ns=1000, rng=None) -> float` — the conformal p-value for
  the null of a **constant** post-period effect equal to `h0`.
- `conformal_test(...) -> ConformalTestResult` — same arguments and same
  p-value as `conformal_pvalue`, but returning the full test object: the
  observed statistic, the permutation reference distribution it is ranked
  against, the null residuals, and the test metadata (§5.7).
- `conformal_interval(fit, *, alpha=0.05, grid_size=100,
  permutation_type="block", block_size=None, side="two-sided", ns=1000,
  rng=None) -> tuple[float, float]` — a $(1-\alpha)$ confidence interval for
  that constant effect, by test inversion.
- `adjust_pvalues(pvalues, method="holm") -> NDArray` — multiple-testing
  adjustment (Holm / Bonferroni / Benjamini-Hochberg) for collections of
  conformal p-values (§5.7).

### 5.1 Refit-under-null residual construction

CWZ 2021 (§3) tests $H_0$: the post-treatment effect is constant and equal to
$h_0$. The test is exact because, under $H_0$, the full-window residuals are
**exchangeable**. To realize that exchangeability the treated unit's
post-period outcomes are adjusted by $h_0$,

$$
\tilde y_{1,t} \;=\;
\begin{cases}
y_{1,t} & t \in \text{pre}, \\
y_{1,t} - h_0 & t \in \text{post},
\end{cases}
$$

and the synthetic control is **refit over the entire window** — all $T$
periods, not the pre-period only (for `fixedeff` the demeaning is likewise taken
over the full $h_0$-adjusted window). The residual handed to the permutation
core is the full-length $T$-vector $\hat u_t = \tilde y_{1,t} - \hat y_{1,t}(0)$
from that refit. This is the `conformal_null_residuals(h0)` hook on each
estimator.

The full-window refit is the load-bearing step: only a control fit on the
$h_0$-adjusted *full* window makes the pre- and post-period residuals draws from
a common law, which is what CWZ 2021 §3 requires for the permutation
distribution to be valid in finite samples. Refitting on the pre-period alone
and reusing those weights out-of-sample leaves post-period residuals with a
different distribution than the pre-period ones, breaking exchangeability.

**The point estimate stays pre-period-fit; only inference refits.** The reported
`att_` / `gap_` / `synthetic_` come from the pre-period counterfactual (§1, §2)
and are *not* recomputed here — the ATT is a pre-period-anchored quantity. The
refit-under-null is exclusively an inference construct: it produces exchangeable
residuals for the permutation test and never touches the point estimate.

> **Note (rejected shortcut).** An initial "no-refit" approximation — reuse the
> pre-period weights and set the post-period residual to $\text{gap}_t - h_0$ —
> was implemented first and **rejected**. Those residuals are not exchangeable
> (the pre-period residuals are in-sample, the post-period ones are not), and the
> resulting p-values did **not** match R `augsynth`. Do not reintroduce it as the
> default. (A no-refit *fast approximation* is a possible future opt-in for the
> `geoexp` simulation loop, never the exact path.)

### 5.2 Test statistic and permutation schemes

On the full-window residual vector $\hat u$, the CWZ test statistic is evaluated
on the **fixed post positions** (`_post_statistic`):

$$
S(\hat u) \;=\;
\begin{cases}
\sum_{t \in \text{post}} |\hat u_t| & \text{`side="two-sided"`}, \\
\sum_{t \in \text{post}} \hat u_t & \text{`side="right"`}, \\
-\sum_{t \in \text{post}} \hat u_t & \text{`side="left"`}.
\end{cases}
$$

CWZ's $1/\sqrt{T_1}$ normalization is constant across permutations, so it
cancels in the rank and is omitted. Three permutation schemes produce the
p-value:

- **`block` with `block_size=None`** (default, deterministic): the reference
  set is the $T$ cyclic shifts $\texttt{np.roll}(\hat u, j)$,
  $j = 0, \dots, T-1$, with the statistic re-read on the fixed post positions.
  Since the observed statistic ($j=0$) is always in the set,
  $p = \#\{j : S_j \ge S_\text{obs}\}\,/\,T$. This is the moving-block scheme
  of CWZ 2021 §3. **Granularity floor:** $p$ is a multiple of $1/T$ and peaks
  near $1/T$, so a $(1-\alpha)$ CI is only feasible when $T \gtrsim 1/\alpha$
  (e.g. a 95% interval needs $T \ge 20$ total periods).
- **`block` with an integer `block_size`** (random): `ns` random shuffles of
  the contiguous length-`block_size` blocks that partition $\hat u$ (the last
  block is shorter when $T$ is not a multiple). Within-block order is
  preserved, so serial dependence up to lag `block_size - 1` survives each
  permutation — a caller-tunable middle ground between `iid`
  (`block_size = 1` is equivalent to it) and the cyclic-shift scheme, for
  panels whose residuals are serially dependent but where the $1/T$
  granularity of the deterministic scheme is too coarse. Requires a
  non-`None` `rng`; `block_size` must lie in $[1, T)$ (at `block_size >= T`
  there is a single block and every shuffle is the identity). Uses the same
  add-one convention as `iid` below. There is no R oracle for this scheme —
  `augsynth`/GeoLift expose only the two CWZ schemes — so it is covered by
  unit tests (order preservation within blocks, `block_size=1` agreement with
  `iid`, reproducibility), not by a parity test.
- **`iid`**: `ns` random permutations drawn from `rng`, with the
  finite-sample-valid add-one convention
  $p = \bigl(1 + \#\{S_\text{perm} \ge S_\text{obs}\}\bigr)\,/\,(1 + ns)$
  (Phipson & Smyth 2010). Requires a non-`None` `rng`.

### 5.3 Confidence interval by test inversion

`conformal_interval` inverts the two-sided test: the $(1-\alpha)$ interval is
the acceptance region

$$
\mathrm{CI}_{1-\alpha} \;=\; \{\, h_0 : \texttt{conformal\_pvalue}(fit, h_0) > \alpha \,\},
$$

approximated on a finite grid centred at `att_` and spanning
$\pm 6\,\mathrm{sd}(\text{post gap})$ (with `0.0` always unioned in so the sharp
null is scored). Each grid point is a **separate refit-under-null**, so a CI
costs roughly `grid_size` refits. Only the **two-sided** test can be inverted
into a bounded interval — a one-sided acceptance region is a half-line, so any
other `side` raises `ValueError`.

**Auto-expansion / truncation guard.** The span is seeded from the
*point-estimate* gap dispersion, but each point is scored by the *full-window
refit* acceptance region, a different and often wider quantity (tight donors give
a small `sd`, yet a low-power conformal test accepts a broad range of $h_0$). If
an accepted endpoint reaches a grid boundary the span is doubled (centre,
`grid_size` and the unioned `0.0` preserved) and re-scored, up to 8 doublings.
If truncation persists at the cap a `UserWarning` is emitted and the widest
computed bounds are returned as a lower bound on the true interval. Under `block`
the $p(h_0)$ curve peaks near a well-specified $h_0$ and decays to a **floor of
$1/T$** (the $j=0$ identity shift always ties itself) at extreme $h_0$; when
$T < 1/\alpha$ that floor keeps $p(h_0) \ge 1/T > \alpha$ at *every* $h_0$,
so the acceptance region is **unbounded** and lands in exactly this
truncation/`UserWarning` branch. At $T = 1/\alpha$ exactly the floor equals
$\alpha$, is rejected, and the region can be bounded — the degeneracy comes
from the floor only strictly below $1/\alpha$.

The most common way to end in that branch is not a small $T$ but an
**interpolating refit**: a ridge-augmented `AugSynth` whose donor pool is as
large as the window ($J \gtrsim T$) or whose `lambda_` is tiny relative to
$\mathrm{var}(y)$ reproduces the $h_0$-adjusted treated series for every
$h_0$, so every grid point is accepted and the returned bounds are simply the
search bounds. §5.9 derives the condition and the `UserWarning` that flags it.

This is distinct from an **empty** acceptance region, which returns `(nan, nan)`
and which widening cannot fix. Empty requires the *peak* of $p(h_0)$ to fall
to $\alpha$ or below — driven by residual **non-exchangeability** (a poor /
trending fit), and only *possible* when $1/T \le \alpha$ (i.e. $T \ge 1/\alpha$);
it is **not** caused by, and does not occur under, the small-$T$
($T < 1/\alpha$) floor regime above.

**Boundary convention: strict $p > \alpha$ (issue #29).** The strict inequality
is CWZ 2021's: Algorithm 1 defines $C_{1-\alpha} = \{\theta : \hat p(\theta) >
\alpha\}$, Theorems 1 and D.1 are stated for $P(\hat p \le \alpha)$, and the
proof of Theorem 1 (App. H.3) identifies coverage with the event
$\hat p > \alpha$. It also makes the interval the exact acceptance region of
the $p \le \alpha$ test that power analysis counts as a detection (§6), so the
two entry points cannot give opposite answers on the same fit. The convention
is observable only when $p = \alpha$ is attainable — under `block`, when
$\alpha T$ is an integer ($T \in \{20, 40, 60, \dots\}$ at $\alpha = 0.05$;
$T = 90$ at $\alpha = 0.10$). There, under exchangeability, the size of the
test is $\lfloor \alpha T \rfloor / T = \alpha$ exactly (Theorem D.1); the
non-strict $p \ge \alpha$ would over-cover by $1/T$ (97.5% for a requested
95% at $T = 40$) and leave the region unbounded for every dataset at
$T = 1/\alpha$.

**Deliberate divergence from R.** BFR 2021 (Appendix A, after eq. A.1) write
the set as $\{\tau_0 : \hat p_{\tau_0} \ge \alpha\}$, and R `augsynth` follows
that: called as a black box on the aggregate reshape of `GeoLift_PreTest`,
its internal `compute_permute_ci` returns the $p \ge \alpha$ envelope at all
8 attainable $\alpha = k/T$ where the two rules differ, never the $p > \alpha$
one. At such $\alpha$ this package's interval is therefore one grid step
narrower than R's, by design; elsewhere the two coincide. The divergence is
pinned by `test_r_interval_inversion_uses_non_strict_boundary` in
[`tests/validation_against_r/test_conformal.py`](../tests/validation_against_r/test_conformal.py).

### 5.4 Validation

Parity is pinned in
[`tests/validation_against_r/test_conformal.py`](../tests/validation_against_r/test_conformal.py):

- **`block` p-value — exact.** Matches R `augsynth`'s conformal inference
  **exactly** at multiple $h_0$, for both `Synth` (`progfunc='None'`) and
  `AugSynth` (`progfunc='Ridge'`) on `GeoLift_PreTest`. The refit-under-null is
  what makes this hold; the rejected no-refit shortcut did not.
- **`iid` p-value — statistical.** Agrees with R `augsynth`'s conformal
  p-value within a documented Monte-Carlo tolerance (`0.03`) for a fixed `rng`
  and large `ns`; seeds do not transfer between R and Python, so exact parity is
  not expected on this path.
- **Confidence interval — transitive, plus a pinned boundary divergence.**
  R `augsynth`'s public output exposes no *aggregate* conformal CI (only
  per-period intervals), and our grid construction differs from R's, so the
  reported bounds are not compared directly. The interval is validated
  transitively: it is pure test inversion over `conformal_pvalue`, and
  $p(h_0)$ matches R exactly at every tested $h_0$. The inversion *rule* is
  checked against R's internal `compute_permute_ci` on a shared grid: R
  accepts $p \ge \alpha$, we accept $p > \alpha$ (§5.3), and the test asserts
  both that R's bounds are the non-strict envelope and that the two rules
  differ only at attainable $\alpha = k/T$.
- **Second fixture — the $p(h_0)$ curve on the Basque panel.** The block
  p-value also matches R exactly on the Abadie & Gardeazabal (2003) Basque
  panel (`Synth(fixedeff=False)`), at probes spanning the full structure of
  the curve — both $1/T$ floors, the left cliff, the rejected gap at the
  point estimate, and the off-centre peak (§5.5). An 89-point sweep of
  $h_0 \in [-12, 16]$ agreed with
  max $|p_\text{py} - p_\text{r}| = 4.4 \times 10^{-16}$ (one ulp; identical
  shift-counts $k/43$ at every point). This fixture needs only the `augsynth`
  R package, decoupling conformal parity from `GeoLift_PreTest`.

### 5.5 Interval asymmetry is a property of test inversion (I-1)

On the Basque panel (classical `Synth(fixedeff=False)`, treatment 1975) the
point estimate is `att_ = -0.6915` yet the 95% block interval is
`(-3.2169, 7.6864)` — skewed strongly positive, with `att_` far left of centre.
This was tracked as known-issue I-1 (opened 2026-07-07, resolved 2026-07-20)
under the suspicion of a defect in the grid construction, the null-refit, or
the interval extraction. It is none of these: the full $p(h_0)$ curve matches
R `augsynth` pointwise to one ulp (see §5.4), so R inverts the *identical*
acceptance region; the grid is symmetric about `att_` (§5.3); and the
extraction faithfully reports the accepted region's min/max. The asymmetry is
the method's.

What the curve actually looks like on this panel, identically in both
implementations:

- $p(h_0)$ is **non-monotone** and peaks at $h_0 \approx +4.5$ with
  $p = 36/43$ — nowhere near `att_`. It holds a broad high plateau over
  roughly $h_0 \in [+1, +5]$, decays through $p = 5/43$ at $+7.5$, and hits
  the $1/T$ floor at $+8.25$.
- On the left it collapses from $p = 17/43$ at $-3.0$ to the floor by
  $-3.75$ — a cliff.
- The acceptance region is **non-contiguous**: a rejected window at the
  $1/T$ floor sits essentially *at the point estimate* — $p = 1/43 \approx
  0.023 < \alpha$ for $h_0 \in$ roughly $[-0.70, -0.35]$ (0.05-step scan), a
  gap that contains `att_` $= -0.6915$ itself, flanked by $p = 3/43$ at
  $-0.75$ and $-0.25$. R returns the identical $1/43$ at the swept points
  (e.g. $h_0 = -0.5$). `conformal_interval` reports min/max of the accepted
  set, so the published $(-3.2169, 7.6864)$ silently **bridges** this gap:
  the non-contiguity caveat documented at the extraction step is not
  hypothetical — it binds on this very panel (audit D-6).

**Mechanism.** The test statistic is the *rank* of the post-window block sum
$\sum_{\text{post}} |\hat u_t|$ among all $T$ cyclic shifts of the full-window
residual vector, and the residuals come from a refit against a donor pool
whose convex hull cannot reach the treated series from below (no intercept
with `fixedeff=False`; the Basque Country sits near the top of the donor
span). Testing a *negative* $h_0$ raises the adjusted treated post-period
further above the hull: no simplex combination follows, residual mass
concentrates in the post window (share $0.79$–$0.96$ of $\sum_t |\hat u_t|$),
the post block ranks extreme, and $p$ dies. Testing a *positive* $h_0$ lowers
the treated post-period into the donors' range: the full-window refit
compromises between pre and post, spreading misfit across the window (post
share $\approx 0.48$, *below* the post period-share $23/43 \approx 0.53$), so
the post block ranks unexceptional among shifts and $p$ stays high across the
plateau.

The rejection *at* the well-specified null is the same geometry seen from the
other side: near $h_0 \approx$ `att_` the full-window refit drives the
pre-window residuals to near zero — the Basque pre-fit is exceptionally tight
— while the post window keeps its genuine dispersion, so the post block sum
ranks first among all $T$ cyclic shifts and $p$ sits on the $1/T$ floor.
Exchangeability of the full-window residuals, the premise of CWZ exactness,
fails *locally* through pre/post dispersion imbalance; only once $h_0$ is
far enough from the data to degrade the pre-fit as well does the post block
stop standing out — which is what produces the acceptance plateau away from
the point estimate.

Three practical consequences. First, a conformal interval from test inversion
need not be centred on — nor even *accept* — the point estimate: here
$p(\texttt{att\_}) = 1/43 < \alpha$, and `att_` lies inside the reported
bounds only because min/max bridges the rejected gap. Second, on panels like
this the reported bounds must be read as the **envelope** of a non-contiguous
acceptance set; the audit's D-6 recommendation (assert/flag contiguity at
extraction) is thereby upgraded from prudence to demonstrated need — and is
**implemented as of 2026-08-03**: `conformal_interval` now checks that the
accepted grid points are consecutive and emits a `UserWarning` naming the
number of interior rejected gaps when they are not, so the envelope can no
longer be misread silently as a connected interval. Third,
the Basque interval remains usable as a published illustrative example — the
entire curve, including the asymmetry, the plateau, and the rejected gap, is
shared exactly with the R reference — provided the text presents it as the
envelope of the acceptance region rather than as a connected interval.
Parity is pinned by `test_basque_pvalue_curve_matches_r_exact` in
[`tests/validation_against_r/test_conformal.py`](../tests/validation_against_r/test_conformal.py).

### 5.6 Post-dominated windows invert the test under `fixedeff=True`

The refit of §5.1 spans the **whole** window, and with `fixedeff=True` (the
default, matching R `augsynth`) it re-centres each unit on its full-window mean.
That re-centring is not neutral with respect to the effect being tested.

Let $\delta$ be a constant post-period effect, $T_0$ the pre-period length,
$T_1$ the post-period length and $T = T_0 + T_1$. The treated unit's
full-window mean moves by $\delta T_1 / T$, so subtracting it splits the effect
across the two blocks:

$$
r_{\mathrm{post}} \;=\; \delta \, \frac{T_0}{T},
\qquad
r_{\mathrm{pre}} \;=\; -\,\delta \, \frac{T_1}{T},
\qquad\Longrightarrow\qquad
\frac{|r_{\mathrm{pre}}|}{|r_{\mathrm{post}}|} \;=\; \frac{T_1}{T_0} .
$$

The statistic $S_q$ of §5.2 scores the post positions only. Once
$T_1 \ge T_0$ it is therefore reading the *smaller* share of the effect, while
the permuted blocks — which rotate pre-period positions into the scored window
— pick up the *inflated* share. Power does not merely degrade: it runs
backwards, and the p-value can rise monotonically with the true effect. **A
large p-value in this regime is not evidence against a large effect.**

Verified on the NR-35 panel of the former `notebooks/04_nr35_trabalho_em_altura.ipynb`
(removed from the repository in October 2026; last tracked at commit `096737a`) with $T_0 = 5$, $T_1 = 7$, 18 donors: injecting reductions of 25 %, 50 %, 75 % and
90 % into the treated series moves the block p-value from 0.750 to 0.833, 0.917,
0.917 and 0.917 — up, not down. The observed residual ratio is 1.400 against a
predicted $T_1/T_0 = 7/5 = 1.400$. On simulated panels the inversion appears at
every donor-pool size from 2 to 30, so the donor pool is not the moderator;
`fixedeff=False` on the same panels removes it entirely.

Both conditions are necessary, and together they are what
`_warn_if_post_dominated` checks before emitting a `UserWarning`: `fixedeff` is
read off the fitted estimator with a `False` default, so a third-party estimator
that does not expose it never triggers the diagnostic. The guard fires at parity
($T_1 \ge T_0$) rather than strictly past it, because at $T_1 = T_0$ the ratio
is already 1 and there is no margin left.

**The canonical `GeoLift_PreTest` conformal fixture sits exactly on this
boundary.** Its 90-day panel split at 2021-02-15 is 45 pre / 45 post, so every
`fixedeff=True` fit on it emits the guard. That is the fixture's window choice,
not a typical geo-experiment: a real GeoLift design evaluates a short treatment
window against a long pre-period (the power parity test here uses 15 post
against 74-75 pre) and stays far from the boundary. The R-parity tests silence
the warning at module level — both implementations compute the same quantity in
the same regime, which is what those tests assert.

**`fixedeff=False` is not automatically the remedy.** It does remove this
mechanism — on the NR-35 panel the residual ratio falls from 1.400 to ~1.084 as
the injected effect grows, i.e. the effect stays in the post block where it
belongs — but it also drops the re-centring the pre-period fit relies on there
(pre-period RMSPE 6.48 % against 5.49 % with it), so the pre-period residuals
remain large for a different reason and the test still does not reject. The
remedies that change the ratio itself are the reliable ones: shorten the
evaluation window ($T_1 \downarrow$) or lengthen the pre-period
($T_0 \uparrow$). On the same panel a 9/3 split reaches the $1/T$ floor at a
50 % injected reduction. Placebo-in-space inference uses no refit and is
unaffected either way. This fixed-effect share is one of three channels by
which the null refit can absorb the effect under test; the other two —
simplex re-weighting on a rich donor pool and ridge interpolation — are not
bounded by $T_1/T$ and are the subject of §5.10 (§5.9 for the interpolating
limit).

### 5.7 Cost note for `geoexp`

Because inference now refits the synthetic control once per $h_0$ (≈ `grid_size`
refits per CI), conformal inference is **no longer cheap**. The earlier
`geoexp` simulation fast-path assumption that conformal inference reuses the
pre-period fit (no refit) is **void**. A no-refit fast approximation remains a
possible future opt-in for the power-simulation loop, but it is not the default
and is not the exact CWZ path.

Note the scope of this: the cost is per *confidence interval*, which walks a
grid of $h_0$. A power simulation needs only a p-value at a single $h_0$
(`conformal_pvalue(fit, h0=0)`), which is one null refit on top of the point
fit — two fits per simulation, not `grid_size`. The power loop is therefore
viable on the exact CWZ path; it is `conformal_interval` that is expensive.

### 5.8 Null-distribution exposure and p-value adjustment

**`conformal_test` — the intermediate between residuals and p-value.**
`conformal_pvalue` collapses the permutation test to a scalar; `conformal_test`
runs the *same* test (same refit-under-null, same schemes, bit-identical
p-value for the same arguments and `rng` state) and returns a
`ConformalTestResult` carrying every intermediate quantity:

- `statistic` — the observed $S_\text{obs}$ on the post positions of the
  unpermuted residuals;
- `null_distribution` — $S$ recomputed for **each** reference permutation
  (length $T$ under the cyclic-shift scheme, with the $j=0$ identity as its
  first entry; length `ns` under the random schemes);
- `residuals` and `post_mask` — the full-window null residual vector the
  permutations acted on, and the positions the statistic is read from;
- `observed_included` — which p-value convention applies, so `pvalue` is
  recomputable from the exposed pieces:
  $p = \#\{S_j \ge S_\text{obs}\}/n$ when the identity is a member (cyclic
  shifts), $p = (1 + \#\{S \ge S_\text{obs}\})/(1 + n)$ otherwise;
- `absorbed_share` — the share of the gap under test, `att_ - h0`, that
  the null refit explained away before the statistic read the residuals
  (§5.10): $1 - \overline{\hat u}_{\text{post}} / (\texttt{att\_} - h_0)$,
  `nan` at `h0 == att_`. `conformal_test` warns once it reaches 0.75 while
  the gap exceeds the point fit's pre-period RMSPE; `conformal_pvalue`
  stays silent on it, being the per-refit primitive of `conformal_interval`
  and `simulate_power`.

The motivating use is graphical: plot a histogram of `null_distribution` with
a vertical line at `statistic` to *show* that the observed post-treatment
behaviour is far from anything the permutations produce — rather than only
reporting that $p$ is small. This mirrors the placebo-distribution plots of
the classical SCM literature (Abadie, Diamond & Hainmueller 2010, Fig. 4),
transposed to CWZ's in-time permutation distribution. The library exposes the
data only; plotting stays outside `src/` per the testing conventions.

**`adjust_pvalues` — multiple-testing adjustment.** Conformal p-values are
marginal. When several are reported side by side — per placebo window
(`lookback_window > 1` in §6), per candidate treated set, per outcome — the
family-wise error rate exceeds the nominal level and the p-values should be
adjusted before thresholding. `adjust_pvalues(pvalues, method=...)` implements
Holm's step-down (default; FWER control under arbitrary dependence, uniformly
at least as powerful as Bonferroni), plain Bonferroni (comparability), and
Benjamini-Hochberg (FDR control, for large exploratory families). Output
matches R's `p.adjust` for methods `"holm"`, `"bonferroni"` and `"BH"` and is
returned in the input order. References: Holm (1979, *Scandinavian Journal of
Statistics* 6(2), 65-70); Benjamini & Hochberg (1995, *JRSS-B* 57(1),
289-300).

*Exact ties with $\alpha$.* Conformal p-values are exact rationals ($k/T$ for
the block scheme), so a raw p-value equal to $\alpha$ as a rational is also
`== alpha` as a float. The adjusted value must keep that, or a tied
detection silently fails the `p <= alpha` rule — plain floating-point BH,
including R's, turns $p = 1/83$ at rank 20 of $m = 83$ into
`0.05000000000000001`. `adjust_pvalues` therefore reads each input as the
smallest-denominator rational (denominator $\le 10^6$) that rounds back to
it, carries out the adjustment in exact rational arithmetic, and rounds
once. This departs from `p.adjust` by at most a few ulps, well inside the
parity tolerance (`tests/validation_against_r/test_adjust_pvalues.py`).

### 5.9 Interpolating refits: no power when the ridge augmentation spans the window (I-5)

The refit of §5.1 is what gives the CWZ test its power, and also what takes it
away in one regime. Under $H_0: \tau = h_0$ the treated post-period is shifted
by $h_0$ and the synthetic control is refit on all $T$ periods. Write
$\delta = h_0 - \hat\tau$ for the part of the shift the pre-anchored point
estimate `att_` does not account for. A synthetic control built from donors
that did **not** receive a post-period shift cannot reproduce one: with
`fixedeff=True` the full-window re-centring splits $\delta$ across the blocks
exactly as in §5.6, $r_{\mathrm{post}} = \delta T_0 / T$ and
$r_{\mathrm{pre}} = -\delta T_1 / T$, so the residual RMS of a non-absorbing
refit is bounded below by

$$
\mathrm{RMS}_{\min}(h_0) \;=\; |\delta| \, \frac{\sqrt{T_0 T_1}}{T},
$$

and without re-centring by $|\delta|\sqrt{T_1/T}$, which is larger. Fit error
only adds to it. On the synthetic probe of
[`tests/unit/test_inference_interpolation.py`](../tests/unit/test_inference_interpolation.py)
(45 pre / 15 post, bound $0.43$) both `Synth` and a 40-donor `AugSynth` sit
at $0.41$–$0.47$ of the shift for every $h_0$: the refit cannot absorb it, the
statistic grows with $|\delta|$, and the test has power.

**Ridge augmentation is not bound by this.** The augmented refit solves the
ridge problem of §2 on the unit- and period-demeaned full-window design. With
`fixedeff=True` that design has rank up to $T - 1$ in a space of dimension
$T - 1$, so once $J \ge T$ (without unit demeaning, $J \ge T + 1$) the donor
columns span the treated series and the only thing keeping the residual off
zero is the penalty: by the push-through identity the ridge residual is
$\lambda \,(Y_0 Y_0^\top + \lambda I)^{-1} r_{\mathrm{scm}}$, of order
$\lambda / \sigma^2$ relative to the SCM residual, where $\sigma^2$ is the
scale of the design's eigenvalues. When LOO-CV selects a `lambda_` at the
auto-grid floor $10^{-4}\,\mathrm{var}(y)$ — which is what happens on these
panels, and the left-boundary warning of `fit` says so — the refit
**interpolates** the $h_0$-adjusted series for *every* $h_0$:

- the null residuals are solver noise, so the permutation test ranks noise
  and returns a p-value that does not respond to $h_0$ (≈ 0.6 on the
  motivating CAGED panel, 0.05–0.08 flat on the probe);
- `conformal_interval` accepts the whole grid, the truncation guard of §5.3
  doubles the span eight times and returns the search bounds
  ($\hat\tau \pm 2^8 \cdot 6\,\mathrm{sd}(\text{post gap})$ — about
  $\pm 13\,000$ on an outcome of scale 100);
- the pre-period RMSPE of the treated fit is itself ~0, so the
  `placebo_in_space` ratios of §7.1 explode (1e3–1e6 with 187 donors).

Nothing is miscomputed: the point estimate is fine and the p-value is a valid
permutation p-value — of a test with no power. The classical simplex fit
cannot interpolate ($\omega \ge 0$, $\sum\omega = 1$) and gives a sensible
p-value and interval on the same panel, which is why the symptom looks like
an `AugSynth` bug. R `augsynth` refits at the fixed penalty too
(`compute_permute_test_stats`, `progfunc = "Ridge"`) and is equally
powerless there; the parity of §5.4 holds in this regime as in any other.

The residual-to-shift ratio on the probe, `fixedeff=True`, as $J$ crosses $T = 60$:

| $J$ | 40 | 55 | 58 | 59 | 60 | 62 | 70 | 80 | 120 |
|---|---|---|---|---|---|---|---|---|---|
| $\mathrm{RMS}/|\delta|$ | 0.43 | 0.09 | 1e-2 | 3e-3–2e-2 | 7e-4–3e-3 | 4e-4 | 1e-4 | 5e-5 | 1e-5 |

The transition is about the selected penalty as much as about $J$: with
`fixedeff=False` on the same panels CV picks a large `lambda_` and the ratio
stays at $0.33$–$0.46$ throughout.

**Diagnostic.** `_warn_if_null_absorbed`, called by `conformal_pvalue` and
`conformal_test` (hence at every grid point of `conformal_interval`), emits a
`UserWarning` when the observed residual RMS under $h_0$ is below
`_ABSORBED_SHIFT_FRACTION` $= 5\,\%$ of $\mathrm{RMS}_{\min}(h_0)$ — the
refit absorbed more than 95 % of the shift it was asked to explain. The bound
is one to two orders of magnitude above the interpolating values and well
below anything a non-absorbing refit can produce ($\sqrt{T - 1}/T \ge 0.03$
even for a single post period at $T = 1000$), so the fraction has slack on
both sides. The guard is silent at $h_0 = \hat\tau$, where there is nothing
to absorb and near-zero residuals mean a perfect fit, not interpolation; the
interval's grid always probes far from $\hat\tau$. The message carries no
per-$h_0$ figures, so the default warning filter shows it once per call site
rather than once per grid point, as for §5.6. The same signature — residuals
well above solver noise but still a small fraction of the bound — arises when
the donors themselves move in the post period and can reproduce the shift
(`test_low_power_interval_expands_past_initial_grid_and_warns`); the message
names both mechanisms. The truncation warning of §5.3 names the regime as
well. Neither changes any returned value.

**Remedies** are design-level: shrink the donor pool well below $T$, fix a
larger `lambda_` (which trades pre-period fit for a refit that can no longer
absorb the shift), or use `Synth`. An estimator-side guard on $J \ge T$ at a
near-zero penalty, or re-selecting `lambda_` on the full window under each
$h_0$, would be API or parity changes and are recorded as the closing options
in `known-issues.md` I-5. Interpolation is the limiting case of a broader
mechanism — the refit absorbing part of the effect by simplex re-weighting
even when it cannot interpolate — treated in §5.10 together with the
`absorbed_share` diagnostic on `ConformalTestResult`.

---

### 5.10 The null refit can absorb the effect it is testing (I-6)

The refit of §5.1 is what makes the test exact under $H_0$; it is also what
bounds its power. Under the alternative, the $h_0$-adjusted treated series
still carries the true effect, and the refit is free to *fit* it: every bit
of the effect the full-window synthetic control explains away is removed
from the post-period residuals before the statistic of §5.2 reads them.
Three channels do this, and together they can leave a conformal test with
no power against effects an in-space placebo (§7.1) ranks first among all
units.

1. **The fixed effect** (§5.6). With `fixedeff=True` the refit re-centres
   on the full-window mean, which removes a share $T_1/T$ of a constant
   effect from the post block.
2. **Re-weighting on the simplex.** The pre-period fit and the null refit
   are different QPs: the null refit can move to a different donor
   combination that follows the shifted post-period at the cost of a
   smooth, spread-out pre-period misfit. On trending (cumulative-sum,
   random-walk-with-drift) outcomes a level step is well approximated by a
   change of slope — move weight to donors with a lower drift — so the
   refit trades the step for a slope and the residual rises slowly through
   the pre-period instead of jumping at $T_0$. Cyclic shifts of such a
   residual produce many blocks with sums comparable to the post block.
   The richer the donor pool, the more of this the simplex allows.
3. **Ridge augmentation.** `AugSynth`'s null refit solves the ridge step on
   all $T$ rows with $J$ donors as regressors. With $J$ on the order of $T$
   it interpolates the $h_0$-adjusted series, step included, and the
   residual vector is solver noise at every $h_0$ — the limiting case
   derived in §5.9 (I-5), where the absorbed-null guard fires.

Channel 1 is the subject of §5.6 and is bounded by $T_1/T$. Channels 2 and 3
are not bounded by the design ratio and are the ones that produced the
observation below.

**Observation (applied panel, 2026-10).** `Synth(fixedeff=True)`, 58 donors,
43 pre and 13 post monthly periods, a cumulative level outcome in the
50–100 range, raw pre-period RMSPE about 3.8. Injecting a permanent step of
$-10, -20, \dots, -80$ outcome units into the treated post-period moved
`placebo_in_space` from rank 52/59 to rank 1/59 ($p = 0.017$) while
`conformal_pvalue(fit)` (block scheme) returned 0.34, 0.36, 0.45, 0.50,
0.39, 0.23, 0.14, 0.11 for steps of 0, 10, 20, 30, 40, 52, 64, 80 — not
monotone, and never below 0.10 for a step 20 times the pre-period RMSPE.
`simulate_power(..., effect_type="additive", durations=13,
lookback_window=8)` on the same grid reported power 0.0 in every cell.

**Reproduction (synthetic, pinned in `known-issues.md` I-6).** One treated
unit plus 58 donors, $T_0 = 43$, $T_1 = 13$; each unit is a level in
$[30, 60]$ plus the cumulative sum of a unit-specific drift in $[0.3, 1.2]$
and $N(0, 1)$ increments; the treated unit is a Dirichlet convex combination
of five donors plus its own random walk (sd 0.5), so it sits inside the
donor hull and the pre-period fit is tight (raw RMSPE 0.62). A step $-\delta$
is subtracted from the treated post-period. Seed 0:

| $\delta$ | pre RMSPE | `att_` | block $p$ | rank of post block (of 56) | placebo $p$ (§7.1) | share of `att_` the null refit explains |
|---:|---:|---:|---:|---:|---:|---:|
| 0  | 0.62 | 0.8   | 0.732 | 41 | 0.576 | — |
| 10 | 0.62 | −9.2  | 0.214 | 12 | 0.017 | 0.84 |
| 20 | 0.62 | −19.2 | 0.214 | 12 | 0.017 | 0.72 |
| 30 | 0.62 | −29.2 | 0.214 | 12 | 0.017 | 0.66 |
| 40 | 0.62 | −39.2 | 0.125 | 7  | 0.017 | 0.57 |
| 52 | 0.62 | −51.2 | 0.018 | 1  | 0.017 | 0.49 |
| 80 | 0.62 | −79.2 | 0.018 | 1  | 0.017 | 0.40 |

The placebo test rejects from $\delta = 10$ (16 pre-RMSPEs); the conformal
test needs $\delta \approx 50$ (80 pre-RMSPEs). The last column is
$1 - \overline{\hat u}_{\text{post}} / \texttt{att\_}$ with $\hat u$ the
`conformal_null_residuals(0.0)` vector: the fraction of the estimated gap
that the null refit has already explained before the statistic sees it.

**Decomposition.** Holding the pre-period weights fixed and only moving the
offsets to full-window means (channel 1 alone) explains 0.21–0.27 of the
step on this panel, against $T_1/T = 0.232$. Letting the weights move
(the actual refit) explains 0.78, 0.69 and 0.56 at $\delta = 10, 20, 40$
(seeds 1 and 2: 0.82/0.68/0.61 and 0.88/0.73/0.51). The weight vector moves
to a different active set — $\lVert w_{\text{null}} - w_{\text{pre}} \rVert_1
= 2.0$, the maximum — and the pre-period residual mean grows with $\delta$
(0.4, 1.7, 5.1, 14.4 at $\delta = 10, 20, 40, 80$): the refit is paying for
the post-period fit with pre-period misfit, which is exactly what the
cyclic-shift reference distribution then normalises against.

**Non-monotonicity is the $p(h_0)$ curve.** Subtracting $\delta$ from the
treated post-period and testing $h_0 = 0$ hands `conformal_null_residuals`
the same adjusted matrix as the unshifted panel at $h_0 = \delta$, so

$$
p\bigl(\text{panel} - \delta \cdot \mathbf{1}_{\text{post}},\; h_0 = 0\bigr)
\;=\; p\bigl(\text{panel},\; h_0 = \delta\bigr)
$$

bit for bit (pinned by `test_injected_step_equals_h0_shift_of_unshifted_panel`
in `tests/unit/test_inference_pvalue.py`). A sweep of injected effects is
therefore the test-inversion curve of §5.5, and inherits its non-monotonicity:
the refit changes its active set at discrete $\delta$, and each change
re-arranges the whole residual vector. On the synthetic panel the post-block
rank runs 41, 44, 13 at $\delta = 0, 2, 4$ (seed 0) and 9, 1, 3, 13, 15 at
$\delta = 0, 2, 4, 6, 8$ (seed 3) — a 2-unit step rejects at 5% and a 10-unit
step on the same panel returns $p = 0.27$. The applied run's 0.36 → 0.50 →
0.39 is the same shape. R `augsynth` computes the identical curve: §5.4 pins
$p(h_0)$ to one ulp over an 89-point sweep on the Basque panel. This is a
property of the method, not of this implementation.

**Moderators.**

- *Donor-pool size.* Same generator, donors subsampled, $\delta = 20$: with
  $J \le 10$ (seed 0) or $J \le 30$ (seed 1) the null refit explains 0.53–0.59
  of the step and the test rejects ($p = 0.018$); from $J = 20$ (seed 0) or
  $J = 40$ (seed 1) the share rises to about 0.7 and $p$ jumps to 0.20–0.23.
  The threshold is panel-specific; the direction is not.
- *Outcome type.* A stationary panel (level plus AR(1) noise, same 58
  donors, pre RMSPE 0.9) rejects at $\delta = 5$ ($p = 0.036$ / 0.018 on two
  seeds) and at every larger $\delta$. The refit still explains about half of
  the step through channel 1 plus re-weighting, but no donor combination
  produces a *sustained* level change, so the remainder stays concentrated
  in the post block. Cumulative and trending outcomes are the exposed case.
- *Augmentation.* `AugSynth()` (CV picks $\lambda = 0.0076$ with $J = 58 >
  T = 56$) returns $p = 0.71, 1.00, 0.93, 0.82, 0.79$ at $\delta = 0, 10, 20,
  40, 80$. The null refit explains 102–115% of `att_` and its residual RMS is
  0.01–0.06 in both blocks: the ridge step interpolates the shifted series.
  On a panel with more donors than periods the augmented conformal test has
  no power at any effect size.
- *`fixedeff=False`* removes channel 1 only. On seed 0 it leaves $p = 0.214$
  at $\delta = 10$–$20$; on seed 1 it rejects from $\delta = 20$. Not a
  remedy, as §5.6 already notes.
- *Window length.* The one lever that moves all channels at once. On the
  same 56-period panel, placing the treatment later so that $T_1 = 8$
  ($T_0 = 48$) or $T_1 = 4$ ($T_0 = 52$) lowers the explained share at
  $\delta = 10$ from 0.73–0.84 to 0.63–0.73 and 0.51–0.59, and the test
  rejects from $\delta = 20$ at $T_1 = 8$ and from $\delta = 10$ at
  $T_1 = 4$ on all three seeds (at $T_1 = 13$ it needs $\delta \approx 40$–50).
  Fewer misspecified rows have less pull on a full-window fit: this is CWZ's
  asymptotic regime ($T_1$ fixed, $T_0 \to \infty$) in miniature.

**Consequences for power analysis (§6).** `simulate_power` on the synthetic
panel (additive, duration 13, eight windows, $\alpha = 0.10$) reports power
0.0 for $|\delta| \le 30$, 0.625 at 40 and 1.0 from 52 — in units of a 0.62
pre-RMSPE. A power curve that stays at zero across a grid the placebo test
rejects throughout is measuring the detection test, not the design.
Before concluding an MDE from such a curve, compute the share above on the
largest injected effect; a share near or above one says the refit is
explaining the effect away.

**What to do with a panel like this.**

- Report `placebo_in_space` (§7.1) alongside the conformal p-value. It uses
  the pre-period weights with no refit, so none of the three channels apply;
  its own limits are the donor count (the $1/(J+1)$ floor) and the
  pre-period-fit discard rule.
- Prefer `Synth` over `AugSynth` for inference when $J$ approaches $T$; the
  ridge step has nothing to regularise against on the full window.
- Trim the donor pool on substantive grounds before fitting. A smaller pool
  that still brackets the treated unit limits channel 2 directly.
- Keep the evaluation window short relative to the pre-period. The
  §5.6 advice holds here for a second reason: the fewer post rows the refit
  has to fit, the less of the effect it can explain away.
- Treat a non-monotone $p(\delta)$ as expected rather than as evidence of a
  numerical fault; it is the §5.5 curve read along a different axis.

**Not a defect.** Every construction here is CWZ 2021 §3 as written and as
R `augsynth` implements it — the fixed effect under the null is estimated on
all $T$ periods (an intercept fitted with the model, which is what "estimate
the counterfactual on the full adjusted window" means), and the statistic is
the sum of $|\hat u_t|$ over the post block compared across all $T$ cyclic
shifts — and `tests/validation_against_r/test_conformal.py` pins it to R
with `fixedeff=TRUE` on `GeoLift_PreTest` and `fixedeff=FALSE` on the Basque
panel. CWZ's power result is asymptotic in $T_0$ with $T_1$ fixed and rests
on the misspecified post rows having a vanishing influence on the refit;
nothing in it covers a donor pool as rich as the window.

**Diagnostic (2026-10-20).** `conformal_test` reports the share above as
`ConformalTestResult.absorbed_share` — in general
$1 - \overline{\hat u}_{\text{post}} / (\texttt{att\_} - h_0)$, `nan` at
$h_0 = \texttt{att\_}$ — and emits a `UserWarning` once it reaches 0.75
while $|\texttt{att\_} - h_0|$ exceeds the point fit's pre-period RMSPE
(a gap inside the pre-period noise has nothing to absorb and makes the
share a ratio of two small numbers). The 0.75 threshold is a heuristic read
off the panels above: rejection of clear effects stops at shares around 0.7,
while the fixed-effect share alone stays at $T_1/T < 0.5$ whenever the post
window is shorter than the pre-period. It is skipped when the absorbed-null
guard of §5.9 has already fired on the same call, interpolation being the
limiting case of the same mechanism. `conformal_pvalue` stays silent on it
by design — it is the per-refit primitive of `conformal_interval` (one call
per grid point) and `simulate_power` (one per simulation), where a per-call
warning would repeat once per refit. Remaining items are tracked as
[`known-issues.md`](known-issues.md) I-6.

## 6. Power analysis (simulation-based, GeoLift-style)

**References:** GeoLift R package documentation (`GeoLiftPower`); Abadie
(2021, §5) for the in-time placebo ("backdating") design; CWZ 2021 (§5 above)
for the detection test. Market selection — *choosing* the treated set — is
the sibling `geoexp` package's concern and is deliberately absent here.

**Code location:** `src/augsynth_py/power.py` (`simulate_power`,
`PowerResults`), unit-tested in `tests/unit/test_power.py` and validated
against `GeoLiftPower` in `tests/validation_against_r/test_power.py`.

### 6.1 Simulation design

For a treated set the caller fixed, `simulate_power` runs the grid
`durations × effect_sizes × lookback_window`:

1. **Windows (placebo-in-time).** Window $i$ (with $i = 0, \dots,$
   `lookback_window`$- 1$) occupies the `duration` consecutive periods ending
   $i$ periods before the end of the panel — GeoLift's `lookback_window`
   semantics ("the last $L$ possible tests"). Periods after the window end
   are **dropped**: an experiment that ends at $t$ has no data past $t$, so
   keeping later untreated periods would dilute the post-period and change
   the conformal test. Earlier windows therefore see a shorter pre-period
   (reported per row as `n_pre_periods`).
2. **Injection.** Treated outcomes inside the window are scaled by
   $1 + \delta$ (`effect_type="multiplicative"`, GeoLift's fractional-lift
   convention, the default) or shifted by $\delta$ in raw outcome units
   (`"additive"`). Injection happens on the raw panel, before any
   fixed-effect demeaning, exactly as a real treatment would enter the data.
3. **Refit.** A fresh `copy.deepcopy` of the estimator prototype is fitted
   per simulation. `AugSynth()` with CV re-selects its penalty inside every
   simulation — the R-faithful behaviour — while `AugSynth(lambda_=...)`
   freezes it (§5.6's fast path).
4. **Detection.** `conformal_pvalue(fit, h0=0)` (§5), detected iff
   $p \le \alpha$. Per §5.6 this is two fits per simulation (point fit +
   one null refit), not a `grid_size` walk.

The grid is embarrassingly parallel and dispatched via `joblib`
(`n_jobs`); under the random permutation schemes (`"iid"`, or `"block"` with
a `block_size` — both threaded through to §5.2) each simulation gets an
independent generator seeded up front in task order, so results are
reproducible for a given `rng` regardless of `n_jobs`.

### 6.2 Power and MDE

`PowerResults.power_curve()` reports, per `(duration, effect_size)`, the
detection rate over windows; the `effect_size = 0` row is the empirical size
(false-positive rate) of the test. `PowerResults.mde(target_power=0.8)` is
the smallest-magnitude nonzero grid effect whose power reaches the target
(typically 0.80, at $\alpha = 0.10$; use `side="right"` for the one-sided
geo-test convention). No interpolation: the MDE's resolution is the grid's.

**Detection convention.** Detected means $p \le \alpha$ — for exact conformal
p-values (superuniform, $P(p \le \alpha) \le \alpha$) the non-strict form
attains the nominal size when $\alpha$ is attainable. This is observable:
block-scheme p-values are multiples of $1/T$, so an $\alpha$ sitting exactly
on that grid (e.g. $\alpha = 0.1$ with $T = 90$) differs between the $\le$
and $<$ conventions. `conformal_interval` accepts exactly the complement,
$p > \alpha$ (§5.3), so a simulated detection and the interval excluding
$h_0 = 0$ are the same event. R `augsynth`'s interval inversion implies the
strict $p < \alpha$ rejection instead (§5.3, deliberate divergence, issue
#29); `GeoLiftPower`'s own rule at a tie is still untested — the parity test
pins the harness at a tie-free $\alpha$ so it holds under either convention.

**A flat-zero power curve can be the test, not the design.** The detection
test refits under the null, and on trending outcomes with a rich donor pool
that refit can explain most of an injected effect away (§5.10): power stays
at zero across effects an in-space placebo rejects throughout. Run
`conformal_test` on the largest injected effect and read `absorbed_share`
(§5.10) before reading an MDE off such a curve.

### 6.3 GeoLiftPower correspondence

| `GeoLiftPower` (R)      | `simulate_power`                                  |
|-------------------------|---------------------------------------------------|
| `data` (via GeoDataRead)| `panel` + `unit`/`time`/`outcome` column names    |
| `locations`             | `treated`                                         |
| `treatment_periods`     | `durations`                                       |
| `effect_size`           | `effect_sizes` (same default grid)                |
| `lookback_window`       | `lookback_window` (same default, 1)               |
| `model`, `fixed_effects`| `estimator` (`"none"` ≈ `Synth()`, `"ridge"` ≈ `AugSynth()`) |
| `conformal_type`        | `permutation_type`                                |
| `side_of_test`          | `side` (`"one_sided"` + positive lifts ≈ `"right"`) |
| `alpha`                 | `alpha` (same default, 0.1)                       |
| `cpic`, investment      | out of scope — design costing lives in `geoexp`   |

## 7. Robustness checks (placebo in-space, leave-one-out)

**References:** Abadie, Diamond & Hainmueller (2010, §III.B) for the
in-space placebo and the post/pre RMSPE ratio; Abadie (2021, §5) for the
rank p-value and the argument against discarding poor-fit placebos; Abadie,
Diamond & Hainmueller (2015, §4.4) and Abadie (2021, §6) for the
leave-one-out check. R `SCtools` (`generate.placebos`, `mspe.test`) is the
oracle for the aggregation arithmetic only.

**Code location:** `src/augsynth_py/robustness.py` (`placebo_in_space`,
`leave_one_out`), unit-tested in `tests/unit/test_robustness.py`, validated
in `tests/validation_against_r/test_robustness.py`.

Both diagnostics operate on a *fitted* estimator. The module rebuilds the
long panel the estimator saw from its stored outcome matrix
(`synth/_panel.py::wide_to_long`, the inverse of `long_to_wide`) and refits a
`copy.deepcopy` of the estimator on a modified panel. The estimator's
configuration is therefore unchanged in every refit: an `AugSynth` with a
cross-validated penalty re-runs the CV in each placebo; one constructed with
`lambda_=x` keeps `x`. The attributes the refit reads — the public `units_`,
`periods_`, `treatment_time_`, `actual_`, `synthetic_`, `pre_mask_`,
`weights_`, `att_`, `rmspe_pre_` and the two underscore attributes
`_y_matrix`, `_treated_idx` — are the same scaffolding
`conformal_null_residuals` uses; they are documented in
`robustness._RefittableSC` as the extension point. The Protocol stays
private in this release because it names underscore attributes that have
not been promoted to public API; a public Protocol is a one-line addition
once they are. Donors are reported by the string labels in `fit.units_`
(`long_to_wide` stringifies unit values), so an integer unit `7` appears as
`"7"`; explicit `donors=[...]` lists are compared after `str()` and
deduplicated preserving order.

### 7.1 Placebo in-space

For a treated unit $1$ and donors $j = 2, \dots, J+1$, each donor is in turn
designated treated at the same $T_0$, with the real treated unit removed
from the pool (ADH 2010 §III.B). For every fit the statistic is

$$
r_j = \frac{\mathrm{RMSPE}_{\text{post}}(j)}{\mathrm{RMSPE}_{\text{pre}}(j)},
\qquad
\mathrm{RMSPE}_{\cdot}(j) = \sqrt{\tfrac{1}{|\cdot|}\sum_{t \in \cdot}(Y_{jt} - \hat Y^{N}_{jt})^2},
$$

on the raw outcome scale (ADH 2010, Fig. 7). R `SCtools::mspe.test` reports
$r_j^2$ (a ratio of MSPEs); since the square is monotone, ranks and the
p-value are identical and the parity test compares $r_j^2$.

The p-value is the rank statistic of Abadie (2021, §5), with the treated
unit counted among the $J+1$ units:

$$
p = \frac{\#\{\, j \in \{1, \dots, J+1\} : r_j \ge r_1 \,\}}{J + 1},
$$

so $p \ge 1/(J+1)$ and the treated unit's own ratio always contributes one
to the numerator. This matches `SCtools::mspe.test` (`sum(ratios >=
treated) / nrow`). The p-value has the form of a permutation p-value
(Abadie 2021 §5). It would be exact under random assignment of the treated
label only if every unit's synthetic control were built from the same pool;
excluding the real treated unit from the placebo pools (ADH 2010 practice,
what `placebo_in_space` does) breaks that symmetry slightly. Either way the
hypothesis is one about the design, not about sampling, and the p-value is
reported as such.

**Undefined and infinite ratios.** A perfect pre-period fit gives
$r_j = \infty$; it is kept and ranks first ($\infty \ge \infty$ is true). A
placebo with zero pre- *and* post-period RMSPE has an undefined $0/0$ ratio
(`nan`); it is excluded from the rank and from the denominator of $p$,
since `nan` compares false against everything and would otherwise rank first
while padding $J$. If the *treated* statistic is undefined, `pvalue` is
`nan`, the treated rank is null, and a warning is emitted; the fit itself
is valid, only the ratio test is undefined, so this is not an error.

**Discard rule.** `mspe_limit = k` drops placebos with
$(\mathrm{RMSPE}_{\text{pre}}(j) / \mathrm{RMSPE}_{\text{pre}}(1))^2 \ge k$
before ranking, the ADH 2010 practice ($k = 20, 5, 2$; `SCtools` uses `>=`
with default 20). The default is *no* discard: Abadie (2021) notes the ratio
already penalises a poor pre-period fit, and discarding changes $J$ and
hence the floor of $p$. Discarded units stay in the `ratios` frame with
`discarded = True` and a null rank; the treated row is never discarded.
The rule is evaluated as `(pre_j / pre_1)**2 >= k` while `SCtools`
evaluates `pre_j**2 / pre_1**2 >= k`; the two differ by a few ulps
(≤ 3.5e-16 relative on the fixture, whose nearest placebos sit at 5.43 and
1.88 for $k = 5, 2$), so no flip is possible there. Bit-matching the
`SCtools` form is a recorded follow-up.

**Treated groups.** The treated column is the group mean (`long_to_wide`),
so the placebo pool is every unit not in the group; the result labels the
treated row with the comma-joined group label.

### 7.2 Leave-one-out donors

Each donor with $|w_j| > \texttt{tol}$ in the full fit is dropped in turn
and the estimator refit on the remaining pool (ADH 2015 §4.4; Abadie 2021
§6). The default `tol = 1e-6` exists because "nonzero" needs a threshold:
Clarabel at its default tolerances leaves about $10^{-7}$ (measured
1.2e-7 to 2.7e-7 on the test panel) on weights that are zero in exact
arithmetic, so a threshold of $10^{-8}$ would select every donor;
$10^{-6}$ is negligible against weights that sum to one. The result
reports the ATT of every refit, its difference to the full ATT
(`att_full` is carried on the result so `delta_att` is self-explanatory),
the envelope $(\min, \max)$ over refits, whether the sign survives, and the
donor whose removal moves the ATT most (`most_influential`; ties go to the
first dropped donor in order, and refits with a non-finite ATT are excluded
from both the envelope and the choice). The `rmspe_pre` column of the
leave-one-out frame is the estimator's *normalized* `rmspe_pre_` (a
fit-quality diagnostic comparable to `fit.rmspe_pre_`), whereas the
`rmspe_pre` of the placebo `ratios` frame (§7.1) is *raw* on the outcome
scale, because the ratio statistic, the discard rule and `SCtools` operate
on that scale; the two columns share a name but not a unit. The last item
is the point: a
"range" reported without attribution hides a contaminated donor — in the
NR-35 application (the former `notebooks/04_nr35_trabalho_em_altura.ipynb`,
(removed from the repository in October 2026; last tracked at commit `096737a`)) the less-negative end of the leave-one-out range *was* a
single donor carrying the Brumadinho dam failure (2019), which only became
visible once that donor was named.

For `AugSynth`, "nonzero" includes negative weights (the ridge correction is
part of the effective weights, BFR 2021 §2.4). Under `fixedeff=True` with
trend-sharing donors, several weight vectors fit the pre-period equally
well; the diagnostic reads the ATT, which is unique up to the pre-period fit,
so the solver's choice among equivalent weights does not matter.

### 7.3 Warnings and errors

Refits may run in `joblib` worker processes (`n_jobs > 1`), which cannot
surface warnings to the caller; with the default `n_jobs=1` they run
in-process. Warnings are captured and aggregated either way: each refit
records its warnings; the module then emits **one** summary per
call for `AugSynth`'s "λ at the grid boundary" diagnostic (naming the
affected refits, also stored on the result as `lambda_at_boundary`) and
re-emits any other warning text once. `on_error="record"` keeps failed refits
as rows with an `error` column and excludes them from ranks and p-values —
errored placebos leave the denominator of $p$, an extension `SCtools` has no
counterpart for; `"raise"` (default) propagates the first failure. When no
placebo survives the discard rule, refit errors and undefined ratios, the
comparison set is the treated unit alone, $p = 1$ follows from the same
formula, and a warning says the p-value is uninformative. This case has no
`SCtools` counterpart: `mspe.test` cannot run with zero placebos (its
`for (i in 1:n)` with `n = 0` indexes missing columns). The `lambda_` column on both
result frames makes the penalty policy observable per refit.

### 7.4 Validation

The classical `Synth` oracle in this repository is `augsynth(progfunc =
'None', scm = TRUE)` (§1), not R `Synth`. `SCtools` consumes
`Synth::dataprep`/`synth` objects whose optimizer (ipop, nested $V$
optimisation) does not reproduce our simplex QP bit for bit, so "direct
SCtools parity" at repository tolerance is not available. Validation is in
three layers:

1. **Refits by composition.** For three pseudo-treated units and three
   dropped donors on `GeoLift_PreTest`, the refit's counterfactual path
   equals R `augsynth` on the same modified panel at the standard path
   tolerance (`atol = rtol = 1e-4`), and the refit ATT at the README's ATT
   tolerance (`abs = rel = 1e-4`; an absolute-only `1e-4` sits at the
   Clarabel-vs-R noise floor, 2.6e-4 on an ATT of about −104 without
   `baton rouge`). This exercises `wide_to_long` and the deepcopy-refit
   path, not only the estimator.
2. **Aggregation exact vs `SCtools::mspe.test`.** A `tdf` object is built in
   R from *our* fitted series (placebo synthetics and actuals, treated
   actual and synthetic, our pre-period MSPEs as `mspe.placs` / `loss.v`;
   `SCtools:::is_tdf` is `inherits(x, "tdf")`, so a classed list suffices).
   R recomputes `mspe.placs` and `loss.v` from the pre rows and checks them
   against ours at `1e-12` before `mspe.test` runs, so the denominators are
   oracle-verified rather than supplied. `mspe.test` then only computes the
   ratios and the rank p-value, which must equal ours exactly
   (`rtol = 1e-12` on $r_j^2$, `==` on $p$), with and without
   `discard.extreme` (`mspe_limit` None / 5 / 2; 5 discards 6 and 2
   discards 9 of 39 placebos). Measured: ratios within 6.3e-16 relative,
   p-values equal. This pins the convention independent of any solver.
3. **Characterization.** A genuine `generate.placebos` run on `Synth::synth`
   with each of the 45 pre-period outcomes as a `special.predictors` entry
   (`predictors = NULL`, accepted by `dataprep`). Recorded on
   `GeoLift_PreTest`, `new york` treated from 2021-02-15, against
   `Synth(fixedeff=False)` on our side — R `Synth` has no unit demeaning, so
   that is the comparable variant; against the `fixedeff=True` fit used by
   layers 1 and 2 the rank agreement is only ρ = 0.7617, which the test
   also prints. Three harness details, found while setting the run up:

   - `controls.identifier` must be passed **sorted**. `dataprep` returns
     `X0`, `Z0` and `Y0plot` in sorted-id order whatever order it was given,
     but `names.and.numbers` (and `colnames(X0)`) keep the given order, and
     `generate.placebos` indexes the matrices by position while labelling
     placebo $i$ from `names.and.numbers[i]`. With the natural
     `setdiff(unique(id), treated)` every one of the 39 placebos carried
     another unit's name, and the comparison read ρ = −0.03 (pre-period MSPEs
     negatively correlated across the two sides — the tell, since fit
     difficulty is a property of the unit). The ratios themselves are right;
     only the labels are scrambled.
   - `Sigf.ipop = 4` rather than `Synth`'s default 5, on the treated fit and
     the placebos alike: with 45 single-period predictors on 38 donors the
     inner QP matrix $X_0^\top V X_0$ has reciprocal condition number about
     $5 \cdot 10^{-8}$, and `kernlab::ipop` at five significant digits
     diverges on one placebo (`infinite or missing values in 'x'` from its
     iterate-norm `svd`); it converges at 3 and 4 and fails at 5, 6 and 7.
     Precision is the only ipop knob `generate.placebos` exposes.
   - `generate.placebos` runs the 39 placebo fits (plus the treated fit),
     each with nested $V$ optimisation, in about 80–120 s.

   | quantity | value |
   |---|---|
   | Spearman ρ between our $r_j^2$ and SCtools's | 0.9739 |
   | median relative gap in $r_j^2$ | 0.02114 |
   | our $p$ | 0.8250 (33/40) |
   | SCtools/ipop $p$ | 0.7750 (31/40) |

   The test asserts only ρ > 0.9. The residual gap is the ipop-vs-Clarabel
   solver difference (nested $V$ weighting of 45 predictors versus the
   outcome-only simplex QP of §1); the larger gap under `fixedeff=True` adds
   R `Synth`'s lack of unit demeaning. Neither is a defect of either
   implementation, and it is why layer 2 is the parity claim.

The repository's validation rule speaks of *estimators*. These functions are
diagnostics over estimators that already have parity tests; they satisfy the
rule by composition (layer 1) plus an oracle for the aggregation where one
exists (layer 2) — the reading the `geoexp` sibling already adopted.
