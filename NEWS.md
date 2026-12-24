# Coconots.jl news

## Unreleased

- Generic fit of orders 1 and 2: value, gradient and Hessian of the likelihood by direct sums instead of the tables of
  the recursion (Generalized Poisson; Poisson with covariates), as in the R package. Time points with the same covariate
  values up to rounding (e.g. seasonal terms with an integer period) share their work. With covariates the exact Hessian
  needs 2^p (Poisson) or 2^p + 1 (Generalized Poisson) tangents at order p, whatever the number of covariates (all orders).
- Order 2: scores, PIT, residuals, one-step distributions, simulation and bootstrap use a direct form of the law of the
  carried-over part. Seeded simulations give the same series as before.
- The Hessian is finite also for windows with a probability below about 1e-154.

## 0.3.0

Unified generic order 1 to 4 interface, aligned with the R package `coconots`.

New

- Generic model for orders 1 to 4 (Poisson and Generalized Poisson, covariates with the links log, identity, relu,
  softplus): `cocoReg` (L-BFGS-B, active-set Newton method with certificate, unit-root continuation, standard
  errors on the active face, extra runs), `cocoSim` (exact stationary start, `init`, `nrep`, `rng`, fail-fast
  checks), assessment, bootstrap and forecasts for all orders.
- New functions `cocoResid`, `cocoDensity`, `cocoCdf`; `create_julia_dict` is exported.
- `cocoReg` returns the new keys `par_names`, `status`, `active`, `warnings`, `gradient`, `hessian`, `legacy`
  (contract in `?cocoReg`).
- Extra run of the fit from the top start when the fitted `alpha3` of an order 2 model is at most 1e-8: now also for the
  Poisson model (before: Generalized Poisson only), as in the R package.
- `legacy = true` keeps the 0.2.1 code for orders 1 and 2.

Breaking changes

- All parameter vectors are lambda first (`lambda, alpha[s][, eta]`; before: `alpha[, eta], lambda`) in `cocoSim`,
  `cocoReg` (`parameter`, `covariance_matrix`, `se`, `starting_values`) and the forecast functions.
  With covariates the layout is unchanged.
- Optional arguments are keywords: `cocoReg(type, order, data; covariates, link, starting_values, ...)` (the keyword
  `link` replaces `link_function`), `cocoSim(type, order, parameter, n; covariates, link, init, nrep, rng, legacy)`.
- `compute_scores(fit; max_x = 0)`: `max_x` is the lower limit of a growing summation range (tolerance 1e-10, cap
  170); before a fixed range of 50. Legacy fits map 0 to 50.
- `cocoPit(fit; n_bins = 10)` (before 21 bins); the result has `J = n_bins + 1`, `p_value` and `confidence_bands`.
- `cocoBoot(fit; lags = 1:21, n_bootstrap = 1000, alpha = 0.05)`: the keys `pacfs` and `pacf_data` are renamed
  `acfs` and `acf_data` (they are autocorrelations); defaults 1000 instead of 400 replicates. The new simulator
  starts from the stationary law without burn-in (`n_burn_in` only with `legacy = true`).
- `cocoPredictOneStep(fit; covariates, epsilon = 1e-8, max)`: no `x` argument; the support grows until it carries
  `1 - epsilon` of the mass. Returns `density`, `mean`, `lower`, `upper` besides the old keys.
- `cocoPredictKsteps(fit, k; number_simulations = 1000, ...)`: default 1000 instead of 500; the unused `link`
  argument is dropped; step 1 is the exact one-step pmf unless `simulate_one_step_ahead = true`.
- `compute_partial_autocorrelation`, `compute_random_pacfs` and `cocoForwardSim` are no longer exported (internal,
  legacy only).
- `cocoSim` draws with the generic simulator by default, so seeded series differ from 0.2.1 (use `legacy = true`).
