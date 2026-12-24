# Coconots.jl news

## Unreleased

- Generic fit of orders 1 and 2: value, gradient and Hessian of the likelihood by direct sums instead of the tables of
  the recursion (Generalized Poisson; Poisson with covariates), as in the R package. Time points with the same covariate
  values up to rounding (e.g. seasonal terms with an integer period) share their work. With covariates the exact Hessian
  at order p = 1, 2 needs 2^p (Poisson) or 2^p + 1 (Generalized Poisson) tangents, whatever the number of covariates.
- Order 2: scores, PIT, residuals, one-step distributions, simulation and bootstrap use a direct form of the law of the
  carried-over part. Seeded simulations give the same series as before.
- The Hessian is finite also for windows with a probability below about 1e-154.
- Orders 3 and 4: the gradient and the exact Hessian of the likelihood are read off the table of the value (the derivative
  of a window probability with respect to a component rate is a weighted sum of the probabilities of smaller windows, and
  the second derivatives apply the same formula twice), as in the R package. Before, the gradient needed a second pass
  through the table and every column of the Hessian two passes with dual numbers.
- Orders 3 and 4: the fit uses Newton's method from the start values instead of L-BFGS-B followed by Newton's method, in the
  coordinates of the stationary mean where they exist (new: also for the log link with a constant among the covariates).
  A run that ends without a certificate is repeated with L-BFGS-B. Every fit with moderate counts and without
  `starting_values` makes two more runs, from the centre of the parameter space and from a start next to the unit root
  (before: only the latter, and only if the autoregressive coefficients summed to 0.75 or more); the best end point is kept,
  so estimates can change.
- Nearly deterministic series could end the fit with an error (component rates slightly negative by rounding, or an
  innovation rate that is not positive at some time point). The end point of every run is now moved to an admissible
  estimate, a run that has none is dropped, and the fit stops only if no run is left. With the identity link the constraint
  on `x_t' beta` also includes the first `order` rows of the covariates.
- Relu link, all orders: a fit with some `lambda_t` at the floor of the link could pass the optimality check at a point that
  is not a maximum. The coordinates of the stationary mean, in which the fit runs next to the unit root and after a failed
  check, scale `x_t' beta` but not the floor, so that the run maximised another likelihood. Such a run is now finished in the
  natural parameters, and the estimate can change.
- The projection of the estimate onto the active constraints at the end of the fit could cost likelihood next to the unit
  root; the point before the projection is now kept if its likelihood is higher.
- Component rates that are 0 in exact arithmetic but came out as about 1e-17 are treated as 0 in the likelihood. Windows that
  are impossible there had an arbitrary probability before.
- Orders 1 and 2: the run from a persistent start is finished in any case (before: dropped if its first stage ended above the
  value of the fit), so that the R package and this one find the same maximum more often. One more run starts from the centre
  of the parameter space if the first one ends without a certificate, with a coefficient of 0 or with coefficients that sum to
  0.75 or more: series that grow steadily or repeat a pattern often have several local maxima there.
- A run of the Newton method that ends below the likelihood of its start is not taken.
- Orders 1 and 2: the sums of the likelihood are evaluated with scaled tables if they leave the range of double precision
  (means far above the counts next to the unit root, innovation rates close to 0). Fits of steadily growing series with large
  counts no longer stop there.
- Softplus link of the generic model: `log(1 + exp(x))` is evaluated with `log1p`; it was 0 for `x` below about -36.7.
- An interrupt (Ctrl-C) ends the generic fit; before, it could be taken for the failure of one run.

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
