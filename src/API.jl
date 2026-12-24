# Public interface (orders 1 to 4, parameters lambda first). The generic code of src/generic is the default;
# legacy = true runs the frozen order 1 and 2 code of version 0.2.1 (src/Coco*.jl, Scores.jl) with the parameter
# vector rotated at this boundary, so that the user always sees the layout of the R package.

export cocoReg, cocoSim, compute_scores, cocoPit, cocoResid, cocoDensity, cocoCdf,
       cocoPredictOneStep, cocoPredictKsteps, cocoBoot, create_julia_dict

_is_legacy(fit) = get(fit, "legacy", false) === true

# the legacy code keeps lambda last without covariates (alpha[, eta], lambda); with covariates both layouts agree
_legacy_to_public(par::AbstractVector, cov::Bool) = cov ? collect(par) : vcat(par[end], par[1:(end - 1)])
_public_to_legacy(par::AbstractVector, cov::Bool) = cov ? collect(par) : vcat(par[2:end], par[1])
_legacy_perm(n::Int, cov::Bool) = cov ? collect(1:n) : vcat(n, 1:(n - 1))

# the fit as the old functions expect it
function _legacy_view(fit)
    out = copy(fit)
    out["parameter"] = _public_to_legacy(fit["parameter"], get(fit, "covariates", nothing) !== nothing)
    haskey(out, "max_loop") || (out["max_loop"] = nothing)
    return out
end

function _as_xreg(x)
    x === nothing && return nothing
    x isa AbstractVector && return reshape(Float64.(x), :, 1)
    return Matrix{Float64}(x)
end

function _fit_model(fit)
    type = String(fit["type"])
    data = Int.(fit["data"])
    isempty(data) || ho_check_count_limit(data, "observed")
    return (type = type, p = Int(fit["order"]), gp = type == "GP", par = Float64.(fit["parameter"]),
        data = data, xreg = _as_xreg(get(fit, "covariates", nothing)),
        link = String(get(fit, "link", "log")))
end

"""
    cocoReg(type, order, data; covariates = nothing, link = "log", starting_values = nothing,
            legacy = false, threads = Threads.nthreads(), b_beta = -10.0,
            lower_bound_covariates = -Inf, max_loop = nothing, optimizer = nothing,
            adtype = Optimization.AutoForwardDiff(), box_constrained = false, solve_kwargs...)

Maximum likelihood fit of the (Generalized) Poisson autoregressive model of order 1 to 4 (`type` "Poisson"
or "GP"). Parameter layout (also of `starting_values`): `lambda, alpha[s][, eta]` without covariates
(order 1: `alpha`; order 2: `alpha1, alpha2, alpha3`; orders 3 and 4: one alpha per nonempty lag set, ordered by
size and then lexicographically), `alpha[s][, eta], beta1, ..., betak` with covariates
(`lambda_t = link(covariates[t, :]' * beta)`, `link` one of "log", "identity", "relu", "softplus").

By default the generic model of the R package is fitted (box-constrained L-BFGS-B at orders 1 and 2, Newton's method
with the constraints in its quadratic model at orders 3 and 4, then an active-set Newton method with a certificate of
optimality, standard errors on the active face). `starting_values` sets the start of a single fit; without it other start
values are tried too and the best result is kept, the regression coefficients start at a fit to the data, and `b_beta` is
only a lower limit for these start values (not for the estimates). With `legacy = true` the frozen code of version 0.2.1
runs (orders 1 and 2 only;
`lower_bound_covariates, max_loop, optimizer, adtype, box_constrained` and the keywords of
`Optimization.solve` apply only there).

Returns a `Dict{String, Any}` (key contract, identical for both paths unless noted):

- `"parameter"`: estimate, layout above; `"par_names"`: its names.
- `"covariance_matrix"`, `"se"`: covariance matrix and standard errors; `NaN` marks a coefficient without
  standard error (R: NA), e.g. one on an active boundary.
- `"log_likelihood"`: positive log-likelihood at the estimate.
- `"type"`, `"order"`, `"data"`, `"covariates"`, `"link"`: the model and data as given.
- `"starting_values"`: the start values as supplied (`nothing` if the default start was used in the generic
  path); legacy: the start used.
- `"status"` (String): terminal state of the Newton method ("ok" when the optimality check holds, else
  "maxit", "not_pd", "singular", "diverged", "no_decrease"); legacy: "legacy".
- `"active"` (Vector{Int}): indices of the active constraint rows at the estimate; legacy: empty.
- `"warnings"` (Vector{String}): messages that R raises as warnings; legacy: empty.
- `"gradient"`, `"hessian"`: derivatives of the negative log-likelihood at the estimate (legacy: empty).
- `"legacy"` (Bool). Generic only: `"seconds"`. Legacy only: `"optimizer"`, `"lower_bounds"`,
  `"upper_bounds"` (in the layout of the parameter), `"optimization"`, `"max_loop"`.

The assessment and forecast functions read this Dict and dispatch on `"legacy"` (a missing key counts as generic).
"""
function cocoReg(type::AbstractString, order::Integer, data::AbstractVector{<:Real};
        covariates = nothing, link::AbstractString = "log", starting_values = nothing, legacy::Bool = false,
        threads::Integer = Threads.nthreads(), b_beta::Real = -10.0, lower_bound_covariates = -Inf,
        max_loop = nothing, optimizer = nothing, adtype = Optimization.AutoForwardDiff(),
        box_constrained::Bool = false, solve_kwargs...)
    type = String(type)
    cov = covariates !== nothing
    if !legacy
        isempty(solve_kwargs) || throw(ArgumentError("unknown keyword(s) $(join(keys(solve_kwargs), ", ")) " *
            "(solver keywords apply only with legacy = true)"))
        f = ho_fit(type, order, data; xreg = _as_xreg(covariates), start = starting_values,
            b_beta = Float64(b_beta), link = link, threads = Int(threads))
        return Dict{String, Any}("parameter" => f.par, "par_names" => f.names,
            "covariance_matrix" => f.inv_hessian, "se" => f.se, "log_likelihood" => f.loglik, "type" => type,
            "order" => f.order, "data" => data, "covariates" => covariates, "link" => link,
            "starting_values" => starting_values, "status" => String(f.status), "active" => f.active,
            "warnings" => f.warnings, "gradient" => f.gradient, "hessian" => f.hessian, "legacy" => false,
            "seconds" => f.seconds)
    end
    order in (1, 2) || throw(ArgumentError("legacy = true is available for orders 1 and 2 only, got order $order"))
    sv = starting_values === nothing ? nothing : _public_to_legacy(Float64.(starting_values), cov)
    o = _cocoReg_legacy(type, order, data, covariates, sv, link, lower_bound_covariates, max_loop, optimizer;
        adtype = adtype, box_constrained = box_constrained, solve_kwargs...)
    n = length(o["parameter"])
    out = copy(o)
    for key in ("parameter", "se", "starting_values", "lower_bounds", "upper_bounds")
        v = get(o, key, nothing)
        v isa AbstractVector && length(v) == n && (out[key] = _legacy_to_public(v, cov))
    end
    perm = _legacy_perm(n, cov)
    out["covariance_matrix"] = o["covariance_matrix"][perm, perm]
    out["par_names"] = ho_par_names_12(Int(order), type == "GP", cov ? size(covariates, 2) : 0)
    out["status"] = "legacy"
    out["active"] = Int[]
    out["warnings"] = String[]
    out["gradient"] = Float64[]
    out["hessian"] = zeros(0, 0)
    out["legacy"] = true
    return out
end

"""
    cocoSim(type, order, parameter, n; covariates = nothing, link = "log", init = nothing, nrep = nothing,
            rng = nothing, legacy = false, n_burn_in = nothing)

Simulates a count series of length `n` (orders 1 to 4; `parameter` in the layout of [`cocoReg`](@ref), lambda
first). Without covariates and `init` the start is an exact draw from the stationary law (no burn-in); with
`init` (at least `order` counts) the series continues from its last `order` values; with covariates (`n` rows,
one per simulated value) and no `init` the start values are drawn from the innovation law and a warning is given.
`nrep` returns an `nrep` x `n` matrix, otherwise a vector. `rng` is an `AbstractRNG` (default: the global one).

With `legacy = true` the old simulator (orders 1 and 2) runs with `n_burn_in` (default 200) burn-in values;
`init`, `nrep` and `rng` are not available there (the global RNG is used); `n_burn_in` is not available without it.
"""
function cocoSim(type::AbstractString, order::Integer, parameter::AbstractVector{<:Real}, n::Integer;
        covariates = nothing, link::AbstractString = "log", init = nothing, nrep = nothing, rng = nothing,
        legacy::Bool = false, n_burn_in = nothing)
    if !legacy
        n_burn_in === nothing || throw(ArgumentError("n_burn_in applies only with legacy = true"))
        return generic_sim(type, order, parameter, n; xreg = _as_xreg(covariates), init = init, link = link,
            nrep = nrep, rng = rng === nothing ? Random.default_rng() : rng)
    end
    (init === nothing && nrep === nothing && rng === nothing) ||
        throw(ArgumentError("init, nrep and rng are not available with legacy = true"))
    order in (1, 2) || throw(ArgumentError("legacy = true is available for orders 1 and 2 only, got order $order"))
    return _cocoSim_legacy(type, order, _public_to_legacy(Float64.(parameter), covariates !== nothing), n,
        covariates, link, n_burn_in === nothing ? 200 : n_burn_in)
end

"""
    compute_scores(fit; max_x = 0)

Logarithmic, quadratic and ranked probability score of a fit (means over `t = order + 1, ..., n`). The summation
range of the one-step pmfs starts at `max_x` and grows until the mass is at least 1 - 1e-10 (cap 170, then a
warning). Returns a `Dict` with keys `"logarithmic_score"`, `"quadratic_score"`, `"ranked_probability_score"`
and, for generic fits, `"warning"`. Legacy fits: `max_x` is the fixed range, 0 stands for the old default 50.
"""
function compute_scores(fit; max_x::Integer = 0)
    _is_legacy(fit) && return _compute_scores_legacy(_legacy_view(fit), max_x == 0 ? 50 : max_x)
    m = _fit_model(fit)
    return ho_scores(m.p, m.gp, m.par, m.data; max_x = Int(max_x), xreg = m.xreg, link = m.link)
end

"""
    cocoPit(fit; n_bins = 10)

Non-randomized PIT histogram (Czado et al., 2009). Returns a `Dict` with `"Pit_values"`, `"bins"` (right
edges) and, for generic fits, the chi-square `"p_value"`, `"confidence_bands"`, `"J"` (= `n_bins + 1`, as in
the R package) and `"warning"`.
"""
function cocoPit(fit; n_bins::Integer = 10)
    _is_legacy(fit) && return _cocoPit_legacy(_legacy_view(fit), n_bins)
    m = _fit_model(fit)
    return ho_pit(m.p, m.gp, m.par, m.data; J = Int(n_bins), xreg = m.xreg, link = m.link)
end

"""
    cocoResid(fit)

Conditional mean and variance of the one-step pmfs and the residuals of a fit (also of legacy fits, with the
generic assessment code). `Dict` with `"fitted"`, `"residuals"`, `"pe_resid"` (Pearson), `"cond_var"`,
`"warning"` (each over `t = order + 1, ..., n`).
"""
function cocoResid(fit)
    m = _fit_model(fit)
    return ho_resid(m.p, m.gp, m.par, m.data; xreg = m.xreg, link = m.link)
end

"""
    cocoDensity(x, past, parameter)
    cocoCdf(q, past, parameter)

One-step pmf `P(X_t = x | past)` and cdf `P(X_t <= q | past)` of the model of order `length(past)` (1 to 4, no
covariates); `parameter = [lambda, alpha[s][, eta]]` (`eta` may be omitted for the Poisson model).
"""
cocoDensity(x::AbstractVector{<:Real}, past::AbstractVector{<:Integer}, parameter::AbstractVector{<:Real}) =
    ho_dGP(x, past, parameter)

@doc (@doc cocoDensity) cocoCdf(q::AbstractVector{<:Real}, past::AbstractVector{<:Integer},
    parameter::AbstractVector{<:Real}) = ho_pGP(q, past, parameter)

"""
    cocoPredictOneStep(fit; covariates = nothing, epsilon = 1e-8, max = nothing, alpha = 0.05)

Exact one-step-ahead predictive pmf given the last `order` observations. `covariates` is the covariate row of
the forecast time (fits with covariates). Without `max` the support grows until it carries 1 - `epsilon` of the
mass (cap 170). Returns a `Dict` with `"density"`, `"x"`, `"mode"`, `"mean"`, `"median"`, `"lower"`, `"upper"`
(alpha / 2 and 1 - alpha / 2 quantiles) and the aliases `"probabilities"`, `"prediction_mode"`,
`"prediction_median"`. Legacy fits: old function on the support `0:max` (default 10); keys `"probabilities"`,
`"x"`, `"prediction_mode"`, `"prediction_median"`.
"""
function cocoPredictOneStep(fit; covariates = nothing, epsilon::Real = 1e-8,
        max::Union{Nothing, Integer} = nothing, alpha::Real = 0.05)
    cov = covariates === nothing ? nothing : vec(Float64.(covariates))
    if _is_legacy(fit)
        return _cocoPredictOneStep_legacy(_legacy_view(fit), 0:(max === nothing ? 10 : max), cov)
    end
    m = _fit_model(fit)
    (m.xreg === nothing) == (cov === nothing) ||
        throw(ArgumentError("covariates must be given for a fit with covariates, and only then"))
    out = ho_forecast_onestep(m.p, m.gp, m.par, m.data; max = max === nothing ? nothing : Int(max),
        epsilon = epsilon, xcast = cov, link = m.link, alpha = alpha)
    out["probabilities"] = out["density"]
    out["prediction_mode"] = out["mode"]
    out["prediction_median"] = out["median"]
    return out
end

"""
    cocoPredictKsteps(fit, k; number_simulations = 1000, covariates = nothing,
                      simulate_one_step_ahead = false, epsilon = 1e-8, max = nothing, rng = nothing)

k-step-ahead predictive distributions by parametric simulation of `number_simulations` paths from the last
`order` observations (one call of the generic simulator). `covariates` has `k` rows (the forecast times) for fits
with covariates. Step 1 is the exact one-step pmf (see [`cocoPredictOneStep`](@ref)) unless
`simulate_one_step_ahead = true`. Returns a `Dict` with a `DataFrame` `"prediction_i"` (columns `value`,
`frequency`) per step and `"length"` = k. Legacy fits: old forward simulation (global RNG, no exact step 1).
"""
function cocoPredictKsteps(fit, k::Integer; number_simulations::Integer = 1000, covariates = nothing,
        simulate_one_step_ahead::Bool = false, epsilon::Real = 1e-8, max::Union{Nothing, Integer} = nothing,
        rng = nothing)
    k >= 1 || throw(ArgumentError("k must be a positive integer"))
    if _is_legacy(fit)
        return _cocoPredictKsteps_legacy(_legacy_view(fit), k, number_simulations, covariates)
    end
    m = _fit_model(fit)
    length(m.data) >= m.p || throw(ArgumentError("cocoPredictKsteps needs at least $(m.p) observations"))
    xreg = _as_xreg(covariates)
    if m.xreg === nothing
        xreg === nothing || throw(ArgumentError("covariates are given but the fit has none"))
    else
        (xreg !== nothing && size(xreg, 1) == k && size(xreg, 2) == size(m.xreg, 2)) ||
            throw(ArgumentError("covariates must have k = $k rows and $(size(m.xreg, 2)) columns"))
    end
    paths = generic_sim(m.type, m.p, m.par, k; xreg = xreg, init = m.data[(end - m.p + 1):end], link = m.link,
        nrep = number_simulations, rng = rng === nothing ? Random.default_rng() : rng)
    out = get_relative_frequencies(paths)
    if !simulate_one_step_ahead
        one = ho_forecast_onestep(m.p, m.gp, m.par, m.data; max = max === nothing ? nothing : Int(max),
            epsilon = epsilon, xcast = xreg === nothing ? nothing : vec(xreg[1, :]), link = m.link)
        out["prediction_1"] = DataFrame(value = one["x"], frequency = one["density"])
    end
    return out
end

"""
    cocoBoot(fit; lags = 1:21, n_bootstrap = 1000, alpha = 0.05, n_burn_in = nothing, rng = nothing)

Parametric-bootstrap acceptance envelope of the autocorrelation function: `n_bootstrap` series of the length of
the data are simulated from the fit and their sample ACFs at `lags` are computed (covariates: the first `order`
observations are the start). Returns a `Dict` with `"acfs"` (`n_bootstrap` x `length(lags)` replicates),
`"lower"`, `"upper"` (alpha / 2 and 1 - alpha / 2 quantiles), `"acf_data"`, `"in_interval"` and `"lags"`.
`n_burn_in` (default 200) applies to legacy fits only, which use the old simulator and the global RNG.
"""
function cocoBoot(fit; lags = 1:21, n_bootstrap::Integer = 1000, alpha::Real = 0.05, n_burn_in = nothing,
        rng = nothing)
    lags = collect(Int, lags)
    n = length(fit["data"])
    (!isempty(lags) && minimum(lags) >= 1 && maximum(lags) <= n - 1) ||
        throw(ArgumentError("cocoBoot: the lags must lie between 1 and the length of the time series minus one ($(n - 1))"))
    if _is_legacy(fit)
        o = _cocoBoot_legacy(_legacy_view(fit), lags, n_bootstrap, alpha, n_burn_in === nothing ? 200 : n_burn_in)
        return Dict{String, Any}("lower" => o["lower"], "upper" => o["upper"], "in_interval" => o["in_interval"],
            "acf_data" => o["pacf_data"], "acfs" => o["pacfs"], "lags" => o["lags"])
    end
    n_burn_in === nothing || throw(ArgumentError("n_burn_in applies only to legacy fits"))
    m = _fit_model(fit)
    b = generic_boot_acf(m.type, m.p, m.par, m.data, maximum(lags), n_bootstrap; xreg = m.xreg, link = m.link,
        confidence = 1 - alpha, rng = rng === nothing ? Random.default_rng() : rng)
    lower, upper = b.lower[lags], b.upper[lags]
    acf_data = autocor(m.data, lags; demean = true)
    return Dict{String, Any}("lower" => lower, "upper" => upper,
        "in_interval" => (lower .< acf_data) .& (upper .> acf_data), "acf_data" => acf_data,
        "acfs" => b.acfs[:, lags], "lags" => lags)
end
