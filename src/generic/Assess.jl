# Assessment of the generic order 1-4 models: one pass over the one-step predictive pmfs of a fitted model
# (port of ho_assess / coco_ho_assess), scores, PIT, residuals, dGP / pGP and the exact one-step forecast.
# Parameters are in the layout of a fit: `[lambda] alpha [eta] [beta]` (lambda only without covariates).

# splits a parameter vector: (alpha, eta, lambda) with lambda a number (no covariates) or the vector of the rates
# lambda_t = link(x_t' beta) at t = p + 1, ..., T
function ho_split_par(par::AbstractVector{<:Real}, p::Int, gp::Bool, data::AbstractVector{<:Integer};
        xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing, link::AbstractString = "log")
    nU = (1 << p) - 1
    cov = xreg !== nothing
    o = cov ? 0 : 1
    length(par) == o + nU + gp + (cov ? size(xreg, 2) : 0) ||
        throw(ArgumentError("par has the wrong length for order $p"))
    alpha = Float64.(par[(o + 1):(o + nU)])
    eta = gp ? Float64(par[o + nU + 1]) : 0.0
    if cov
        size(xreg, 1) == length(data) || throw(ArgumentError("xreg needs one row per observation"))
        beta = par[(nU + gp + 1):end]
        lf = ho_link(link)
        lambda = [lf(sum(xreg[t, j] * beta[j] for j in eachindex(beta))) for t in (p + 1):length(data)]
    else
        lambda = Float64(par[1])
    end
    return (alpha, eta, lambda)
end

"""
    ho_assess(p, gp, lambda, alpha, eta, data; lower = 0, tol = 1e-10, moments = false, nthreads = Threads.nthreads())

One pass over the one-step predictive pmfs of observations t = p + 1, ..., T. Returns `(res, warning)`: `res`
has one row per t and the columns p(x_t), sum_x p(x)^2, ranked probability score, F(x_t - 1), F(x_t), conditional
mean and variance (NaN unless `moments`; exact, computed from the law of the carried-over part). `lambda` is one
number (one pmf per distinct history) or a vector with one rate per t (covariates, one pmf per t). The upper limit
K of a pmf starts at max(lower, x_t over the rows sharing the pmf) and doubles until the mass is at least 1 - tol,
at most 170; if the cap is hit with less mass, `warning` is a message (else `nothing`). Workers take pmfs from a
shared queue, most expensive first; the result does not depend on `nthreads`.
"""
function ho_assess(p::Int, gp::Bool, lambda::Union{Real, AbstractVector{<:Real}}, alpha::AbstractVector{<:Real},
        eta::Real, data::AbstractVector{<:Integer}; lower::Int = 0, tol::Real = 1e-10, moments::Bool = false,
        nthreads::Int = Threads.nthreads())
    1 <= p <= 4 || throw(ArgumentError("order must be between 1 and 4"))
    length(alpha) == (1 << p) - 1 || throw(ArgumentError("wrong number of alpha parameters"))
    T = length(data)
    n = T - p
    n < 1 && throw(ArgumentError("the series is too short for the order"))
    cov = lambda isa AbstractVector && length(lambda) != 1
    cov && length(lambda) != n && throw(ArgumentError("lambda must have length 1 or length(data) - order"))
    0 <= lower <= HO_MAX_COUNT || throw(ArgumentError("lower must be between 0 and $HO_MAX_COUNT"))
    all(x -> 0 <= x <= HO_MAX_COUNT, data) ||
        throw(ArgumentError("counts must be integers between 0 and $HO_MAX_COUNT"))
    unit = ho_clamp_rates(ho_rates(Float64.(alpha), p))
    eta = Float64(eta)
    lam(i) = lambda isa Real ? Float64(lambda) : Float64(lambda[cov ? i : 1])
    # rows with the same pmf: the same history (constant rate) or one row each
    rows = Vector{Vector{Int}}()
    seen = Dict{NTuple{4, Int}, Int}()
    for i in 1:n
        key = cov ? (i, 0, 0, 0) : ntuple(j -> j <= p ? Int(data[i + j - 1]) : 0, 4)
        g = get!(seen, key) do
            push!(rows, Int[])
            length(rows)
        end
        push!(rows[g], i)
    end
    ng = length(rows)
    npr = [prod(Float64(data[rows[g][1] + j] + 1) for j in 0:(p - 1)) for g in 1:ng]
    queue = sortperm(npr; rev = true, alg = MergeSort)   # largest tables first, ties in order of appearance
    res = zeros(n, 7)
    capped = zeros(Bool, ng)
    # the tables of one history are charged to a budget shared by the workers (MemGate of ho_assess): the result
    # is outside of it, a worker waits until its tables fit
    gate = HOMemGate(max(0.25 * HO_MEM_CAP, HO_MEM_CAP - (8.0 * 7 * n + 16.0 * n + 1e6)), HO_WORK_SHARE)
    next = Threads.Atomic{Int}(0)
    function worker()
        while true
            pos = Threads.atomic_add!(next, 1) + 1
            pos > ng && return
            g = queue[pos]
            ho_assess_group!(res, rows[g], g, capped, p, gp, lam(rows[g][1]), unit, eta, data, lower, tol, moments, gate)
        end
    end
    nw = max(1, min(nthreads, ng))
    if nw == 1
        worker()
    else
        foreach(wait, [Threads.@spawn(worker()) for _ in 1:nw])
    end
    warning = any(capped) ?
              "The predictive pmf carries less than 1 - $tol of its mass on 0..$HO_MAX_COUNT for some " *
              "observations; scores, PIT values and moments use the truncated pmf." : nothing
    return (res, warning)
end

# pmf of one history (rows R share it) with the growing summation range, written to the rows of res
function ho_assess_group!(res, R, g, capped, p, gp, lam, unit, eta, data, lower, tol, moments, gate = nothing)
    i0 = R[1]
    theta = lam .* unit
    hist = Int.(data[i0:(i0 + p - 1)])
    K = max(lower, 1, maximum(data[i + p] for i in R))
    gr = Float64[]
    p > 1 && (gr = ho_rlaw(p, theta, eta, gp, hist, maximum(data[i + p] for i in R); gate = gate))
    d = Float64[]
    while true
        if p > 1
            z = ho_innov(theta[(1 << p) + 1], eta, gp, K)
            rm = length(gr) - 1
            d = [sum(gr[r + 1] * z[k - r + 1] for r in 0:min(k, rm)) for k in 0:K]
        else
            d = ho_pmf(p, theta, eta, gp, hist, K)
        end
        mass = sum(d)
        !(mass < 1 - tol) && break                # enough mass (or not finite: the caller checks)
        if K >= HO_MAX_COUNT
            capped[g] = true
            break
        end
        K = min(max(2K, 8), HO_MAX_COUNT)
    end
    F = cumsum(d)
    s2 = sum(abs2, d)
    s2F = sum(abs2, F)
    suf = reverse(cumsum(reverse(F)))             # suf[k + 1] = sum_{j >= k} F[j]
    mean_, var_ = NaN, NaN
    if moments
        if p > 1
            mass = sum(gr)
            r = 0:(length(gr) - 1)
            mr = sum(r .* gr) / mass
            mean_, var_ = mr, sum((r .- mr) .^ 2 .* gr) / mass
            mean_ += theta[(1 << p) + 1] / (1 - eta)
            var_ += theta[(1 << p) + 1] / (1 - eta)^3
        else
            mean_, var_ = ho_cond_moments(p, theta, eta, gp, hist; gate = gate)
        end
    end
    for i in R
        xt = Int(data[i + p])
        res[i, 1] = d[xt + 1]
        res[i, 2] = s2
        res[i, 3] = s2F - 2 * suf[xt + 1] + (K + 1 - xt)
        res[i, 4] = xt > 0 ? F[xt] : 0.0
        res[i, 5] = F[xt + 1]
        res[i, 6] = mean_
        res[i, 7] = var_
    end
    return nothing
end

# check_par, rates and ho_assess for a fit (par in the layout of a fit); errors if a pmf is not finite
function ho_assess_par(p::Int, gp::Bool, par::AbstractVector{<:Real}, data::AbstractVector{<:Integer};
        xreg = nothing, link::AbstractString = "log", lower::Int = 0, tol::Real = 1e-10, moments::Bool = false,
        nthreads::Int = Threads.nthreads())
    alpha, eta, lambda = ho_split_par(par, p, gp, data; xreg = xreg, link = link)
    alpha, eta = ho_check_par(alpha, eta, gp, p, lambda)
    res, warning = ho_assess(p, gp, lambda, alpha, eta, data; lower = lower, tol = tol, moments = moments,
                             nthreads = nthreads)
    all(isfinite, @view res[:, 1:(moments ? 7 : 5)]) ||
        throw(ErrorException("coconots: the predictive pmf is not finite (floating-point overflow in the " *
                             "density recursions for these counts and parameters)"))
    return (res, warning)
end

function ho_check_assess_input(data, p, fun, max_x = nothing)
    max_x !== nothing && max_x > HO_MAX_COUNT &&
        throw(ArgumentError("coconots: max_x = $max_x exceeds the largest supported count $HO_MAX_COUNT"))
    length(data) >= p + 1 || throw(ArgumentError("coconots: $fun needs at least $(p + 1) observations"))
    return nothing
end

"""
    ho_scores(p, gp, par, data; max_x = 50, xreg = nothing, link = "log", nthreads)

Logarithmic, quadratic and ranked probability score (means over t = p + 1, ..., T) as a `Dict`
(keys `"logarithmic_score"`, `"quadratic_score"`, `"ranked_probability_score"`, `"warning"`).
"""
function ho_scores(p::Int, gp::Bool, par::AbstractVector{<:Real}, data::AbstractVector{<:Integer};
        max_x::Int = 50, kwargs...)
    ho_check_assess_input(data, p, "scores", max_x)
    res, warning = ho_assess_par(p, gp, par, data; lower = max_x, kwargs...)
    return Dict("logarithmic_score" => mean(-log.(res[:, 1])),
                "quadratic_score" => mean(-2 .* res[:, 1] .+ res[:, 2]),
                "ranked_probability_score" => mean(res[:, 3]), "warning" => warning)
end

# upper tail of the chi-square distribution with k degrees of freedom and its quantile
ho_chisq_upper(x::Real, k::Real) = SpecialFunctions.gamma_inc(k / 2, x / 2)[2]
ho_chisq_quantile(pr::Real, k::Real) = 2 * SpecialFunctions.gamma_inc_inv(k / 2, pr, 1 - pr)

"""
    ho_pit(p, gp, par, data; J = 10, conf_alpha = 0.05, xreg = nothing, link = "log", nthreads)

Non-randomized PIT histogram with `J` bins: a `Dict` with `"Pit_values"`, `"bins"` (right edges), the chi-square
`"p_value"` of uniformity, `"confidence_bands"` and `"J"` = bins + 1 as in the R package.
"""
function ho_pit(p::Int, gp::Bool, par::AbstractVector{<:Real}, data::AbstractVector{<:Integer};
        J::Int = 10, conf_alpha::Real = 0.05, kwargs...)
    J >= 1 || throw(ArgumentError("The value of J must be a positive integer"))
    ho_check_assess_input(data, p, "PIT")
    res, warning = ho_assess_par(p, gp, par, data; kwargs...)
    u = collect(range(0, 1; length = J + 1))
    cdf = zeros(J + 1)
    for i in axes(res, 1)
        lo, hi = res[i, 4], res[i, 5]
        for j in 1:(J + 1)
            t = (u[j] - lo) / (hi - lo)
            isnan(t) && (t = 1.0)
            cdf[j] += clamp(t, 0.0, 1.0)
        end
    end
    d = diff(cdf ./ size(res, 1))
    npit = length(data) - p
    stat = sum((d .* npit .- npit / J) .^ 2 ./ (npit / J))
    band = sqrt(ho_chisq_quantile(1 - conf_alpha, J - 1) / J^2 * npit) / npit
    return Dict("Pit_values" => d, "bins" => u[2:end], "p_value" => ho_chisq_upper(stat, J - 1),
                "confidence_bands" => 1 / J .+ [-band, band], "J" => J + 1, "warning" => warning)
end

"""
    ho_resid(p, gp, par, data; xreg = nothing, link = "log", nthreads)

Conditional mean, residuals, Pearson residuals and conditional variance of the one-step predictive pmfs
(a `Dict` with keys `"fitted"`, `"residuals"`, `"pe_resid"`, `"cond_var"`).
"""
function ho_resid(p::Int, gp::Bool, par::AbstractVector{<:Real}, data::AbstractVector{<:Integer}; kwargs...)
    ho_check_assess_input(data, p, "residuals")
    res, warning = ho_assess_par(p, gp, par, data; moments = true, kwargs...)
    fitted, v = res[:, 6], res[:, 7]
    r = data[(p + 1):end] .- fitted
    return Dict("fitted" => fitted, "residuals" => r, "pe_resid" => r ./ sqrt.(v), "cond_var" => v,
                "warning" => warning)
end

# one-step pmf on 0..xmax of the order length(past) model, par = lambda, alpha[, eta] (no covariates)
function ho_dgp_pmf(past::AbstractVector{<:Integer}, par::AbstractVector{<:Real}, xmax::Int)
    p = length(past)
    1 <= p <= 4 || throw(ArgumentError("past must contain the last 'order' observations, with order 1, 2, 3 or 4"))
    (any(<(0), past) || any(>(HO_MAX_COUNT), past)) &&
        throw(ArgumentError("past must contain integers between 0 and $HO_MAX_COUNT"))
    nU = (1 << p) - 1
    length(par) in (nU + 1, nU + 2) ||
        throw(ArgumentError("par must contain $(nU + 1) values (Poisson) or $(nU + 2) values (with eta) for order $p"))
    par = Float64.(par)
    length(par) == nU + 1 && push!(par, 0.0)
    alpha, eta = ho_check_par(par[2:(nU + 1)], par[nU + 2], true, p, par[1])
    theta = ho_clamp_rates(par[1] .* ho_rates(alpha, p))
    return ho_pmf(p, theta, eta, eta != 0, Int.(past), xmax)
end

function ho_dgp_check_x(x, arg)
    all(isfinite, x) || throw(ArgumentError("$arg must be a numeric vector without missing values"))
    maximum(x; init = 0) > HO_MAX_COUNT &&
        throw(ArgumentError("coconots: '$arg' exceeds the largest supported count $HO_MAX_COUNT"))
    return x
end

"""
    ho_dGP(x, past, par)

`P(X_t = x | past)` of the order `length(past)` model (orders 1 to 4, no covariates), `par = lambda, alpha[, eta]`
(`eta` may be omitted for the Poisson model). Negative `x` give 0.
"""
function ho_dGP(x::AbstractVector{<:Real}, past::AbstractVector{<:Integer}, par::AbstractVector{<:Real})
    ho_dgp_check_x(x, "x")
    all(v -> v == round(v), x) || throw(ArgumentError("x must be an integer"))
    out = zeros(length(x))
    keep = x .>= 0
    any(keep) && (out[keep] = ho_dgp_pmf(past, par, Int(maximum(x[keep])))[Int.(x[keep]) .+ 1])
    return out
end

"""
    ho_pGP(q, past, par)

`P(X_t <= q | past)` as `ho_dGP`; non-integer `q` is rounded down.
"""
function ho_pGP(q::AbstractVector{<:Real}, past::AbstractVector{<:Integer}, par::AbstractVector{<:Real})
    q = floor.(ho_dgp_check_x(q, "q"))
    out = zeros(length(q))
    keep = q .>= 0
    any(keep) && (out[keep] = cumsum(ho_dgp_pmf(past, par, Int(maximum(q[keep]))))[Int.(q[keep]) .+ 1])
    return out
end

"""
    ho_forecast_onestep(p, gp, par, data; max = nothing, epsilon = 1e-12, xcast = nothing, link = "log", alpha = 0.05)

Exact one-step forecast pmf given the last `p` observations (`par` in the layout of a fit; with covariates the
rate is link(xcast' beta)). Without `max` the support starts at 0..60 and is doubled until it carries 1 - epsilon
of the mass, until a pmf value is not finite, or until 170; if less than half of the mass lies on the supported
counts there is an error. Returns a `Dict` with `"density"` (truncated at 1 - epsilon), `"mode"`, `"mean"`,
`"median"`, `"x"`, `"lower"`, `"upper"` (alpha / 2 and 1 - alpha / 2 quantiles; `Inf` if not reached).
"""
function ho_forecast_onestep(p::Int, gp::Bool, par::AbstractVector{<:Real}, data::AbstractVector{<:Integer};
        max::Union{Nothing, Int} = nothing, epsilon::Real = 1e-12, xcast::Union{Nothing, AbstractVector{<:Real}} = nothing,
        link::AbstractString = "log", alpha::Real = 0.05)
    max !== nothing && max > HO_MAX_COUNT &&
        throw(ArgumentError("coconots: max = $max exceeds the largest supported count $HO_MAX_COUNT"))
    length(data) >= p || throw(ArgumentError("coconots: predict needs at least $p observations"))
    any(>(HO_MAX_COUNT), data) && throw(ArgumentError("coconots: counts above $HO_MAX_COUNT are not supported"))
    nU = (1 << p) - 1
    parameter = if xcast === nothing
        Float64.(par)
    else
        k = length(xcast)
        vcat(ho_link(link)(sum(par[(end - k + 1):end] .* xcast)), Float64.(par[1:(end - k)]))
    end
    gp || push!(parameter, 0.0)
    past = Int.(data[(end - p + 1):end])
    pmf(m) = ho_dgp_pmf(past, parameter, m)
    max_use = max === nothing ? 60 : max
    res = pmf(max_use)
    if max === nothing
        while true
            all(isfinite, res) && max_use < HO_MAX_COUNT && sum(res) < 1 - epsilon || break
            max_use = min(2 * max_use, HO_MAX_COUNT)
            res = pmf(max_use)
        end
    end
    densities = res
    if max !== nothing
        all(isfinite, densities) || throw(ErrorException("coconots: the predictive pmf is not finite"))
    else
        nonfinite = findfirst(!isfinite, densities)
        lead = nonfinite === nothing ? densities : densities[1:(nonfinite - 1)]
        if (max_use >= HO_MAX_COUNT || nonfinite !== nothing) && sum(lead) < 0.5
            throw(ErrorException("coconots: the predictive pmf carries only $(sum(lead)) of its mass on the " *
                                 "supported counts 0..$HO_MAX_COUNT; the conditional mean is far above the count " *
                                 "limit. No forecast is returned."))
        end
        nonfinite !== nothing && (densities = densities[1:Base.max(1, nonfinite - 1)])
    end
    mode_ = argmax(densities) - 1
    median_ = findfirst(>=(0.5), cumsum(densities)) - 1
    if max === nothing
        reached = findfirst(>=(1 - epsilon), cumsum(densities))
        densities = densities[1:(reached === nothing ? length(densities) : reached)]
    end
    cdf = cumsum(densities)
    x = collect(0:(length(densities) - 1))
    q(pr) = (i = findfirst(>=(pr), cdf); i === nothing ? Inf : i - 1)
    return Dict("density" => densities, "mode" => mode_, "mean" => sum(densities .* x), "median" => median_,
                "x" => x, "lower" => q(alpha / 2), "upper" => q(1 - alpha / 2))
end
