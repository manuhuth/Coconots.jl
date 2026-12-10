# Simulation of the generic order 1-4 models and the bootstrap ACF. Port of cocoSim_ho.R / simHOmulti /
# simHOcovmulti and coco_ho_boot_acf / ho_acf_rows of the R package coconots.
#
# X_t = R + Z: R is the carried-over part, drawn by inverse transform from g(r | history) (ho_rlaw), Z the
# GP(lambda_t, eta) innovation. All paths advance together, one time step at a time: the laws g of the
# distinct histories of a step that are not cached yet are computed in parallel (greedy queue, most
# expensive first), the draws are then taken serially. All uniforms are drawn up front from `rng`, so the
# paths do not depend on the number of threads.

using Statistics: quantile

const HO_UNIT_ROOT_TOL = 1e-7
# bytes of the per-history cache of conditional cdfs, at most (and 0.128 of the budget HO_SIM_BUDGET)
const HO_SIM_CACHE_MAX = 2.56e8
ho_sim_cache_cap() = min(HO_SIM_CACHE_MAX, HO_SIM_BUDGET[] * 0.128)

"""
    ho_sim_budget(bytes)

Set the memory budget of the simulators for the cache and the table workspaces together (bytes <= 0: the default
HO_MEM_CAP) and return the previous value. A single window table larger than the budget is still built, up to the
limit of ho_mem_limit (a warning reports it). For tests.
"""
function ho_sim_budget(bytes::Real)
    old = HO_SIM_BUDGET[]
    HO_SIM_BUDGET[] = bytes > 0 ? float(bytes) : HO_MEM_CAP
    return old
end

# run f(i) for i in order (a permutation of the item indices) on up to `cores` tasks, each pulling the next
# item from a shared counter
function ho_sim_greedy(f, order::AbstractVector{Int}, cores::Int)
    n = length(order)
    nw = max(1, min(cores, Threads.nthreads(), n))
    if nw == 1
        foreach(f, order)
        return nothing
    end
    next = Threads.Atomic{Int}(1)
    tasks = [Threads.@spawn begin
                 while true
                     k = Threads.atomic_add!(next, 1)
                     k > n && break
                     f(order[k])
                 end
             end for _ in 1:nw]
    foreach(wait, tasks)
    return nothing
end

"""
    ho_stationary_start(lambda, alpha, eta, p, gp, U)

Rows of exact draws of the first p values from the stationary law of the order-p window model: X_j is the sum
of the independent components W_T ~ GP(m_T, eta), T a nonempty subset of the lags 1..p containing j,
m_T = theta_T + theta_{T + {p+1}}. `U` is an n x (2^p - 1) matrix of uniforms (one per component, inverse
transform). Returns an n x p integer matrix.
"""
function ho_stationary_start(lambda::Real, alpha::AbstractVector{<:Real}, eta::Real, p::Int, gp::Bool,
        U::AbstractMatrix{<:Real})
    top = 1 << p
    theta = ho_clamp_rates(lambda .* ho_rates(alpha, p))
    m = [theta[t + 1] + theta[t + top + 1] for t in 1:(top - 1)]
    n = size(U, 1)
    W = zeros(Int, n, top - 1)
    for t in 1:(top - 1)
        m[t] > 0 || continue
        cdf = cumsum(ho_innov(m[t], eta, gp, HO_MAX_COUNT))
        for b in 1:n
            W[b, t] = ho_sim_invert(cdf, U[b, t], m[t], eta)
        end
    end
    return [sum(W[b, t] for t in 1:(top - 1) if (t >> (j - 1)) & 1 == 1) for b in 1:n, j in 1:p]
end

# smallest k with cdf[k + 1] >= u; a draw above the count limit is an error (as in the other simulators)
function ho_sim_invert(cdf::AbstractVector{<:Real}, u::Real, theta::Real, eta::Real)
    k = searchsortedfirst(cdf, u)
    k > length(cdf) && throw(ArgumentError("coconots: counts above $HO_MAX_COUNT are not supported " *
        "(factorial overflow); a simulated Generalized Poisson innovation exceeds $HO_MAX_COUNT " *
        "(rate = $theta, eta = $eta)"))
    return k - 1
end

"""
    ho_check_sim_mean(p, alpha, eta, lambdas, start; constant = false)

Stop before simulating if the model implies counts that cannot stay below the count limit 170: the unit root
(1 - sum(alpha) <= 1e-7) always, then an upper bound m_t = sum(alpha) max(m_{t-p..t-1}) + lambda_t / (1 - eta)
of the mean count, run forward from the means `start` of the p start values. `constant`: one rate, the bound is
the stationary mean.
"""
function ho_check_sim_mean(p::Int, alpha::AbstractVector{<:Real}, eta::Real, lambdas, start; constant::Bool = false)
    s = sum(alpha)
    inn = lambdas ./ (1 - eta)
    fail(msg) = throw(ArgumentError("coconots: counts above $HO_MAX_COUNT are not supported (factorial overflow); " *
        msg * " The mean count would exceed the largest supported count $HO_MAX_COUNT (a simulation, bootstrap " *
        "or k-step forecast cannot stay below it). Causes are an innovation rate that is too large for the count " *
        "limit or autoregressive coefficients that sum to one (unit root); check the fitted parameters."))
    1 - s <= HO_UNIT_ROOT_TOL && fail("The autoregressive coefficients sum to one " *
        "(1 - sum(alpha) = $(1 - s) <= $HO_UNIT_ROOT_TOL), so the stationary mean is not finite.")
    if constant
        mu = only(inn) / (1 - s)
        (!isfinite(mu) || mu > HO_MAX_COUNT || maximum(start) > HO_MAX_COUNT) &&
            fail("The stationary mean lambda / ((1 - sum(alpha)) (1 - eta)) = $mu (sum(alpha) = $s, eta = $eta).")
        return nothing
    end
    m = collect(float.(start))
    length(m) == 1 && (m = fill(m[1], p))
    for t in eachindex(inn)
        new = s * maximum(m) + inn[t]
        (!isfinite(new) || new > HO_MAX_COUNT) && fail("At step $t the mean count is bounded by $new " *
            "(innovation mean lambda_t / (1 - eta) = $(inn[t]), sum(alpha) = $s).")
        m = vcat(m[2:end], new)
    end
    return nothing
end

# conditional cdf of the carried-over part given a history, rates th by mask (innovation rate not used)
function ho_sim_rcdf(p::Int, th::AbstractVector{<:Real}, eta::Real, gp::Bool, hist::AbstractVector{<:Integer}, gate = nothing)
    return cumsum(ho_rlaw(p, th, eta, gp, hist, 1; gate = gate))
end

function generic_sim_impl(type::AbstractString, order::Integer, par::AbstractVector{<:Real}, n::Integer;
        xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing, init = nothing, link::AbstractString = "log",
        nrep::Union{Nothing, Integer} = nothing, rng::Random.AbstractRNG = Random.default_rng(),
        cores::Integer = Threads.nthreads())
    p = Int(order)
    nb = nrep === nothing ? 1 : Int(nrep)
    type in ("Poisson", "GP") || throw(ArgumentError("Option 'type' must be either Poisson or GP"))
    1 <= p <= 4 || throw(ArgumentError("order must be between 1 and 4"))
    n >= 1 || throw(ArgumentError("The value of 'length' must be a positive integer value"))
    nb >= 1 || throw(ArgumentError("nrep must be a positive integer"))
    init !== nothing && length(init) < p &&
        throw(ArgumentError("Option 'init' must contain at least $p values (the order of the model)"))
    gp = type == "GP"
    nU = (1 << p) - 1
    cov = xreg !== nothing
    k = cov ? size(xreg, 2) : 0
    nexp = (cov ? 0 : 1) + nU + gp + k
    length(par) == nexp || throw(ArgumentError("Number of parameters must equal $nexp for the $type $p model" *
        (cov ? " with $k covariates" : "")))
    o = cov ? 0 : 1
    alpha = float.(par[(o + 1):(o + nU)])
    eta = gp ? float(par[o + nU + 1]) : 0.0
    cov || ((alpha, eta) = ho_check_par(alpha, eta, gp, p, par[1]))
    size_ = max(Int(n) + (init === nothing ? 0 : p), p)
    start = init === nothing ? nothing : Int.(init[(end - p + 1):end])
    start !== nothing && any(<(0), start) && throw(ArgumentError("negative or missing counts in init"))
    start !== nothing && ho_check_count_limit(start, "initial")
    c = ho_clamp_rates(ho_rates(alpha, p))
    top = 1 << p
    data = zeros(Int, nb, size_)
    if !cov
        lambda = float(par[1])
        mu = lambda / ((1 - sum(alpha)) * (1 - eta))
        ho_check_sim_mean(p, alpha, eta, [lambda], start === nothing ? 0 : start; constant = true)
        # stop at once if the table of a history at the stationary mean alone needs more than 8 GB: about
        # 2.2 (mu + 1)^(order + 1) bytes (measured at order 4 in C++); the simulation would build larger and
        # larger tables for minutes before it stops
        need = 2.2 * (mu + 1)^(p + 1)
        isfinite(need) && need > 8e9 && p >= 4 &&
            throw(ErrorException("coconots: the order-$p recursion needs about $(round(need / 1e9; digits = 1)) GB " *
                "for one evaluation at the stationary mean $(round(mu; digits = 1)), above the cap (the counts are " *
                "too large for this order)"))
        U0 = rand(rng, nb, nU)
        UR = rand(rng, nb, size_)
        UZ = rand(rng, nb, size_)
        data[:, 1:p] .= start === nothing ? ho_stationary_start(lambda, alpha, eta, p, gp, U0) :
                        repeat(reshape(start, 1, p), nb)
        ho_check_count_limit(data[:, 1:p], "simulated")
        lams = fill(lambda, size_)
        lam_of = t -> lambda
    else
        size(xreg, 1) >= (init === nothing ? size_ : size_ - p) ||
            throw(ArgumentError("xreg must have one row per simulated observation, i.e. at least " *
                "$(init === nothing ? size_ : size_ - p) rows"))
        any(!isfinite, xreg) && throw(ArgumentError("xreg must be finite"))
        beta = float.(par[(nU + gp + 1):end])
        lf = ho_link(link)
        lams = [lf(sum(xreg[i, j] * beta[j] for j in 1:k)) for i in 1:size(xreg, 1)]
        (alpha, eta) = ho_check_par(alpha, eta, gp, p, lams)
        c = ho_clamp_rates(ho_rates(alpha, p))
        rows = init === nothing ? ((p + 1):size_) : (1:size(xreg, 1))   # row of the position p + j is rows[j]
        steps = size_ - p
        lam1 = init === nothing ? lams[1:p] : nothing
        ho_check_sim_mean(p, alpha, eta, lams[rows][1:steps],
            init === nothing ? lam1 ./ (1 - eta) : start)
        UR = rand(rng, nb, size_)
        UZ = rand(rng, nb, size_)
        U0 = rand(rng, nb, p)
        if init === nothing
            for j in 1:p
                cdf = cumsum(ho_innov(lam1[j], eta, gp, HO_MAX_COUNT))
                for b in 1:nb
                    data[b, j] = ho_sim_invert(cdf, U0[b, j], lam1[j], eta)
                end
            end
            @warn "No burn-in period is specified using the init argument. Hence, the resulting simulated time " *
                  "series might not be stationary. You can add a custom burn-in period by passing it to the init " *
                  "argument. This could be, for example, done by simulating a burn-in period with appropriate " *
                  "covariates using cocoSim and passing the resulting time series to the init argument of a new " *
                  "cocoSim run."
        else
            data[:, 1:p] .= repeat(reshape(start, 1, p), nb)
        end
        lam_of = t -> lams[rows[t - p]]
    end
    gate = HOMemGate(HO_SIM_BUDGET[], HO_WORK_SHARE)   # tables of the workers; cache and tables share the budget
    gcache = Dict{Float64, Vector{Float64}}()   # innovation cdf per distinct rate
    caches = Dict{Vector{Int}, Vector{Float64}}()
    cache_bytes = 0.0
    for t in (p + 1):size_
        lam = lam_of(t)
        if cov
            empty!(caches)   # the law of R depends on lambda_t
            cache_bytes = 0.0
        end
        th = lam .* c
        th[top + 1] = 0
        # distinct histories of this step without a cached law, most expensive first
        hists = Dict{Vector{Int}, Nothing}()
        for b in 1:nb
            h = data[b, (t - p):(t - 1)]
            haskey(caches, h) || (hists[h] = nothing)
        end
        todo = collect(keys(hists))
        if !isempty(todo)
            cost = [prod(float.(h .+ 1)) for h in todo]
            order = sortperm(cost; rev = true)
            res = Vector{Vector{Float64}}(undef, length(todo))
            ho_sim_greedy(i -> (res[i] = ho_sim_rcdf(p, th, eta, gp, todo[i], gate)), order, Int(cores))
            # the step's laws are kept in `caches`; once it exceeds the cap it is emptied after the step
            for i in eachindex(todo)
                caches[todo[i]] = res[i]
                cache_bytes += 8 * length(res[i]) + 64
            end
        end
        zcdf = get!(() -> cumsum(ho_innov(lam, eta, gp, HO_MAX_COUNT)), gcache, lam)
        for b in 1:nb
            cdf = caches[data[b, (t - p):(t - 1)]]
            r = min(searchsortedlast(cdf, UR[b, t]) + 1, length(cdf)) - 1
            data[b, t] = r + ho_sim_invert(zcdf, UZ[b, t], lam, eta)
        end
        if cache_bytes > ho_sim_cache_cap()
            empty!(caches)
            cache_bytes = 0.0
        end
    end
    ho_check_count_limit(data, "simulated")
    out = init === nothing ? data[:, 1:Int(n)] : data[:, (p + 1):(p + Int(n))]
    return nrep === nothing ? vec(out) : out
end

"""
    generic_sim(type, order, par, n; xreg = nothing, init = nothing, link = "log", nrep = nothing,
                rng = Random.default_rng(), cores = Threads.nthreads())

Simulation of the generic order 1-4 model. `par` in the R layout: `[lambda] alpha [eta] [beta]` (lambda only
without covariates; with `xreg` lambda_t = link(xreg_t' beta)). Without covariates and `init` the first
p values are an exact draw from the stationary law, there is no burn-in. With `init` (at least p values, the last
p are used) the output has `n` values after them. With covariates and no `init` the start values are
GP(lambda_t, eta) and a warning is given. Returns a vector (`nrep === nothing`) or an nrep x n matrix.
"""
function generic_sim(args...; kwargs...)
    # a rare history of large counts needs the table of its whole window for one draw: allow it up to 8 GB or
    # 40 percent of the physical memory (the evaluation limit of 2 GB applies otherwise), as cocoSim_ho does
    return ho_with_mem_limit(() -> generic_sim_impl(args...; kwargs...), 8e9)
end

function ho_check_count_limit(x, what::AbstractString)
    mx = maximum(x)
    mx > HO_MAX_COUNT && throw(ArgumentError("coconots: counts above $HO_MAX_COUNT are not supported " *
        "(factorial overflow); $what count = $mx"))
    return nothing
end

"""
    ho_acf_rows(y, nlags)

Sample ACF (lags 1..nlags, as `StatsBase.autocor` without demeaning per lag: sum of centred products over the
sum of squares) of every row of `y`, an nlags x nrow(y) matrix. A constant row gives NaN.
"""
function ho_acf_rows(y::AbstractMatrix{<:Real}, nlags::Integer)
    nb, T = size(y)
    (1 <= nlags < T) || throw(ArgumentError("nlags must be between 1 and ncol(y) - 1"))
    out = Matrix{Float64}(undef, nlags, nb)
    yc = Vector{Float64}(undef, T)
    for r in 1:nb
        mu = sum(y[r, :]) / T
        for t in 1:T
            yc[t] = y[r, t] - mu
        end
        den = sum(abs2, yc)
        for k in 1:nlags
            s = 0.0
            for t in 1:(T - k)
                s += yc[t] * yc[t + k]
            end
            out[k, r] = s / den
        end
    end
    return out
end

"""
    generic_boot_acf(type, order, par, data, nlags, nB; xreg = nothing, link = "log", confidence = 0.95,
                     rng, cores)

Parametric bootstrap of the ACF of a fit: `nB` series of length(data) from the model (without covariates from
the stationary start; with covariates from the first p observations and the covariate rows p+1..T), their
ACFs at lags 1..nlags. Returns `(acfs, lower, upper)`: the raw nB x nlags replicate matrix and the
equal-tailed envelope (type 7 quantiles, as matrixStats::rowQuantiles).
"""
function generic_boot_acf(type::AbstractString, order::Integer, par::AbstractVector{<:Real},
        data::AbstractVector{<:Integer}, nlags::Integer, nB::Integer;
        xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing, link::AbstractString = "log",
        confidence::Real = 0.95, rng::Random.AbstractRNG = Random.default_rng(),
        cores::Integer = Threads.nthreads())
    p, T = Int(order), length(data)
    0 < confidence < 1 || throw(ArgumentError("Option confidence must be a real number between 0 and 1"))
    y = if xreg === nothing
        generic_sim(type, p, par, T; nrep = nB, rng = rng, cores = cores)
    else
        head = Int.(data[1:p])
        hcat(repeat(reshape(head, 1, p), nB),
            generic_sim(type, p, par, T - p; xreg = xreg[(p + 1):T, :], init = head, link = link, nrep = nB,
                rng = rng, cores = cores))
    end
    ac = ho_acf_rows(y, nlags)
    a = (1 - confidence) / 2
    # matrixStats::rowQuantiles(na.rm = FALSE): a lag with a NaN replicate (constant series) gets NaN bounds
    nanq(v, q) = any(isnan, v) ? NaN : quantile(v, q)
    lower = [nanq(@view(ac[k, :]), a) for k in 1:nlags]
    upper = [nanq(@view(ac[k, :]), 1 - a) for k in 1:nlags]
    return (acfs = permutedims(ac), lower = lower, upper = upper)
end
