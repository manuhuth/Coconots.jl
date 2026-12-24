# Start values, constraints and the driver of the generic fit (port of coco_ho_start, coco_ho_constraints and
# cocoReg_ho of R/cocoReg_ho.R).

# ---------------------------------------------------------------------------------------------------------
# start values

# sample autocorrelations at lags 1..nlags (as stats::acf)
function fit_acf(y::AbstractVector{<:Real}, nlags::Int)
    m = mean(y)
    d = y .- m
    c0 = sum(abs2, d)
    return [sum(d[1:(end - k)] .* d[(1 + k):end]) / c0 for k in 1:nlags]
end

# Poisson GLM with log link and offset by iteratively reweighted least squares (as stats::glm.fit)
function fit_poisson_glm(X::AbstractMatrix{Float64}, y::AbstractVector{<:Real}, offset::AbstractVector{Float64})
    dev(mu) = 2 * sum(yi == 0 ? mi : yi * log(yi / mi) - (yi - mi) for (yi, mi) in zip(y, mu))
    mu = y .+ 0.1
    eta = log.(mu)
    devold = dev(mu)
    coef = zeros(size(X, 2))
    for _ in 1:25
        z = (eta .- offset) .+ (y .- mu) ./ mu
        w = sqrt.(mu)
        coef = (w .* X) \ (w .* z)
        eta = X * coef .+ offset
        mu = exp.(eta)
        d = dev(mu)
        abs(d - devold) / (abs(d) + 0.1) < 1e-8 && break
        devold = d
    end
    return coef
end

# start values of the regression coefficients (covariateStartingValues of cocoReg_cov.R)
function fit_covariate_start(y, X::Matrix{Float64}, link::AbstractString, scale::Real, fallback::Vector{Float64},
        b_beta::Real)
    (isfinite(scale) && scale > 0 && scale <= 1) || return fallback
    beta = try
        if link in ("identity", "relu")
            scale .* (X \ Float64.(y))
        else
            beta_log = fit_poisson_glm(X, y, fill(-log(scale), length(y)))
            if link == "log"
                beta_log
            else
                lambda = exp.(X * beta_log)
                X \ (lambda .+ log.(-expm1.(-lambda)))
            end
        end
    catch
        nothing
    end
    (beta === nothing || length(beta) != length(fallback) || !all(isfinite, beta) || any(<=(b_beta), beta)) &&
        return fallback
    lin = X * beta
    if !all(isfinite, lin) || (link in ("identity", "relu") && any(<=(0), lin)) ||
       (link == "log" && any(<=(0), exp.(lin)))
        return fallback
    end
    return Vector{Float64}(beta)
end

"""
    ho_start(y, p, gp, X, link, b_beta; shrink = 1, persistent = false, top = false)

Moment-based starting values (natural parameters, layout of the par of the R fit): eta and the marginal mean from the sample
mean and variance, the coefficients of the single-lag sets from the sample autocorrelations at lags 1..p, 0.01 on
all other sets (rescaled and halved until the derived rates are positive), and for covariates the GLM-based beta
(rescaled to the innovation rate). top: 0.3 on the largest lag set, eta 0.2; persistent: mass on the single-lag
sets, sum(alpha) = 0.98 (reduced until the rates are positive).
"""
function ho_start(y::AbstractVector{<:Real}, p::Int, gp::Bool, X::Union{Nothing, Matrix{Float64}},
        link::AbstractString, b_beta::Real; shrink::Real = 1.0, persistent::Bool = false, top::Bool = false)
    ybar = mean(y)
    v = var(y)
    eta = 0.0
    if gp
        eta = 1 - sqrt(ybar / v)
        eta = isfinite(eta) ? min(max(eta, 0.01), 0.9) : 0.01
    end
    rho = fit_acf(y, p)
    rho[.!isfinite.(rho)] .= 0.0
    ls = ho_lagsets(p)
    alpha = fill(0.01, length(ls))
    single = [findfirst(==(1 << (l - 1)), ls) for l in 1:p]
    alpha[single] = clamp.(rho, 0.02, 0.8)
    rates_ok(a, scale = 1.0) = all(>(1e-8), ho_rates(a, p)[2:end] .* scale)
    if top
        imax = argmax(ls)
        alpha = fill(0.01, length(ls))
        alpha[imax] = 0.3
        gp && (eta = 0.2)
        for _ in 1:40
            rates_ok(alpha) && break
            alpha[imax] /= 2
        end
    elseif persistent
        alpha = fill(0.001, length(ls))
        alpha[single] .= 1.0
        alpha ./= sum(alpha)
        tot = 0.98
        for _ in 1:60
            rates_ok(alpha .* tot, 1 - tot) && break
            tot *= 0.9
        end
        alpha .*= tot
    else
        sum(alpha) > 0.9 && (alpha .*= 0.9 / sum(alpha))
        alpha .*= shrink
        for _ in 1:40
            rates_ok(alpha) && break
            alpha .*= 0.5
        end
    end
    if X === nothing
        return vcat(max(mean(y) * (1 - eta) * (1 - sum(alpha)), 1e-3), alpha, gp ? [eta] : Float64[])
    end
    fallback = if link == "log"
        fit_poisson_glm(X, y, zeros(length(y)))
    else
        b = X \ Float64.(y)
        b[b .<= 0] .= 1e-5
        b
    end
    beta = fit_covariate_start(y, X, link, (1 - sum(alpha)) * (1 - eta), fallback, b_beta)
    return vcat(alpha, gp ? [eta] : Float64[], beta)
end

# ---------------------------------------------------------------------------------------------------------
# admissible set

"""
    ho_constraints(p, gp, cov, k = 0)

Admissible set in the natural parameters as linear constraints A * par + b >= 0 (named tuple A, b): the unit
rates times 1 - sum(alpha) (affine in alpha), lambda >= 0 (no covariates), 0 <= eta <= 1 (GP). Zero and duplicate
rows are dropped.
"""
function ho_constraints(p::Int, gp::Bool, cov::Bool, k::Int = 0)
    nU = (1 << p) - 1
    n_par = (cov ? 0 : 1) + nU + gp + k
    o = cov ? 0 : 1
    ar(alpha) = (ho_rates(alpha, p) .* (1 - sum(alpha)))[2:end]
    a0 = ar(zeros(nU))
    A = zeros(length(a0), n_par)
    for i in 1:nU
        A[:, o + i] = 2 .* (ar(0.5 .* (1:nU .== i)) .- a0)
    end
    b = copy(a0)
    e(j, s = 1.0) = (r = zeros(n_par); r[j] = s; r)
    if !cov
        A = vcat(A, e(1)')
        push!(b, 0.0)
    end
    if gp
        A = vcat(A, e(o + nU + 1)', e(o + nU + 1, -1.0)')
        append!(b, [0.0, 1.0])
    end
    seen = Set{Vector{Float64}}()
    keep = Int[]
    for i in axes(A, 1)
        any(!=(0), A[i, :]) || continue
        key = round.(vcat(A[i, :], b[i]); digits = 12) .+ 0.0
        key in seen && continue
        push!(seen, key)
        push!(keep, i)
    end
    return (A = A[keep, :], b = b[keep])
end

# ---------------------------------------------------------------------------------------------------------
# the fit

struct HOCon
    A::Matrix{Float64}
    b::Vector{Float64}
    kink::Bool
    nbase::Int
end

struct HORun
    par::Vector{Float64}
    derivs::Union{Nothing, HOEval}
    status::Symbol
    active::Vector{Int}
    value::Float64
    xi::Bool
    con::HOCon
end

struct HOMemo
    q::Vector{Float64}
    level::Int
    r::HOEval
end

mutable struct HOFitCtx
    sp::HOFitSpec
    memo::Dict{Symbol, Vector{HOMemo}}
    ia::Vector{Int}
    ib::Vector{Int}
    one::Union{Nothing, Vector{Float64}}   # X * one = 1 (log link, orders 3 and 4)
    use_xi::Bool
    con::HOCon
    kink_A::Matrix{Float64}   # rows x_t' beta >= 1e-9 (identity, relu link), no rows otherwise
    kink_b::Vector{Float64}
    sumrow::Vector{Int}
    murow::Vector{Int}
    cost::Float64
    ui::Matrix{Float64}
    ci::Vector{Float64}
end

# evaluation with a memo of the last four points per coordinate system: a request at a point already evaluated
# with at least the derivatives asked for is answered from it
function ho_memo_eval(ctx::HOFitCtx, q::AbstractVector{<:Real}, kind::Symbol, level::Int)
    qq = Vector{Float64}(q)
    entries = get!(ctx.memo, kind, HOMemo[])
    for m in entries
        m.level >= level && m.q == qq && return m.r
    end
    r = ho_fit_eval(ctx.sp, qq, kind, level)
    pushfirst!(entries, HOMemo(qq, level, r))
    length(entries) > 4 && resize!(entries, 4)
    return r
end

function ho_try_value(ctx::HOFitCtx, q, kind::Symbol)   # value or Inf (a failed evaluation counts as Inf)
    v = try   # (orders 3 and 4: the derivatives cost little more and are needed next)
        ho_memo_eval(ctx, q, kind, ctx.sp.p > 2 && kind !== :box ? 2 : 0).value
    catch
        HO_FIT_RETHROW[] && rethrow()
        NaN
    end
    return isfinite(v) ? v : Inf
end

# coordinates xi of the unit root: the stationary mean lambda / (1 - sum(alpha)) in place of lambda (no covariates),
# beta / (1 - sum(alpha)) in place of beta (identity and relu link), beta - log(1 - sum(alpha)) one (log link)
function ho_nat_to_xi(ctx::HOFitCtx, nat::AbstractVector{Float64})
    d = 1 - sum(nat[ctx.ia])
    d > 0 || return nothing
    x = copy(nat)
    x[ctx.ib] = ctx.one === nothing ? x[ctx.ib] ./ d : x[ctx.ib] .- log(d) .* ctx.one
    ctx.sp.X === nothing && !(x[1] < 1e6 * max(1, mean(ctx.sp.y))) && return nothing
    return x
end

function ho_xi_to_nat(ctx::HOFitCtx, xi::AbstractVector{Float64}; back::Float64 = 1e-8)
    x = copy(xi)
    s = sum(x[ctx.ia])
    if s > 1 - back
        x[ctx.ia] .*= (1 - back) / s
        s = sum(x[ctx.ia])
    end
    x[ctx.ib] = ctx.one === nothing ? x[ctx.ib] .* (1 - s) : x[ctx.ib] .+ log(1 - s) .* ctx.one
    return x
end

function ho_lambda_ok(ctx::HOFitCtx, par::AbstractVector{Float64})
    X = ctx.sp.X
    X === nothing && return true
    lt = ho_link(ctx.sp.link).(X * par[(end - ctx.sp.k + 1):end])
    return all(l -> isfinite(l) && l > 0, lt)
end

# constraint rows of a run started at nat: the base rows and the rows x_t' beta >= 1e-9 (identity, relu link) that
# the start satisfies
function ho_con_with(ctx::HOFitCtx, nat::AbstractVector{Float64})
    kp = (ctx.kink_A * nat .+ ctx.kink_b) .>= 0
    return HOCon(vcat(ctx.con.A, ctx.kink_A[kp, :]), vcat(ctx.con.b, ctx.kink_b[kp]), any(kp), length(ctx.con.b))
end

"""
    ho_polish(ctx, q0, ui, ci; margin, lmm, maxit)

L-BFGS-B (LBFGSB.jl, memory lmm, optim's stopping rules factr = 1e5, pgtol = 0) on the box coordinates from q0.
Rows of ui with one nonzero entry are simple bounds (moved inward by margin), all rows ui q - ci >= 0 are
enforced by a constant penalty outside. The result is kept only if feasible and below the value at q0
(port of coco_polish_fit). Returns (par, value).
"""
function ho_polish(ctx::HOFitCtx, q0::Vector{Float64}, ui::Matrix{Float64}, ci::Vector{Float64};
        margin::Float64 = 1e-8, lmm::Int = HO_LMM, maxit::Int = 1000)
    n = length(q0)
    fval(q) = ho_try_value(ctx, q, :box)
    orig = (q0, ho_memo_eval(ctx, q0, :box, 0).value)
    val0 = fval(q0)
    isfinite(val0) || return orig
    lower = fill(-Inf, n)
    upper = fill(Inf, n)
    for j in axes(ui, 1)
        nz = findall(!=(0), ui[j, :])
        length(nz) == 1 || continue
        i = nz[1]
        bound = ci[j] / ui[j, i]
        if ui[j, i] > 0
            lower[i] = max(lower[i], bound + margin)
        else
            upper[i] = min(upper[i], bound - margin)
        end
    end
    any(lower .> upper) && return orig
    feasible(q) = all(>=(0), ui * q .- ci)
    penalty = abs(val0) * 1e3 + 1e6
    function fg(x)
        q = copy(x)
        g = zeros(n)
        feasible(q) || return (penalty, g)
        r = try
            ho_memo_eval(ctx, q, :box, 1)
        catch
            HO_FIT_RETHROW[] && rethrow()
            nothing
        end
        (r === nothing || !isfinite(r.value)) && return (penalty, g)
        gr = r.gradient
        gr !== nothing && all(isfinite, gr) && (g .= gr)
        return (r.value, g)
    end
    start = clamp.(q0, lower, upper)
    feasible(start) || return orig
    res = try
        # the Fortran code writes "ascent direction in projection" to unit 6 whatever iprint is: silence fd 1
        redirect_stdout(devnull) do
            lbfgsb(fg, start; m = lmm, lb = lower, ub = upper, factr = 1e5, pgtol = 0.0, maxiter = maxit,
                maxfun = typemax(Int32), iprint = -1)
        end
    catch
        HO_FIT_RETHROW[] && rethrow()
        nothing
    end
    res === nothing && return orig
    p = Vector{Float64}(res[2])
    (all(isfinite, p) && feasible(p)) || return orig
    v = fval(p)
    return isfinite(v) && v < val0 ? (p, v) : orig
end

# the constraints in xi: with the margins 1 - sum(alpha) >= 1e-8 and mu >= 1e-8
ho_b_xi(ctx::HOFitCtx, b::Vector{Float64}) = [i in ctx.sumrow || i in ctx.murow ? b[i] - 1e-8 : b[i] for i in eachindex(b)]

# one Newton run in the natural parameters or in xi
function ho_run(ctx::HOFitCtx, cn::HOCon, x0::Vector{Float64}, xi::Bool; maxit::Int = (!xi && ctx.use_xi) ? 15 : 40)
    cn2 = HOCon(cn.A, xi ? ho_b_xi(ctx, cn.b) : cn.b, cn.kink, cn.nbase)
    kind = xi ? :mean : :nat
    fh = par -> ho_memo_eval(ctx, par, kind, 2)
    fv = par -> ho_try_value(ctx, par, kind)
    r = try
        ho_newton(fh, fv, x0, cn2.A, cn2.b; maxit = maxit, project0 = ctx.cost > 5000)
    catch
        HO_FIT_RETHROW[] && rethrow()
        nothing
    end
    r === nothing && return nothing
    # relu: xi scale x_t' beta, not the floor 1e-10 of lambda_t: with a lambda_t at it the likelihood is another one, and
    # the run is finished in the natural parameters
    X = ctx.sp.X
    if xi && X !== nothing && ctx.sp.link == "relu" && any(<=(0), X[(ctx.sp.p + 1):end, :] * r.par[ctx.ib])
        return ho_run(ctx, cn, ho_xi_to_nat(ctx, r.par), false; maxit = 40)
    end
    return HORun(r.par, r.derivs, r.status, r.active, fv(r.par), xi, cn2)
end

function ho_xi_valid(ctx::HOFitCtx, nx::Union{Nothing, HORun})
    nx === nothing && return false
    return isfinite(nx.value) && (!nx.xi || isfinite(ho_try_value(ctx, ho_xi_to_nat(ctx, nx.par), :nat)))
end

# one run: a first stage, then the active-set Newton method (ho_newton) in the natural parameters and, if that gives no
# certificate, in the coordinates xi. First stage at orders 1 and 2: L-BFGS-B on the box coordinates; at orders 3 and 4,
# where one table gives value, gradient and Hessian: Newton's method from the start (ho_sqp), in xi if available, which
# takes fewer steps and misses fewer maxima than in the natural parameters. nothing if the first stage does not end
# below gate.
function ho_fit_from(ctx::HOFitCtx, q0::Vector{Float64}; maxit::Int = 1000, gate::Float64 = Inf,
        xi_first::Bool = false)
    sp = ctx.sp
    cov = sp.X !== nothing
    nat_s = ho_box_to_nat(q0, sp.p, sp.gp, cov)
    cn = ho_con_with(ctx, nat_s)
    if sp.p > 2
        xi_s = ctx.use_xi ? ho_nat_to_xi(ctx, nat_s) : nothing
        nat1 = xi_s === nothing ? ho_sqp(x -> ho_memo_eval(ctx, x, :nat, 2), nat_s, cn.A, cn.b) :
               ho_xi_to_nat(ctx, ho_sqp(x -> ho_memo_eval(ctx, x, :mean, 2), xi_s, cn.A, ho_b_xi(ctx, cn.b)))
        ho_try_value(ctx, nat1, :nat) < gate || return nothing
    else
        opt = ho_polish(ctx, q0, ctx.ui, ctx.ci; maxit = maxit)
        if cn.kink
            kr = (cn.nbase + 1):length(cn.b)
            nat1 = ho_box_to_nat(opt[1], sp.p, sp.gp, cov)
            if any((cn.A[kr, :] * nat1 .+ cn.b[kr]) .< 0)
                opt = ho_polish(ctx, q0, vcat(ctx.ui, cn.A[kr, :]), vcat(ctx.ci, -cn.b[kr]); maxit = maxit)
            end
        end
        opt[2] < gate || return nothing
        nat1 = ho_box_to_nat(opt[1], sp.p, sp.gp, cov)
    end
    xi1 = ctx.use_xi ? ho_nat_to_xi(ctx, nat1) : nothing
    near = xi1 !== nothing && (xi_first || 1 - sum(nat1[ctx.ia]) < 1e-4)
    nt = ho_run(ctx, cn, xi1 !== nothing && near ? xi1 : nat1, near)
    if near && !ho_xi_valid(ctx, nt)
        near = false
        nt = ho_run(ctx, cn, nat1, false)
    end
    if nt === nothing
        nt = HORun(nat1, nothing, :no_decrease, Int[], ho_try_value(ctx, nat1, :nat), false, cn)
    end
    if nt.status != :ok && !near && xi1 !== nothing
        nx = ho_run(ctx, cn, xi1, true)
        if ho_xi_valid(ctx, nx) && (nx.value < nt.value - 1e-10 * abs(nt.value) ||
            (nx.status == :ok && nx.value <= nt.value + 1e-8 * abs(nt.value)))
            nt = nx
        end
    end
    # relu: the rows x_t' beta >= 0 restrict the fit to the region where the link is the identity; if some of
    # them are active, continue without them (the likelihood is continuous at the kink)
    if cn.kink && sp.link == "relu" && !isempty(nt.active) && any(>(cn.nbase), nt.active)
        n2 = ho_run(ctx, HOCon(ctx.con.A, ctx.con.b, false, length(ctx.con.b)), nt.par, nt.xi; maxit = 40)
        if n2 !== nothing && isfinite(n2.value) && n2.value < nt.value - 1e-8 * abs(nt.value)
            nt = n2
        end
    end
    return nt
end

ho_better(a::HORun, b::HORun) = (tol = 1e-8 * abs(b.value);
    a.value < b.value - tol || (a.status == :ok && b.status != :ok && a.value <= b.value + tol))

# (restarts continue in xi at once: they follow a failed or doubtful first run)
function ho_run_start(ctx::HOFitCtx, nat1::Union{Nothing, Vector{Float64}}; maxit::Int = 1000, gate::Float64 = Inf)
    (nat1 === nothing || !ho_lambda_ok(ctx, nat1)) && return nothing
    sp = ctx.sp
    q1 = try
        ho_nat_to_box(nat1, sp.p, sp.gp, sp.X !== nothing)
    catch
        HO_FIT_RETHROW[] && rethrow()
        return nothing
    end
    isfinite(ho_try_value(ctx, q1, :box)) || return nothing
    nt1 = try
        ho_fit_from(ctx, q1; maxit = maxit, gate = gate, xi_first = true)
    catch
        HO_FIT_RETHROW[] && rethrow()
        nothing
    end
    return nt1 === nothing || !isfinite(nt1.value) ? nothing : nt1
end

function ho_start_or_nothing(args...; kwargs...)
    try
        return ho_start(args...; kwargs...)
    catch
        HO_FIT_RETHROW[] && rethrow()
        return nothing
    end
end

"""
    HOFit

Result of ho_fit. par is in the layout of R's the par of the R fit (lambda first), loglik is the positive log-likelihood,
se, inv_hessian have NaN (R: NA) for coefficients pinned by active constraints. status is the terminal state of
the Newton method (:ok, :maxit, :not_pd, :singular, :diverged, :no_decrease), active the indices of the active
rows of the constraint matrix constraints.A (constraints.b), warnings the messages that R raises as warnings.
"""
struct HOFit
    par::Vector{Float64}
    names::Vector{String}
    se::Vector{Float64}
    gradient::Vector{Float64}
    hessian::Matrix{Float64}
    inv_hessian::Matrix{Float64}
    loglik::Float64
    status::Symbol
    active::Vector{Int}
    active_rows::Matrix{Float64}
    pinned::BitVector
    constraints::NamedTuple{(:A, :b), Tuple{Matrix{Float64}, Vector{Float64}}}
    xi::Bool
    warnings::Vector{String}
    type::String
    order::Int
    link::String
    seconds::Float64
end

const HO_STATUS_TEXT = Dict(
    :maxit => "iteration limit of the Newton method reached",
    :not_pd => "reduced Hessian not positive definite",
    :singular => "stationary point with a singular reduced Hessian: the likelihood is flat in some direction, " *
                 "the parameters are not identified by the series",
    :diverged => "the gradient grows without bound along the iterates: the likelihood has no maximum in the " *
                 "interior of the parameter set for this series",
    :no_decrease => "no decrease of the likelihood along the step")

function ho_fit_impl(type::AbstractString, order::Integer, data::AbstractVector{<:Real};
        xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing, start::Union{Nothing, AbstractVector{<:Real}} = nothing,
        b_beta::Real = -10.0, link::AbstractString = "log", threads::Int = Threads.nthreads())
    t_start = time()
    type in ("Poisson", "GP") || throw(ArgumentError("Option 'type' must be either Poisson or GP"))
    1 <= order <= 4 || throw(ArgumentError("order must be between 1 and 4"))
    (all(isfinite, data) && all(>=(0), data) && all(x -> x == round(x), data)) ||
        throw(ArgumentError("The data must be nonnegative integer counts without missing values"))
    y = Int.(data)
    p = Int(order)
    gp = type == "GP"
    cov = xreg !== nothing
    nU = (1 << p) - 1
    X = cov ? Matrix{Float64}(xreg) : nothing
    if cov
        size(X, 1) == length(y) || throw(ArgumentError("xreg must have one row per observation"))
        link in ("log", "identity", "relu", "softplus") ||
            throw(ArgumentError("Choose either identity, log, relu, or softplus as link function."))
    end
    k = cov ? size(X, 2) : 0
    n_par = (cov ? 0 : 1) + nU + gp + k
    prob = HOProblem(y, p)
    sp = HOFitSpec(prob, p, gp, X, String(cov ? link : "log"), y, nU, k, max(threads, 1))
    names = p <= 2 ? ho_par_names_12(p, gp, k) : ho_par_names(p, gp, k)
    ia = (cov ? 0 : 1) .+ collect(1:nU)
    ib = cov ? nU + gp .+ collect(1:k) : [1]
    one = nothing
    if cov && p > 2 && link == "log"
        v = X \ ones(size(X, 1))
        maximum(abs, X * v .- 1) <= 1e-10 && (one = v)
    end
    use_xi = !cov || link in ("identity", "relu") || one !== nothing
    con = ho_constraints(p, gp, cov, k)
    # the box: q >= 0, q <= 1 for u and eta, lambda >= 0, beta free
    lo0 = vcat(cov ? Float64[] : [0.0], zeros(nU), gp ? [0.0] : Float64[], fill(-Inf, k))
    up0 = vcat(cov ? Float64[] : [Inf], ones(nU), gp ? [1.0] : Float64[], fill(Inf, k))
    ui = vcat(Matrix{Float64}(I, n_par, n_par), -Matrix{Float64}(I, n_par, n_par))
    ci = vcat(lo0, -up0)
    fin = isfinite.(ci)
    ui, ci = ui[fin, :], ci[fin]
    kink_A = zeros(0, n_par)
    kink_b = Float64[]
    if cov && link in ("identity", "relu")
        # identity: every t, as ho_lambda_ok at the end; relu: those of the likelihood
        Ak = link == "identity" ? X : X[(p + 1):end, :]
        nr = sqrt.(vec(sum(abs2, Ak; dims = 2)))
        kp = nr .> 0
        Ak = Ak[kp, :] ./ nr[kp]
        bk = fill(-1e-9, size(Ak, 1)) ./ nr[kp]
        key = [round.(Ak[i, :]; digits = 9) .+ 0.0 for i in axes(Ak, 1)]
        ord = sortperm(1:length(key); by = i -> (key[i], bk[i]))
        seen = Set{Vector{Float64}}()
        ordk = Int[]
        for i in ord
            key[i] in seen && continue
            push!(seen, key[i])
            push!(ordk, i)
        end
        kink_A = hcat(zeros(length(ordk), n_par - k), Ak[ordk, :])
        kink_b = bk[ordk]
    end
    sumrow = [i for i in axes(con.A, 1) if con.b[i] == 1 && all(==(-1), con.A[i, ia]) && count(!=(0), con.A[i, :]) == length(ia)]
    murow = cov ? Int[] : [i for i in axes(con.A, 1) if con.A[i, 1] == 1 && count(!=(0), con.A[i, :]) == 1]
    cost = mean(reduce((a, b) -> a .* b, [Float64.(y[(1 + j):(length(y) - p + j)] .+ 1) for j in 0:(p - 1)]))
    ctx = HOFitCtx(sp, Dict{Symbol, Vector{HOMemo}}(), ia, ib, one, use_xi, HOCon(con.A, con.b, false, length(con.b)),
        kink_A, kink_b, sumrow, murow, cost, ui, ci)

    nat0 = if start === nothing
        ho_start(y, p, gp, X, sp.link, b_beta)
    else
        length(start) == n_par || throw(ArgumentError("Number of initial starting values must equal $n_par for " *
            "the $type $p model" * (cov ? " with $k covariates" : "")))
        Vector{Float64}(start)
    end
    q0 = ho_nat_to_box(nat0, p, gp, cov)
    if !ho_lambda_ok(ctx, nat0)
        throw(ErrorException("The innovation rate lambda_t = link(x_t' beta) is not positive at the starting values" *
                             (link == "identity" ? " (with the identity link every row of xreg needs x_t' beta > 0; " *
                                                   "supply start values or rescale xreg)" : "")))
    end
    ho_fit_check_mem(sp)
    isfinite(ho_memo_eval(ctx, q0, :box, 0).value) || throw(ErrorException("The likelihood is not finite at the starting values"))

    nt = ho_fit_from(ctx, q0)
    nt === nothing && throw(ErrorException("The fit did not finish"))
    # further runs from other starting values (only when the tables are small, see R/cocoReg_ho.R): the result with
    # the lowest value is kept (a certified one if the values agree to 1e-8)
    if start === nothing && cost <= 5000
        if nt.status != :ok
            for shrink in (0.5, 0.1)
                nt1 = ho_run_start(ctx, ho_start_or_nothing(y, p, gp, X, sp.link, b_beta; shrink = shrink))
                nt1 !== nothing && ho_better(nt1, nt) && (nt = nt1)
                nt.status == :ok && break
            end
        end
        if p > 2 || sum(nt.par[ia]) >= 0.75
            nt1 = ho_run_start(ctx, ho_start_or_nothing(y, p, gp, X, sp.link, b_beta; persistent = true);
                maxit = 200, gate = nt.value - 1e-6 * abs(nt.value))
            nt1 !== nothing && ho_better(nt1, nt) && (nt = nt1)
        end
        if p == 2 && nt.par[ia[nU]] <= 1e-8
            nt1 = ho_run_start(ctx, ho_start_or_nothing(y, p, gp, X, sp.link, b_beta; top = true))
            nt1 !== nothing && ho_better(nt1, nt) && (nt = nt1)
        end
    end
    return ho_finish(ctx, nt, names, type, p, link, t_start)
end

"""
    ho_fit(type, order, data; xreg = nothing, start = nothing, b_beta = -10, link = "log", threads)

Fit of the generic order-p (Generalized) Poisson model (type "Poisson" or "GP", order 1 to 4) by maximum
likelihood: box-constrained L-BFGS-B (orders 1 and 2) or Newton's method from the start values (orders 3 and 4), then the
active-set Newton method with certificate, standard errors on the active face, extra runs from other starts. Port of
cocoReg_ho of the R package. Returns a HOFit.
"""
function ho_fit(type::AbstractString, order::Integer, data::AbstractVector{<:Real}; kwargs...)
    # tables up to 8 GB or 40 percent of the physical memory for the call (the limit of 2 GB applies otherwise), as
    # cocoReg_ho of the R package; above it the fit stops with the memory error, at once (see ho_fit_check_mem)
    return ho_with_mem_limit(() -> ho_fit_impl(type, order, data; kwargs...), 8e9)
end

# estimate, derivatives, standard errors and warnings from the best run
function ho_finish(ctx::HOFitCtx, nt::HORun, names::Vector{String}, type::String, p::Int, link::AbstractString,
        t_start::Float64)
    sp = ctx.sp
    cov = sp.X !== nothing
    gp, nU, k = sp.gp, sp.nU, sp.k
    ia, ib = ctx.ia, ctx.ib
    con = nt.con
    warns = String[]
    if nt.status != :ok
        push!(warns, "The optimality check (KKT conditions on the active constraints, positive definite reduced " *
                     "Hessian and Newton decrement, in the natural parameters) failed " *
                     "($(HO_STATUS_TEXT[nt.status])); the estimate may not be a local maximum of the likelihood.")
    end
    # exactly admissible estimate: project onto the face of the active rows and of the rows violated at the Newton
    # point, then put coefficients with an active single-coordinate bound exactly on it
    pars = copy(nt.par)
    act = copy(nt.active)
    for _ in 1:5
        act = unique(vcat(act, findall(<(-1e-12), con.A * pars .+ con.b)))
        AW = con.A[act, :]
        isempty(act) && break
        Q1 = fit_face_basis(AW).Q1
        pars = pars .+ fit_move_onto(AW, Q1, -(AW * pars .+ con.b[act]))
    end
    single = [j for j in axes(con.A, 1) if count(!=(0), con.A[j, :]) == 1]
    function bounds(x, act)   # simple bounds exactly (also those violated by rounding only)
        x = copy(x)
        for j in intersect(union(act, findall(<(0), con.A * x .+ con.b)), single)
            i = findfirst(!=(0), con.A[j, :])
            x[i] = -con.b[j] / con.A[j, i]
        end
        return x
    end
    pars = bounds(pars, act)
    # active rows that contradict each other (a vertex next to the unit root, where 1 - sum(alpha) >= 1e-8 counts as
    # active): the projection spreads the contradiction over the component rates; the point of the method is kept then
    ra = [j for j in axes(con.A, 1) if any(!=(0), con.A[j, ia]) && !(j in ctx.sumrow)]
    low(x) = minimum(con.A[ra, :] * x .+ con.b[ra])
    function inside(x)   # (the active-set steps can leave 1e-9: a step of that order towards an interior point)
        low(x) >= -1e-12 && return copy(x)
        mid = copy(x)
        mid[ia] = ho_box_to_nat(fill(0.5, length(x)), p, gp, cov)[ia]
        return x .+ low(x) / (low(x) - low(mid)) .* (mid .- x)
    end
    pars = inside(low(pars) < min(-1e-12, low(nt.par)) ? nt.par : pars)
    sum(pars[ia]) > 1 && (pars[ia] ./= sum(pars[ia]))
    fit_xi = nothing
    xi = Float64[]
    if nt.xi   # back to the natural parameters (sum(alpha) at most 1 - 1e-8 away from the unit root)
        pars = ho_xi_to_nat(ctx, pars)
        fit_nat = try
            ho_memo_eval(ctx, pars, :nat, 2)
        catch
            HO_FIT_RETHROW[] && rethrow()
            nothing
        end
        xi_v = ho_nat_to_xi(ctx, pars)
        if xi_v !== nothing
            xi = xi_v
            fit_xi = try
                ho_memo_eval(ctx, xi, :mean, 2)
            catch
                HO_FIT_RETHROW[] && rethrow()
                nothing
            end
        end
        if fit_nat === nothing || !isfinite(fit_nat.value) || fit_xi === nothing
            throw(ErrorException("The fit at the unit root could not be evaluated in the natural parameters"))
        end
    else
        fit_nat = nt.derivs
        # (the derivatives of the Newton method are those of the estimate if the point is the same; after the
        # projection at the start of the method (cost > 5000) the final projection changes it by rounding only)
        tolpt = ctx.cost > 5000 ? 1e-14 : 0.0
        if fit_nat === nothing || any(abs.(pars .- nt.par) .> tolpt .* max.(1, abs.(nt.par)))
            fit_nat = try
                ho_memo_eval(ctx, pars, :nat, 2)
            catch
                HO_FIT_RETHROW[] && rethrow()
                nothing
            end
            if fit_nat === nothing || !(fit_nat.value <= nt.value + 1e-6 * max(1, abs(nt.value)))
                # next to the unit root the projection can cost likelihood: keep the Newton point if it is better
                newton = inside(bounds(nt.par, Int[]))
                none = fit_nat === nothing || !isfinite(fit_nat.value)
                d = nt.derivs
                if d === nothing || newton != nt.par
                    d = try
                        ho_memo_eval(ctx, newton, :nat, 2)
                    catch
                        (none || HO_FIT_RETHROW[]) && rethrow()
                        nothing
                    end
                end
                if none || (d !== nothing && d.value < fit_nat.value)
                    pars = newton
                    fit_nat = d
                end
            end
        end
    end
    pars[ia] = clamp.(pars[ia], 0, 1)   # (the Newton point kept above can have a coefficient at -1e-15)
    sum(pars[ia]) > 1 && (pars[ia] ./= sum(pars[ia]))
    # the estimate lies in the admissible set that every consumer checks
    oo = cov ? 0 : 1
    ho_check_par(pars[oo .+ (1:nU)], gp ? pars[oo + nU + 1] : 0.0, gp, p, cov ? nothing : pars[1])
    ho_lambda_ok(ctx, pars) || throw(ErrorException("The estimate has an innovation rate lambda_t = " *
        "link(x_t' beta) that is not positive at some t; the model is not estimable with these covariates and " *
        "link function."))

    hes = fit_nat.hessian::Matrix{Float64}
    AWf = con.A[act, :]
    if fit_xi === nothing
        vc = ho_face_vcov(hes, AWf)
    else
        # covariance in the coordinates xi (regular at the unit root), mapped to the natural parameters by the delta
        # method
        vc = ho_face_vcov(fit_xi.hessian::Matrix{Float64}, AWf)
        Jn = Matrix{Float64}(I, length(pars), length(pars))
        d1 = 1 - sum(xi[ia])
        one = ctx.one
        if isempty(intersect(ctx.sumrow, act))   # (else the sum of the coefficients is fixed)
            Jn[ib, ia] .= one === nothing ? -xi[ib] : -one ./ d1
        end
        for i in ib
            Jn[i, i] = one === nothing ? d1 : 1.0
        end
        V0 = copy(vc.vcov)
        keep = .!vc.pinned
        if !any(isnan, V0[keep, keep])
            V0[isnan.(V0)] .= 0
            V0 = Jn * V0 * Jn'
            V0[vc.pinned, :] .= NaN
            V0[:, vc.pinned] .= NaN
            vc = (vcov = (V0 + V0') / 2, pinned = vc.pinned)
        else
            vc = (vcov = fill(NaN, size(V0)), pinned = vc.pinned)
        end
    end
    inv_hes = vc.vcov
    se = [d < 0 ? NaN : sqrt(d) for d in diag(inv_hes)]
    if any(.!isfinite.(se) .& .!vc.pinned)
        push!(warns, "The Hessian at the estimate is not invertible; standard errors are not available.")
    end
    warned = false
    for (i, nm) in zip(oo .+ (1:(nU + gp)), names[oo .+ (1:(nU + gp))])
        if pars[i] < 1e-5 || pars[i] > 1 - 1e-5
            warned = true
            push!(warns, "The estimate of $nm is close to the boundary. " * (isempty(act) ?
                "Standard errors might not be valid." :
                "Standard errors are those of the model restricted to the active boundary face (boundary " *
                "coefficients fixed) and are conditional on it."))
        end
    end
    if !isempty(act) && !warned
        push!(warns, "Constraints on the component rates are active at the estimate. Standard errors are those of " *
                     "the model restricted to the active boundary face and are conditional on it.")
    end
    return HOFit(pars, names, se, copy(fit_nat.gradient::Vector{Float64}), Matrix{Float64}(hes), inv_hes, -fit_nat.value, nt.status,
        act, AWf, vc.pinned, (A = con.A, b = con.b), nt.xi, warns, type, p, String(link), time() - t_start)
end
