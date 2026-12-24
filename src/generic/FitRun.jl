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
    catch err
        ho_interrupted(err) && rethrow()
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
    ho_start(y, p, gp, X, link, b_beta; shrink = 1, persistent = false, top = false, centre = false)

Moment-based starting values (natural parameters, layout of the par of the R fit): eta and the marginal mean from the sample
mean and variance, the coefficients of the single-lag sets from the sample autocorrelations at lags 1..p, 0.01 on
all other sets (rescaled and halved until the derived rates are positive), and for covariates the GLM-based beta
(rescaled to the innovation rate). top: 0.3 on the largest lag set, eta 0.2; persistent: mass on the single-lag
sets, sum(alpha) = 0.98 (reduced until the rates are positive); centre: all fractions u_T = 1/2.
"""
function ho_start(y::AbstractVector{<:Real}, p::Int, gp::Bool, X::Union{Nothing, Matrix{Float64}},
        link::AbstractString, b_beta::Real; shrink::Real = 1.0, persistent::Bool = false, top::Bool = false,
        centre::Bool = false)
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
    elseif centre
        alpha = ho_box_to_nat(fill(0.5, length(ls)), p, false, true)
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

struct HORun                  # end of the Newton method; value: that of the natural parameters also for a run in xi
    par::Vector{Float64}
    status::Symbol
    active::Vector{Int}
    value::Float64
    xi::Bool
    con::HOCon
end

struct HOEstimate             # a run as an estimate: admissible natural parameters pars with their derivatives fit
    pars::Vector{Float64}
    fit::HOEval
    status::Symbol
    act::Vector{Int}
    con::HOCon
    xi::Bool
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

# evaluation at which a fit can go on: all finite and not below 0 by more than rounding (a probability above 1)
function ho_usable(r)
    return r !== nothing && isfinite(r.value) && r.value > -1e-8 && (r.gradient === nothing || all(isfinite, r.gradient)) &&
           (r.hessian === nothing || all(isfinite, r.hessian))
end

# value for the line searches, Inf if not usable (a failed evaluation counts as Inf)
function ho_try_value(ctx::HOFitCtx, q, kind::Symbol)
    # orders 3 and 4: the derivatives cost little more, are needed next and have to be finite too; else only the value counts,
    # also if the memo has derivatives of the point
    level = ctx.sp.p > 2 && kind !== :box ? 2 : 0
    r = try
        ho_memo_eval(ctx, q, kind, level)
    catch err
        ho_caught(err)
        return Inf
    end
    return ho_usable(level == 0 ? HOEval(r.value, nothing, nothing) : r) ? r.value : Inf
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
        catch err
            ho_caught(err)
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
    catch err
        ho_caught(err)
        nothing
    end
    res === nothing && return orig
    p = Vector{Float64}(res[2])
    (all(isfinite, p) && feasible(p)) || return orig
    v = fval(p)
    return isfinite(v) && v < val0 ? (p, v) : orig
end

# one Newton run in the natural parameters or in xi (nothing: failed or no finite value)
function ho_run(ctx::HOFitCtx, cn::HOCon, x0::Vector{Float64}, xi::Bool; maxit::Int = (!xi && ctx.use_xi) ? 15 : 40)
    kind = xi ? :mean : :nat
    r = try
        ho_newton(par -> ho_memo_eval(ctx, par, kind, 2), par -> ho_try_value(ctx, par, kind), x0, cn.A, cn.b;
            maxit = maxit, project0 = ctx.cost > 5000)
    catch err
        ho_caught(err)
        nothing
    end
    r === nothing && return nothing
    # relu: xi scale x_t' beta, not the floor 1e-10 of lambda_t: with a lambda_t at it the likelihood is another one, and
    # the run is finished in the natural parameters
    X = ctx.sp.X
    if xi && X !== nothing && ctx.sp.link == "relu" && any(<=(0), X[(ctx.sp.p + 1):end, :] * r.par[ctx.ib])
        return ho_run(ctx, cn, ho_xi_to_nat(ctx, r.par), false; maxit = 40)
    end
    v = ho_try_value(ctx, xi ? ho_xi_to_nat(ctx, r.par) : r.par, :nat)
    return isfinite(v) ? HORun(r.par, r.status, r.active, v, xi, cn) : nothing
end

# The better of two runs (nothing: failed): the one with the lower value, a certified one if the values agree to the
# accuracy of the certificate (Newton decrement 1e-6)
ho_run_value(a::HORun) = a.value
ho_run_value(a::HOEstimate) = a.fit.value
function ho_pick(a, b)
    (a === nothing || b === nothing) && return a === nothing ? b : a
    va, vb = ho_run_value(a), ho_run_value(b)
    tol = max(1e-6, 1e-8 * abs(vb))
    return vb < va - tol || (b.status == :ok && a.status != :ok && vb <= va + tol) ? b : a
end

# a step towards the coefficients at the centre of the box, an interior point: it raises every rate that is 0 or negative
function ho_inwards(ctx::HOFitCtx, x::Vector{Float64}, e::Float64)
    sp = ctx.sp
    centre = ho_box_to_nat(fill(0.5, length(x)), sp.p, sp.gp, sp.X !== nothing)[ctx.ia]
    x = copy(x)
    x[ctx.ia] .+= e .* (centre .- x[ctx.ia])
    return x
end

"""
    ho_estimate(ctx, nt)

The end of a run as an estimate, an exactly admissible point in the natural parameters with its derivatives; nothing if the
likelihood cannot be evaluated there. First choice: the end point projected onto the face of the active rows and of the rows
violated there (the active-set steps leave slacks of order 1e-9), with the coefficients at an active single-coordinate bound
exactly on it. Port of finish() of cocoReg_ho.
"""
function ho_estimate(ctx::HOFitCtx, nt::HORun)
    con, ia = nt.con, ctx.ia
    pars = copy(nt.par)
    act = copy(nt.active)
    for _ in 1:5   # (ho_check_par accepts -1e-12: projecting rows with rounding-level slack moves the point by O(1) in the likelihood near the unit root)
        act = unique(vcat(act, findall(<(-1e-12), con.A * pars .+ con.b)))
        isempty(act) && break
        AW = con.A[act, :]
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
    ra = [j for j in axes(con.A, 1) if any(!=(0), con.A[j, ia]) && !(j in ctx.sumrow)]
    low(x) = minimum(con.A[ra, :] * x .+ con.b[ra])
    # rates that are still negative: a step of that order towards an interior point
    inside(x) = low(x) >= -1e-12 ? x : ho_inwards(ctx, x, low(x) / (low(x) - low(ho_inwards(ctx, x, 1.0))))
    # Next to the unit root, and where active rows contradict each other (a vertex with 1 - sum(alpha) = 1e-8), the
    # projection can cost likelihood: then the end point itself, if it is better.
    tol = 1e-6 * max(1, abs(nt.value))
    best = nothing
    for x0 in (inside(bounds(pars, act)), inside(bounds(nt.par, Int[])))
        x = nt.xi ? ho_xi_to_nat(ctx, x0) : x0
        # (cost > 5000: after the projection at the start of the method the one here changes the point by rounding only, and
        # the derivatives of the end point are those of the estimate)
        same = !nt.xi && ctx.cost > 5000 && all(abs.(x .- nt.par) .<= 1e-14 .* max.(1, abs.(nt.par)))
        r = try
            ho_memo_eval(ctx, same ? nt.par : x, :nat, 2)
        catch err
            ho_caught(err)
            nothing
        end
        r !== nothing && ho_lambda_ok(ctx, x) && isfinite(r.value) && r.value > -1e-8 &&
            (best === nothing || r.value < best[2].value) && (best = (x, r))
        best !== nothing && best[2].value <= nt.value + tol && break
    end
    best === nothing && return nothing
    status = nt.status == :ok && best[2].value > nt.value + tol ? :no_decrease : nt.status   # (the certificate is that of another point)
    return HOEstimate(best[1], best[2], status, act, con, nt.xi)
end

"""
    ho_run_from(ctx, q0, newton; maxit, xi_first)

One run from the box coordinates q0: a first stage, then the active-set Newton method (ho_newton) in the natural parameters
and, if that gives no certificate, in the coordinates xi. First stage: Newton's method from the start (ho_sqp), in xi if
available, or L-BFGS-B on the box coordinates. Returns a HOEstimate, or nothing if no point can be evaluated.
"""
function ho_run_from(ctx::HOFitCtx, q0::Vector{Float64}, newton::Bool; maxit::Int = 1000, xi_first::Bool = false)
    sp = ctx.sp
    cov = sp.X !== nothing
    nat_s = ho_box_to_nat(q0, sp.p, sp.gp, cov)
    cn = ho_con_with(ctx, nat_s)
    if newton
        xi_s = ctx.use_xi ? ho_nat_to_xi(ctx, nat_s) : nothing
        nat1 = xi_s === nothing ? ho_sqp(x -> ho_memo_eval(ctx, x, :nat, 2), nat_s, cn.A, cn.b) :
               ho_xi_to_nat(ctx, ho_sqp(x -> ho_memo_eval(ctx, x, :mean, 2), xi_s, cn.A, cn.b))
    else
        opt = ho_polish(ctx, q0, ctx.ui, ctx.ci; maxit = maxit)
        if cn.kink
            kr = (cn.nbase + 1):length(cn.b)
            nat1 = ho_box_to_nat(opt[1], sp.p, sp.gp, cov)
            if any((cn.A[kr, :] * nat1 .+ cn.b[kr]) .< 0)
                opt = ho_polish(ctx, q0, vcat(ctx.ui, cn.A[kr, :]), vcat(ctx.ci, -cn.b[kr]); maxit = maxit)
            end
        end
        nat1 = ho_box_to_nat(opt[1], sp.p, sp.gp, cov)
    end
    # where the likelihood is 0 in the natural parameters (rates that the differences of the coefficients do not resolve next to
    # the unit root): steps towards the centre until it is not
    for e in (1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6)
        isinf(ho_try_value(ctx, nat1, :nat)) && (nat1 = ho_inwards(ctx, nat1, e))
    end
    # The natural parameters are singular at the unit root: start in xi when the first stage ends next to it. A run that ends
    # above its start is not taken.
    nt1 = HORun(nat1, :no_decrease, Int[], ho_try_value(ctx, nat1, :nat), false, cn)
    xi1 = ctx.use_xi ? ho_nat_to_xi(ctx, nat1) : nothing
    near = xi1 !== nothing && (xi_first || 1 - sum(nat1[ctx.ia]) < 1e-4)
    nt = ho_pick(near ? ho_run(ctx, cn, xi1::Vector{Float64}, true) : nothing, nt1)
    nt === nt1 && (nt = ho_pick(ho_run(ctx, cn, nat1, false), nt1))
    nt.status != :ok && !near && xi1 !== nothing && (nt = ho_pick(nt, ho_run(ctx, cn, xi1, true)))
    # relu: the rows x_t' beta >= 0 restrict the fit to the region where the link is the identity; if some of
    # them are active, continue without them (the likelihood is continuous at the kink)
    if cn.kink && sp.link == "relu" && any(>(cn.nbase), nt.active)
        n2 = ho_run(ctx, HOCon(ctx.con.A, ctx.con.b, false, length(ctx.con.b)), nt.par, nt.xi; maxit = 40)
        n2 !== nothing && n2.value < nt.value - 1e-8 * abs(nt.value) && (nt = n2)
    end
    return ho_estimate(ctx, nt)
end

# Orders 3 and 4: the Newton stage takes far fewer steps than L-BFGS-B, but works on the coefficients, which are singular
# where several component rates are 0 (series that hardly vary). Without a certificate the run is repeated with L-BFGS-B on
# the box coordinates, which are regular there (an extra run only if it ends below gate, the value so far).
function ho_fit_from(ctx::HOFitCtx, q0::Vector{Float64}; maxit::Int = 1000, gate::Float64 = Inf, xi_first::Bool = false)
    run(newton) = try
        ho_run_from(ctx, q0, newton; maxit = maxit, xi_first = xi_first)
    catch err
        ho_caught(err)
        nothing
    end
    ctx.sp.p <= 2 && return run(false)
    nt = run(true)
    if nt === nothing
        isfinite(gate) && return nothing
    elseif nt.status == :ok || (isfinite(gate) && !(nt.fit.value < gate))
        return nt
    end
    return ho_pick(nt, run(false))
end

# (restarts continue in xi at once: they follow a failed or doubtful first run)
function ho_run_start(ctx::HOFitCtx, nat1::Union{Nothing, Vector{Float64}}; maxit::Int = 1000, gate::Float64 = Inf)
    (nat1 === nothing || !ho_lambda_ok(ctx, nat1)) && return nothing
    sp = ctx.sp
    try
        q1 = ho_nat_to_box(nat1, sp.p, sp.gp, sp.X !== nothing)
        isfinite(ho_try_value(ctx, q1, :box)) || return nothing
        return ho_fit_from(ctx, q1; maxit = maxit, gate = gate, xi_first = true)
    catch err
        ho_caught(err)
        return nothing
    end
end

function ho_start_or_nothing(args...; kwargs...)
    try
        return ho_start(args...; kwargs...)
    catch err
        ho_caught(err)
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
    # 1 - sum(alpha) >= 1e-8 and lambda >= 1e-8, as in the box coordinates (the likelihood is singular or not defined at 0)
    con.b[sumrow] .= 1 - 1e-8
    con.b[murow] .= -1e-8
    cost = mean(reduce((a, b) -> a .* b, [Float64.(y[(1 + j):(length(y) - p + j)] .+ 1) for j in 0:(p - 1)]))
    ctx = HOFitCtx(sp, Dict{Symbol, Vector{HOMemo}}(), ia, ib, one, use_xi, HOCon(con.A, con.b, false, length(con.b)),
        kink_A, kink_b, sumrow, cost, ui, ci)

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
    # further runs from other starting values (only when the tables are small, see R/cocoReg_ho.R): the best result is
    # kept (ho_pick)
    if start === nothing && cost <= 5000
        extra(nt; gate = Inf, maxit = 1000, kw...) =
            ho_pick(nt, ho_run_start(ctx, ho_start_or_nothing(y, p, gp, X, sp.link, b_beta; kw...); maxit = maxit, gate = gate))
        sofar(nt) = nt === nothing ? Inf : nt.fit.value
        persistent(nt) = p > 2 || (nt !== nothing && sum(nt.pars[ia]) >= 0.75)
        if persistent(nt) || nt === nothing || nt.status != :ok || any(<=(1e-8), nt.pars[ia])
            nt = extra(nt; centre = true, gate = sofar(nt))
        end
        for shrink in (0.5, 0.1)
            (nt === nothing || nt.status != :ok) && (nt = extra(nt; shrink = shrink))
        end
        persistent(nt) && (nt = extra(nt; persistent = true, maxit = 200, gate = sofar(nt)))
        p == 2 && nt !== nothing && nt.pars[ia[nU]] <= 1e-8 && (nt = extra(nt; top = true))
    end
    nt === nothing && throw(ErrorException("No run of the fit ended at a finite likelihood" * (cov ?
        " and innovation rates lambda_t = link(x_t' beta) that are positive at every t; the model may not be " *
        "estimable with these covariates and link function" : "")))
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
function ho_finish(ctx::HOFitCtx, nt::HOEstimate, names::Vector{String}, type::String, p::Int, link::AbstractString,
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
    pars, fit_nat, act = nt.pars, nt.fit, nt.act
    fit_xi = nothing
    xi = nt.xi ? ho_nat_to_xi(ctx, pars) : nothing
    if xi !== nothing
        fit_xi = try
            ho_memo_eval(ctx, xi, :mean, 2)
        catch err
            ho_caught(err)
            nothing
        end
        ho_usable(fit_xi) || (fit_xi = nothing)
    end
    # the estimate lies in the admissible set that every consumer checks
    oo = cov ? 0 : 1
    ho_check_par(pars[oo .+ (1:nU)], gp ? pars[oo + nU + 1] : 0.0, gp, p, cov ? nothing : pars[1])

    hes = fit_nat.hessian::Matrix{Float64}
    AWf = con.A[act, :]
    if fit_xi === nothing || xi === nothing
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
