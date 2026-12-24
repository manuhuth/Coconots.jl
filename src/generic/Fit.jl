# Generic fit of the order 1-4 models (port of cocoReg_ho.R): L-BFGS-B (LBFGSB.jl) in the box coordinates (orders 1
# and 2) or Newton's method from the start (orders 3 and 4, ho_sqp), active-set Newton method (Newton.jl) in the natural
# parameters or, next to the unit root, in the coordinates xi with the stationary mean, face standard errors, extra
# runs. Internal: the exported cocoReg calls ho_fit. Parameters are in the layout of R's the par of the R fit (lambda first):
#   [lambda (no covariates)] alpha [eta (GP)] [beta (covariates)].
# NaN stands for R's NA (standard errors of coefficients pinned by active constraints).

using DiffResults: DiffResults
using LBFGSB: lbfgsb

# L-BFGS-B memory (optim's default is 5; see R/cocoReg_ho.R)
const HO_LMM = 20
# rethrow the exceptions that the fit otherwise treats as a failed run (for debugging and tests)
const HO_FIT_RETHROW = Ref(false)
# for the catch blocks of the fit, which go on after an error: an interrupt (Ctrl-C) ends the fit
ho_caught(err) = (HO_FIT_RETHROW[] || ho_interrupted(err)) && rethrow()
ho_interrupted(err) = err isa InterruptException || (err isa CompositeException && any(ho_interrupted, err.exceptions)) ||
                      (err isa TaskFailedException && ho_interrupted(err.task.result))

# ---------------------------------------------------------------------------------------------------------
# box coordinates

"""
    ho_rates_flow(u, p)

Unit rates (lambda = 1) by mask from the fractions u_T in (0, 1), T = 1..2^p-1: the solution m of
(I - K(u)) m = e of the flow system, theta_{T+newest} = u_T m_T, theta_T = (1 - u_T) m_T. Differentiable.
"""
function ho_rates_flow(u::AbstractVector{S}, p::Int) where {S <: Real}
    top = 1 << p
    n = top - 1
    A = zeros(S, n, n)
    for i in 1:n
        A[i, i] = one(S)
    end
    for T in 1:n
        a = (T >> 1) | (1 << (p - 1))
        b = T >> 1
        A[a, T] -= u[T]
        b != 0 && (A[b, T] -= 1 - u[T])
    end
    r = zeros(S, n)
    r[1 << (p - 1)] = one(S)
    for k in 1:n   # elimination with partial pivoting (by value)
        piv = k
        best = abs(ho_value(A[k, k]))
        for i in (k + 1):n
            v = abs(ho_value(A[i, k]))
            if v > best
                best = v
                piv = i
            end
        end
        if piv != k
            for j in 1:n
                A[k, j], A[piv, j] = A[piv, j], A[k, j]
            end
            r[k], r[piv] = r[piv], r[k]
        end
        for i in (k + 1):n
            f = A[i, k] / A[k, k]
            for j in k:n
                A[i, j] -= f * A[k, j]
            end
            r[i] -= f * r[k]
        end
    end
    x = zeros(S, n)
    for i in n:-1:1
        s = r[i]
        for j in (i + 1):n
            s -= A[i, j] * x[j]
        end
        x[i] = s / A[i, i]
    end
    c = zeros(S, 2 * top)
    c[top + 1] = one(S)
    for T in 1:n
        c[(T | top) + 1] = u[T] * x[T]
        c[T + 1] = (1 - u[T]) * x[T]
    end
    return c
end

"""
    ho_nat_to_box(nat, p, gp, cov)

Natural parameters (layout of the par of the R fit) to the box coordinates [lambda] u [eta] [beta]; the fractions u_T and eta
are kept 1e-6 inside (0, 1).
"""
function ho_nat_to_box(nat::AbstractVector{<:Real}, p::Int, gp::Bool, cov::Bool)
    nU = (1 << p) - 1
    top = 1 << p
    o = cov ? 0 : 1
    alpha = ho_check_par(Vector{Float64}(nat[(o + 1):(o + nU)]), 0.0, false, p)[1]
    rates = ho_rates(alpha, p)
    u = [rates[T + top + 1] / (rates[T + 1] + rates[T + top + 1]) for T in 1:(top - 1)]
    u = [isfinite(x) ? clamp(x, 1e-6, 1 - 1e-6) : 0.5 for x in u]
    z = cov ? u : vcat(nat[1], u)
    o += nU
    if gp
        z = vcat(z, clamp(nat[o + 1], 1e-6, 1 - 1e-6))
        o += 1
    end
    return vcat(z, nat[(o + 1):end])
end

"""
    ho_box_to_nat(z, p, gp, cov)

Box coordinates to natural parameters.
"""
function ho_box_to_nat(z::AbstractVector{<:Real}, p::Int, gp::Bool, cov::Bool)
    nU = (1 << p) - 1
    top = 1 << p
    o = cov ? 0 : 1
    rates = ho_rates_flow(z[(o + 1):(o + nU)], p)
    mu = sum(rates[(top + 1):(2 * top)])
    alpha = [rates[m + 1] / mu for m in ho_alpha_masks(p)]
    o += nU
    nat = cov ? alpha : vcat(z[1], alpha)
    if gp
        nat = vcat(nat, z[o + 1])
        o += 1
    end
    return vcat(nat, z[(o + 1):end])
end

# ---------------------------------------------------------------------------------------------------------
# likelihood and derivatives (ho_eval behind ho_fit_eval; ForwardDiff of ho_fit_nll is the test reference)

struct HOFitSpec
    prob::HOProblem
    eng::HOEngine   # table structures of the evaluation; one per fit, not shared between concurrent fits
    p::Int
    gp::Bool
    X::Union{Nothing, Matrix{Float64}}
    link::String
    y::Vector{Int}
    nU::Int
    k::Int
    threads::Int
end
HOFitSpec(prob, p, gp, X, link, y, nU, k, threads) = HOFitSpec(prob, HOEngine(prob), p, gp, X, link, y, nU, k, threads)

# greedy work queue: the items in decreasing cost, each worker takes the next one; f(i) writes its own result,
# so the results do not depend on the number of threads
function fit_foreach(f, n::Int, cost::AbstractVector{<:Real}, nworkers::Int)
    nw = min(nworkers, n)
    if nw <= 1
        for i in 1:n
            f(i)
        end
        return nothing
    end
    order = sortperm(cost; rev = true)
    nextitem = Threads.Atomic{Int}(0)
    @sync for _ in 1:nw
        Threads.@spawn while true
            j = Threads.atomic_add!(nextitem, 1) + 1
            j > n && break
            f(order[j])
        end
    end
    return nothing
end

"""
    ho_fit_nll(spec, q, kind)

Negative log-likelihood at q in the coordinates kind: :nat natural parameters, :box box coordinates (the
fractions u_T, lambda, eta), :mean natural coefficients with the stationary mean mu in place of lambda (or beta
divided by 1 - sum(alpha), identity and relu link). Infinite if some lambda_t is not positive. Same value as
ho_negloglik in the natural coordinates, with the per-observation tables of the covariate case computed on
spec.threads threads.
"""
function ho_fit_nll(sp::HOFitSpec, q::AbstractVector{S}, kind::Symbol) where {S <: Real}
    p, nU = sp.p, sp.nU
    top = 1 << p
    cov = sp.X !== nothing
    o = cov ? 0 : 1
    blk = q[(o + 1):(o + nU)]
    c = kind === :box ? ho_rates_flow(blk, p) : ho_rates(blk, p; mean = kind === :mean)
    o += nU
    eta = sp.gp ? q[o + 1] : zero(S)
    sp.gp && (o += 1)
    prob = sp.prob
    K = sp.gp ? max(prob.K, 1) : 1
    w = ho_borel(eta, K, sp.gp)
    nterms = size(prob.win, 1)
    if !cov
        th = q[1] .* c
        val = zero(S)
        if p == 1
            for t in 1:nterms
                val += ho_term1(prob.win[t, 1], prob.win[t, 2], th, w, K)
            end
        else
            P1 = ho_table(th, w, K, Tuple(vec(maximum(prob.win; dims = 1)) .+ 1))
            P0 = ho_table(ho_margin(th, p), w, K, Tuple(vec(maximum(prob.win[:, 1:p]; dims = 1)) .+ 1))
            for t in 1:nterms
                val += log(P1[CartesianIndex(Tuple(prob.win[t, :] .+ 1))]) -
                       log(P0[CartesianIndex(Tuple(prob.win[t, 1:p] .+ 1))])
            end
            val -= nterms * th[top + 1]
        end
        return -val
    end
    lf = ho_link(sp.link)
    beta = q[(o + 1):end]
    X = sp.X
    lts = Vector{S}(undef, nterms)
    for t in 1:nterms
        lt = lf(sum(X[p + t, j] * beta[j] for j in eachindex(beta)))
        (ho_value(lt) > 0 && isfinite(ho_value(lt))) || return S(Inf)
        lts[t] = lt
    end
    terms = Vector{S}(undef, nterms)
    cost = [p == 1 ? Float64(sum(prob.win[t, :]) + 1) : prod(Float64.(prob.win[t, :] .+ 1)) for t in 1:nterms]
    nw = max(1, min(sp.threads, floor(Int, sum(cost) / 1e4)))
    fit_foreach(nterms, cost, nw) do t
        th = lts[t] .* c
        if p == 1
            terms[t] = ho_term1(prob.win[t, 1], prob.win[t, 2], th, w, K)
        else
            P1 = ho_table(th, w, K, Tuple(prob.win[t, :] .+ 1))
            P0 = ho_table(ho_margin(th, p), w, K, Tuple(prob.win[t, 1:p] .+ 1))
            terms[t] = log(P1[end]) - log(P0[end]) - th[top + 1]
        end
    end
    val = zero(S)
    for t in 1:nterms
        val += terms[t]
    end
    return -val
end

struct HONLL
    sp::HOFitSpec
    kind::Symbol
end
(f::HONLL)(q::AbstractVector) = ho_fit_nll(f.sp, q, f.kind)

struct HOEval
    value::Float64
    gradient::Union{Nothing, Vector{Float64}}
    hessian::Union{Nothing, Matrix{Float64}}
end

"""
    ho_fit_eval_fd(spec, q, kind, level)

Reference for ho_fit_eval: value (level 0), value and gradient (1) or value, gradient and Hessian (2) of the negative
log-likelihood (coordinates as in ho_fit_nll) by forward-mode AD of ho_fit_nll. Used by the tests only.
"""
function ho_fit_eval_fd(sp::HOFitSpec, q::AbstractVector{<:Real}, kind::Symbol, level::Int)
    f = HONLL(sp, kind)
    qq = Vector{Float64}(q)
    n = length(qq)
    level == 0 && return HOEval(Float64(f(qq)), nothing, nothing)
    chunk = ForwardDiff.Chunk(min(n, 8))
    if level == 1
        res = DiffResults.GradientResult(qq)
        ForwardDiff.gradient!(res, f, qq, ForwardDiff.GradientConfig(f, qq, chunk))
        v = Float64(DiffResults.value(res))
        g = copy(DiffResults.gradient(res))
        isfinite(v) || fill!(g, 0.0)
        return HOEval(v, g, nothing)
    end
    res = DiffResults.HessianResult(qq)
    ForwardDiff.hessian!(res, f, qq, ForwardDiff.HessianConfig(f, res, qq, chunk))
    v = Float64(DiffResults.value(res))
    g = copy(DiffResults.gradient(res))
    H = Matrix{Float64}(DiffResults.hessian(res))
    H = (H + H') / 2
    isfinite(v) || fill!(g, 0.0)
    return HOEval(v, g, H)
end

"""
    ho_fit_eval(spec, q, kind, level)

Value (level 0), value and gradient (1) or value, gradient and Hessian (2) of the negative log-likelihood as a
HOEval, by ho_eval. In the box coordinates (:box) levels 0 and 1 do not use the coefficients, from which rates near 0 cannot
be recovered; level 2 (tests only) follows by the chain rule through the box-to-natural map. Value infinite: zero gradient.
"""
function ho_fit_eval(sp::HOFitSpec, q::AbstractVector{<:Real}, kind::Symbol, level::Int)
    qq = Vector{Float64}(q)
    cov = sp.X !== nothing
    kw = (xreg = sp.X, link = sp.link, mean = kind === :mean, nthreads = sp.threads)
    grad = level == 0 ? :none : level == 1 ? :gradient : :hessian
    if kind !== :box || level < 2
        r = ho_eval(sp.eng, qq, sp.gp; kw..., box = kind === :box, grad = grad)
        v = Float64(r.value)
        g = r.gradient === nothing ? nothing : (isfinite(v) ? Vector{Float64}(r.gradient) : zeros(length(qq)))
        H = r.hessian === nothing ? nothing : Matrix{Float64}(r.hessian)
        return HOEval(v, g, H)
    end
    tonat(z) = ho_box_to_nat(z, sp.p, sp.gp, cov)
    nat = Vector{Float64}(tonat(qq))
    r = ho_eval(sp.eng, nat, sp.gp; kw..., grad = grad)
    v = Float64(r.value)
    isfinite(v) || return HOEval(v, zeros(length(qq)), fill(NaN, length(qq), length(qq)))
    J = ForwardDiff.jacobian(tonat, qq)
    gn = r.gradient::Vector{Float64}
    g = J' * gn
    n = length(qq)
    D = reshape(ForwardDiff.jacobian(z -> vec(ForwardDiff.jacobian(tonat, z)), qq), n, n, n)   # d^2 nat_k / dz_i dz_j
    H = J' * (r.hessian::Matrix{Float64}) * J
    for k in 1:n
        H .+= gn[k] .* D[k, :, :]
    end
    return HOEval(v, g, (H + H') / 2)
end

"""
    ho_fit_check_mem(spec)

Early error if the tables of an evaluation do not fit the memory limit (HO_MEM_LIMIT, 8 GB or 40 percent of the RAM
during a fit), as the check at the start of the R fit: the layouts of the engine are built here, so that a fit above the
limit ends in seconds.
"""
function ho_fit_check_mem(sp::HOFitSpec)
    eng = sp.eng
    ho_direct(sp.p, sp.gp, sp.X !== nothing) && return nothing
    Ke = sp.gp ? max(sp.prob.K, 1) : 1
    if sp.X === nothing
        ho_ensure_shared!(eng, Ke)
        L1, L0 = eng.L1, eng.L0
        ho_check_limit(ho_layout_bytes(L1) + ho_layout_bytes(L0) + 8.0 * (L1.ncells + L0.ncells) + 1e7, sp.p)
    else
        ho_ensure_windows!(eng, Ke)
        W1, W0 = eng.W1::HOWinSet, eng.W0::HOWinSet
        ho_check_limit(8.0 * (W1.maxcells + W0.maxcells) + ho_winset_bytes(W1) + ho_winset_bytes(W0) + 1e7, sp.p)
    end
    return nothing
end
