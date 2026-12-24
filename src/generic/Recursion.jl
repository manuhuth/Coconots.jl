# Multivariate Panjer recursion of the generic models, transition pmf and negative log-likelihood.
#   x_j P(x) = sum_{S in j} theta_S sum_{k=1}^{min_{i in S} x_i} w_k P(x - k 1_S),   P(0) = 1,
# on the scaled table (P~; the transition probability is q = exp(-theta_{p+1}) P~_{p+1}(window) / P~_p(lags)).
# The number type is generic, so ForwardDiff duals (also nested, for the Hessian) pass through.

ho_check_mem(bytes::Real, what::AbstractString = "recursion") =
    bytes > HO_MEM_CAP && throw(ErrorException("coconots: the $what needs about $(round(bytes / 1e9; digits = 2)) GB " *
        "for one evaluation, above the cap of $(HO_MEM_CAP / 1e9) GB (the counts are too large for this order)"))

"""
    ho_table(th, w, K, ext)

Dense table P~ of the recursion on the box 0..ext-1 (one array dimension per window element, the first
dimension varies fastest). `th` holds the rates by mask (position mask + 1), `w` the weights, K the largest
weight index used (1 for Poisson). A cell does not depend on the extent of the box.
"""
function ho_table(th::AbstractVector{S}, w::AbstractVector{S}, K::Int, ext::NTuple{N, Int}) where {S, N}
    ho_check_mem(prod(Float64.(ext)) * sizeof(S))
    P = Array{S, N}(undef, ext)
    str = ntuple(j -> j == 1 ? 1 : prod(ext[1:(j - 1)]), Val(N))
    nm = (1 << N) - 1
    off = [sum(str[j] for j in 1:N if (m >> (j - 1)) & 1 == 1) for m in 1:nm]
    active = [!ho_exactzero(th[m + 1]) for m in 1:nm]
    c = zeros(Int, N)
    for lin in 1:length(P)
        r = lin - 1
        j0 = 0
        for j in 1:N
            c[j] = (r ÷ str[j]) % ext[j]
            j0 == 0 && c[j] > 0 && (j0 = j)
        end
        if j0 == 0
            P[lin] = one(S)
            continue
        end
        acc = zero(S)
        for m in 1:nm
            ((m >> (j0 - 1)) & 1 == 1 && active[m]) || continue
            mn = typemax(Int)
            for j in 1:N
                (m >> (j - 1)) & 1 == 1 && (mn = min(mn, c[j]))
            end
            for k in 1:min(mn, K)
                acc += th[m + 1] * w[k] * P[lin - k * off[m]]
            end
        end
        P[lin] = acc / c[j0]
    end
    return P
end

# lag-margin rates: m_T = theta_T + theta_{T + newest}, T = 1..2^p - 1 (position T + 1)
function ho_margin(th::AbstractVector, p::Int)
    top = 1 << p
    return [t == 0 ? zero(eltype(th)) : th[t + 1] + th[(t | top) + 1] for t in 0:(top - 1)]
end

# scaled one-dimensional table of GP(th) (Panjer), 0..n at positions 1..n+1
function ho_pan1(th::S, w::AbstractVector{S}, K::Int, n::Int) where {S}
    out = Vector{S}(undef, n + 1)
    out[1] = one(S)
    for x in 1:n
        a = zero(S)
        for k in 1:min(x, K)
            a += w[k] * out[x - k + 1]
        end
        out[x + 1] = th * a * (1 / x)
    end
    return out
end

# order 1: log q of the window (y, x); components lag only (th[1]), shared (th[3]), new only (th[2]) (C++
# numbering, masks), q = exp(-th[2]) sum_r A(y-r) B(r) D(x-r) / M(y)
function ho_term1(y::Int, x::Int, th::AbstractVector{S}, w::AbstractVector{S}, K::Int) where {S}
    m = min(x, y)
    A = ho_pan1(th[2], w, K, y)
    B = ho_pan1(th[4], w, K, m)
    D = ho_pan1(th[3], w, K, x)
    M = ho_pan1(th[2] + th[4], w, K, y)
    s = zero(S)
    for r in 0:m
        s += A[y - r + 1] * B[r + 1] * D[x - r + 1]
    end
    return log(s) - log(M[y + 1]) - th[3]
end

"""
    HOProblem(data, p)

Windows of a series for repeated evaluations of the likelihood of the order-p model.
"""
struct HOProblem
    p::Int
    K::Int
    win::Matrix{Int}   # nterms x (p + 1), row t = (x_t, ..., x_{t+p})
end

function HOProblem(data::AbstractVector{<:Integer}, p::Int)
    1 <= p <= 4 || throw(ArgumentError("order must be between 1 and 4"))
    any(<(0), data) && throw(ArgumentError("negative or missing counts are not supported"))
    mx = maximum(data)
    mx > HO_MAX_COUNT && throw(ArgumentError("coconots: counts above $HO_MAX_COUNT are not supported " *
        "(factorial overflow); required count = $mx"))
    n = length(data) - p
    n < 1 && throw(ArgumentError("The series is too short for this order"))
    return HOProblem(p, mx, [data[i + j] for i in 1:n, j in 0:p])
end

"""
    ho_negloglik(prob, q, gp; xreg = nothing, link = "log", mean = false)

Negative log-likelihood of the order-p model at the natural parameters
`q = [lambda] alpha [eta] [beta]` (lambda only without covariates; eta for GP; beta with covariates, where
lambda_t = link(x_t' beta)). With `mean = true`, `lambda` is the stationary mean mu = lambda / (1 - sum(alpha))
(without covariates), or the coefficients beta are those divided by 1 - sum(alpha) (covariates; identity or
relu link). Infinite if some lambda_t is not positive. Works for ForwardDiff duals in `q`.
"""
function ho_negloglik(prob::HOProblem, q::AbstractVector{S}, gp::Bool;
        xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing, link::AbstractString = "log",
        mean::Bool = false) where {S <: Real}
    p, nU, top = prob.p, (1 << prob.p) - 1, 1 << prob.p
    cov = xreg !== nothing
    o = cov ? 0 : 1
    c = ho_rates(q[(o + 1):(o + nU)], p; mean = mean)
    o += nU
    eta = gp ? q[o + 1] : zero(S)
    gp && (o += 1)
    K = gp ? max(prob.K, 1) : 1
    w = ho_borel(eta, K, gp)
    nterms = size(prob.win, 1)
    val = zero(S)
    if !cov
        th = q[1] .* c
        if p == 1
            for t in 1:nterms
                val += ho_term1(prob.win[t, 1], prob.win[t, 2], th, w, K)
            end
        else
            P1 = ho_table(th, w, K, Tuple(vec(maximum(prob.win; dims = 1)) .+ 1))
            P0 = ho_table(ho_margin(th, p), w, K, Tuple(vec(maximum(prob.win[:, 1:p]; dims = 1)) .+ 1))
            for t in 1:nterms
                i1 = CartesianIndex(Tuple(prob.win[t, :] .+ 1))
                i0 = CartesianIndex(Tuple(prob.win[t, 1:p] .+ 1))
                val += log(P1[i1]) - log(P0[i0])
            end
            val -= nterms * th[top + 1]
        end
        return -val
    end
    lf = ho_link(link)
    beta = q[(o + 1):end]
    for t in 1:nterms
        lt = lf(sum(xreg[p + t, j] * beta[j] for j in eachindex(beta)))
        (ho_value(lt) > 0 && isfinite(ho_value(lt))) || return S(Inf)
        th = lt .* c
        if p == 1
            val += ho_term1(prob.win[t, 1], prob.win[t, 2], th, w, K)
        else
            P1 = ho_table(th, w, K, Tuple(prob.win[t, :] .+ 1))
            P0 = ho_table(ho_margin(th, p), w, K, Tuple(prob.win[t, 1:p] .+ 1))
            val += log(P1[end]) - log(P0[end]) - th[top + 1]
        end
    end
    return -val
end

"""
    ho_pmf(p, theta, eta, gp, hist, xmax)

One-step transition pmf q(x | hist), x = 0..xmax (position x + 1), for component rates `theta` (by mask,
length 2^(p+1)) and eta; `hist = (x_{t-p}, ..., x_{t-1})`.
"""
function ho_pmf(p::Int, theta::AbstractVector{<:Real}, eta::Real, gp::Bool, hist::AbstractVector{<:Integer}, xmax::Int)
    top = 1 << p
    K = max(xmax, maximum(hist))
    Ke = gp ? K : 1
    S = float(promote_type(eltype(theta), typeof(eta)))
    th = S.(theta)
    if p == 2 && th isa Vector{Float64} && th[5] > 0
        g = o12_rlaw(th, gp ? Float64(eta) : 0.0, Int(hist[1]), Int(hist[2]))
        g === nothing || return ho_add_innov(g, ho_innov(th[5], eta, gp, xmax), xmax)
    end
    w = ho_borel(S(eta), Ke, gp)
    if p == 1
        y = hist[1]
        A = ho_pan1(th[2], w, Ke, y)
        B = ho_pan1(th[4], w, Ke, min(xmax, y))
        D = ho_pan1(th[3], w, Ke, xmax)
        M = ho_pan1(th[2] + th[4], w, Ke, y)
        pre = exp(-th[3]) / M[y + 1]
        return [pre * sum(A[y - r + 1] * B[r + 1] * D[x - r + 1] for r in 0:min(x, y)) for x in 0:xmax]
    end
    run, den = ho_cond_run(p, th, w, Ke, hist, xmax)
    pre = exp(-th[top + 1]) / den
    return pre .* run
end

"""
    ho_cond_run(p, th, w, K, hist, rmax; gate = nothing, nthreads = 1)

Row `P~(hist, r)`, r = 0..rmax, and the value `P~_p(hist)` of the tables of the single window (hist, rmax) on its
dependency closure (Layout.jl; ho_cond of higher_order.cpp), so the sizes checked against the memory limit are
those of the C++ code. `gate` (HOMemGate): the bytes of the tables are charged to it while they are held.
"""
function ho_cond_run(p::Int, th::AbstractVector{S}, w::AbstractVector{S}, K::Int, hist::AbstractVector{<:Integer},
        rmax::Int; gate = nothing, nthreads::Int = 1) where {S <: Real}
    h = Int.(hist)
    L1 = ho_layout(p + 1, reshape(vcat(h, rmax), 1, :), K, p; single = true)
    L0 = ho_layout(p, reshape(h, 1, :), K, p; single = true, extra = ho_layout_bytes(L1) + 8.0 * L1.ncells)
    need = sizeof(S) * (L1.ncells + L0.ncells) + ho_layout_bytes(L1) + ho_layout_bytes(L0)
    if gate !== nothing
        ho_check_limit(need + (HO_MEM_CAP - gate.hard), p)
        ho_gate_acquire!(gate, need)
    end
    try
        P1 = Vector{S}(undef, L1.ncells)
        P0 = Vector{S}(undef, L0.ncells)
        ho_fill!(L1, th, w, K, P1, nthreads)
        ho_fill!(L0, ho_margin(th, p), w, K, P0, nthreads)
        c = L1.wcell[1] + 1
        return (P1[(c - rmax):c], P0[L0.wcell[1] + 1])
    finally
        gate === nothing || ho_gate_release!(gate, need)
    end
end

"""
    ho_rlaw(p, theta, eta, gp, hist, rmin)

Law g(r | hist) of the carried-over part R (r = 0..rmax, position r + 1): X_t = R + Z with
Z ~ GP(theta_{newest}, eta) independent of R, so q(x | hist) = sum_r g(r) z(x - r). rmax starts at least at
`rmin`, is at most sum(hist) and grows until g carries 1 - 1e-14 of its mass (order 2: the whole support, by o12_rlaw).
"""
function ho_rlaw(p::Int, theta::AbstractVector{<:Real}, eta::Real, gp::Bool, hist::AbstractVector{<:Integer}, rmin::Int;
        gate = nothing)
    top = 1 << p
    th = float.(theta)
    th[top + 1] = 0
    hsum = min(sum(hist), HO_MAX_COUNT)
    if p == 2 && th isa Vector{Float64}         # the whole support at once
        g = o12_rlaw(th, gp ? Float64(eta) : 0.0, Int(hist[1]), Int(hist[2]))
        g === nothing || return g[1:(hsum + 1)]
    end
    hmax = maximum(hist)
    mR = max(hsum / p - theta[top + 1] / (1 - eta), 1.0)
    rmax = min(max(max(rmin, 1), ceil(Int, mR + 10 * sqrt(mR) / (1 - eta)^1.5)), hsum)
    while true
        Ke = gp ? max(hmax, rmax) : 1
        w = ho_borel(float(eta), Ke, gp)
        run, den = ho_cond_run(p, th, w, Ke, hist, rmax; gate = gate)
        g = run ./ den
        mass, mean, m2 = sum(g), sum((0:rmax) .* g), sum((0:rmax) .^ 2 .* g)
        (rmax >= hsum || !(mass < 1 - 1e-14)) && return g
        sd = sqrt(max(m2 / mass - (mean / mass)^2, 0.0))
        rmax = min(hsum, max(rmax + 1 + rmax ÷ 8, ceil(Int, mean / mass + 10 * sd)))
    end
end

"""
    ho_transition_pmf(p, theta, eta, gp, hist, xmax)

q(x | hist), x = 0..xmax, as the R-law convolved with the innovation pmf (order 1: `ho_pmf`).
"""
function ho_transition_pmf(p::Int, theta::AbstractVector{<:Real}, eta::Real, gp::Bool,
        hist::AbstractVector{<:Integer}, xmax::Int)
    p == 1 && return ho_pmf(p, theta, eta, gp, hist, xmax)
    g = ho_rlaw(p, theta, eta, gp, hist, min(xmax, sum(hist)))
    z = ho_innov(theta[(1 << p) + 1], eta, gp, xmax)
    return ho_add_innov(g, z, xmax)
end

"""
    ho_cond_moments(p, theta, eta, gp, hist)

Exact conditional mean and variance of X_t given the history: E R + theta/(1-eta) and
Var R + theta/(1-eta)^3, with R the carried-over part (summed over its whole support) and theta the rate of
the component that has no lag.
"""
function ho_cond_moments(p::Int, theta::AbstractVector{<:Real}, eta::Real, gp::Bool, hist::AbstractVector{<:Integer};
        gate = nothing)
    g = ho_rlaw(p, theta, eta, gp, hist, min(sum(hist), HO_MAX_COUNT); gate = gate)
    r = 0:(length(g) - 1)
    mr = sum(r .* g)
    vr = sum((r .- mr) .^ 2 .* g)
    th = theta[(1 << p) + 1]
    return (mr + th / (1 - eta), vr + th / (1 - eta)^3)
end
