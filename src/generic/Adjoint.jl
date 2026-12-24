# Hand-written adjoint gradient and blocked-tangent Hessian of the generic order 1-4 likelihood, on the
# run-based tables of Layout.jl (orders 1 and 2: without tables, Order12.jl), with greedy threading. Port of
# ho_fwd_run, ho_bwd_run, ho_pair, ho_negloglik and ho_hessian_cols of higher_order.cpp. The number type is generic:
# Float64 for values and gradients, ForwardDiff duals for the Hessian (forward over adjoint: NT tangents per pass share
# the index work of the recursion).
#
# Parametrisation of q: [lambda (no covariates)] alpha [eta (GP)] [beta (covariates)], natural coefficients
# (mean = true: lambda is the stationary mean, see ho_negloglik). The ForwardDiff path (ho_negloglik) stays
# the reference.

# Hessian: bytes of the tables of one pass with a block of tangents; bytes of the tables of the Hessian passes that run
# at the same time
const HO_HESS_VEC_MEM = 6.0e8
const HO_HESS_MEM = 2.56e8

struct HOTag end
const HODual{N} = ForwardDiff.Dual{HOTag, Float64, N}

# ------------------------------------------------------------------ scratch and threaded levels
struct HOScratch{S}
    c::Vector{Int}
    xc::Vector{Int}
    oth::Vector{Int}
    mn::Vector{Int}
    ss::Vector{Int}
    mk::Vector{Int}
    acc::Vector{S}
    bar::Vector{S}
end
HOScratch{S}(maxlen::Int) where {S <: Real} = HOScratch{S}(zeros(Int, 5), zeros(Int, 5), zeros(Int, 5), zeros(Int, 8),
    zeros(Int, 8), zeros(Int, 8), Vector{S}(undef, maxlen), Vector{S}(undef, maxlen))

# body(scratch, chunk) for all chunks of level 0, 1, ... (rev: from the top level down). The chunks of one level
# are independent; a level with enough work is shared by tasks that pull the chunks, most expensive first, from
# a shared counter (greedy). Which task handles a chunk does not change the result.
function ho_waves!(body, L::HOLayout, rev::Bool, nthreads::Int, mkscratch)
    nlev = length(L.clev) - 1
    maxch = 1
    for l in 1:nlev
        maxch = max(maxch, L.clev[l + 1] - L.clev[l])
    end
    nt = L.dense ? 1 : max(1, min(nthreads, maxch, floor(Int, L.work / HO_THREAD_WORK)))
    levels = rev ? (nlev:-1:1) : (1:nlev)
    if nt == 1
        sc = mkscratch()
        for l in levels, ch in L.clev[l]:(L.clev[l + 1] - 1)
            body(sc, ch)
        end
        return nothing
    end
    scs = [mkscratch() for _ in 1:nt]
    for l in levels
        a, n = L.clev[l], L.clev[l + 1] - L.clev[l]
        if n <= 1 || L.lwork[l] < HO_LEVEL_PAR_WORK
            for i in 1:n
                body(scs[1], L.corder[a + i])
            end
            continue
        end
        ctr = Threads.Atomic{Int}(0)
        @sync for t in 1:min(nt, n)
            Threads.@spawn begin
                local scw = scs[$t]
                while true
                    local i = Threads.atomic_add!(ctr, 1) + 1
                    i > n && break
                    body(scw, L.corder[a + i])
                end
            end
        end
    end
    return nothing
end

# ------------------------------------------------------------------ Panjer recursion
# Forward: the run of prefix po. Leader j = ho_rule(prefix); the sets S = {j} + sub (sub a subset of the other
# prefix coordinates), with and without the last coordinate. th by mask (position mask + 1), w[k], k = 1..K.
function ho_fwd_run!(L::HOLayout, po::Int, th::AbstractVector{S}, w::AbstractVector{S}, K::Int, P::Vector{S},
        sc::HOScratch{S}) where {S <: Real}
    pd = L.pd
    c = ho_decode!(L, po, sc.c)
    st, len = ho_run(L, po)
    j = ho_rule(c, pd, L.rule)
    t5 = th[(1 << pd) + 1]
    zero5 = ho_exactzero(t5)
    if j == pd                                   # zero prefix: one-dimensional recursion
        @inbounds P[st + 1] = one(S)
        @inbounds for x in 1:(len - 1)
            a = zero(S)
            if !zero5
                for k in 1:min(x, K)
                    a += w[k] * P[st + x - k + 1]
                end
            end
            P[st + x + 1] = t5 * a * (1.0 / x)
        end
        return nothing
    end
    # a zero rate of the component without lag: the run coordinate is at most the sum of the prefix
    xs = len
    if zero5
        sm = 0
        for i in 1:pd
            sm += c[i]
        end
        xs = min(len, sm + 1)
        @inbounds for x in xs:(len - 1)
            P[st + x + 1] = zero(S)
        end
        xs <= 0 && return nothing
    end
    no = 0
    for i in 0:(pd - 1)
        i != j && (sc.oth[(no += 1)] = i)
    end
    mn, ss, mk = sc.mn, sc.ss, sc.mk
    mn[1] = c[j + 1]
    ss[1] = L.pstr[j + 1]
    mk[1] = 1 << j
    for sub in 1:((1 << (pd - 1)) - 1)
        b = sc.oth[trailing_zeros(sub) + 1]
        rest = sub & (sub - 1)
        mn[sub + 1] = min(mn[rest + 1], c[b + 1])
        ss[sub + 1] = ss[rest + 1] + L.pstr[b + 1]
        mk[sub + 1] = mk[rest + 1] | (1 << b)
    end
    inv = 1.0 / c[j + 1]
    acc = sc.acc
    @inbounds for x in 1:xs
        acc[x] = zero(S)
    end
    @inbounds for sub in 0:((1 << (pd - 1)) - 1)
        mask0 = mk[sub + 1]
        mask1 = mask0 | (1 << pd)
        (ho_exactzero(th[mask0 + 1]) && ho_exactzero(th[mask1 + 1])) && continue
        for k in 1:min(mn[sub + 1], K)
            rs, _ = ho_run(L, po - k * ss[sub + 1])
            a0 = th[mask0 + 1] * w[k]
            a1 = th[mask1 + 1] * w[k]
            @simd for x in 1:xs
                acc[x] += a0 * P[rs + x]
            end
            @simd for x in (k + 1):xs
                acc[x] += a1 * P[rs + x - k]
            end
        end
    end
    @inbounds for x in 1:xs
        P[st + x] = acc[x] * inv
    end
    return nothing
end

# Backward: adjoint of the run of prefix po, pulled from the runs above it (the children x = y + k 1_S that are
# in the closure and whose leader lies in S). P holds the forward values and is overwritten by the adjoints
# (the children are final). g = [d/d theta_mask (2^d) | d/d w_k (k = 0..K)] (positions mask + 1, 2^d + k + 1);
# sign weights the seed (+1 numerator table, -1 denominator table).
function ho_bwd_run!(L::HOLayout, po::Int, th::AbstractVector{S}, w::AbstractVector{S}, K::Int, P::Vector{S},
        sc::HOScratch{S}, g::Vector{S}, sign::Float64) where {S <: Real}
    pd, nth = L.pd, 1 << L.d
    c = ho_decode!(L, po, sc.c)
    st, len = ho_run(L, po)
    bar = sc.bar
    @inbounds for x in 1:len
        bar[x] = zero(S)
    end
    wi = searchsortedfirst(L.wcell, st)
    @inbounds while wi <= length(L.wcell) && L.wcell[wi] < st + len
        x = L.wcell[wi] - st
        bar[x + 1] += (sign * L.wcnt[wi]) / P[st + x + 1]
        wi += 1
    end
    jy = ho_rule(c, pd, L.rule)
    xc = sc.xc
    for sm in 1:((1 << pd) - 1)
        L.rule == 0 && (sm & ((2 << jy) - 1)) == 0 && continue   # first-nonzero rule: min S <= j(y)
        rm = K
        ss = 0
        for i in 0:(pd - 1)
            if (sm >> i) & 1 == 1
                rm = min(rm, L.ext[i + 1] - 1 - c[i + 1])
                ss += L.pstr[i + 1]
            end
        end
        mask0 = sm
        mask1 = sm | (1 << pd)
        for k in 1:rm
            ys, ylen = ho_run(L, po + k * ss)
            ylen == 0 && continue                      # child prefix not in the closure
            for i in 0:(pd - 1)
                xc[i + 1] = c[i + 1] + (((sm >> i) & 1) == 1 ? k : 0)
            end
            js = ho_rule(xc, pd, L.rule)
            ((sm >> js) & 1) == 1 || continue          # the child recurses on a coordinate outside S
            inv = 1.0 / xc[js + 1]
            @inbounds begin
                a0 = th[mask0 + 1] * w[k] * inv
                a1 = th[mask1 + 1] * w[k] * inv
                n0 = min(len, ylen)
                n1 = min(len, ylen - k)
                D0 = zero(S)
                D1 = zero(S)
                @simd for x in 1:n0
                    b = P[ys + x]
                    bar[x] += a0 * b
                    D0 += b * P[st + x]
                end
                @simd for x in 1:n1
                    b = P[ys + x + k]
                    bar[x] += a1 * b
                    D1 += b * P[st + x]
                end
                g[mask0 + 1] += (w[k] * inv) * D0
                g[mask1 + 1] += (w[k] * inv) * D1
                g[nth + k + 1] += (th[mask0 + 1] * inv) * D0 + (th[mask1 + 1] * inv) * D1
            end
        end
    end
    if jy == pd                                        # children inside the run (set {last}): top-down
        m5 = 1 << pd
        @inbounds for x in (len - 1):-1:0
            a = zero(S)
            for k in 1:min(K, len - 1 - x)
                f = bar[x + k + 1] * (1.0 / (x + k))
                a += w[k] * f
                g[nth + k + 1] += th[m5 + 1] * f * P[st + x + 1]
            end
            bar[x + 1] += th[m5 + 1] * a
            g[m5 + 1] += P[st + x + 1] * a
        end
    end
    @inbounds for x in 1:len
        P[st + x] = bar[x]
    end
    return nothing
end

function ho_fill!(L::HOLayout, th::AbstractVector{S}, w::AbstractVector{S}, K::Int, P::Vector{S}, nthreads::Int) where {S <: Real}
    ho_waves!(L, false, nthreads, () -> HOScratch{S}(L.maxlen)) do sc, ch
        for k in L.cpos[ch + 1]:(L.cpos[ch + 2] - 1)
            ho_fwd_run!(L, L.dense ? k : Int(L.pref[k + 1]), th, w, K, P, sc)
        end
    end
    return P
end

# On entry P holds the forward values, on exit the adjoints. Returns g = [d/d theta | d/d w], accumulated per chunk
# and summed in chunk order (independent of the number of threads).
function ho_backward!(L::HOLayout, th::AbstractVector{S}, w::AbstractVector{S}, K::Int, P::Vector{S}, sign::Float64,
        nthreads::Int) where {S <: Real}
    nacc = (1 << L.d) + K + 1
    nch = ho_nchunks(L)
    part = zeros(S, nacc, nch)
    ho_waves!(L, true, nthreads, () -> HOScratch{S}(L.maxlen)) do sc, ch
        gch = zeros(S, nacc)
        for k in (L.cpos[ch + 2] - 1):-1:L.cpos[ch + 1]      # children (larger offsets) first
            ho_bwd_run!(L, L.dense ? k : Int(L.pref[k + 1]), th, w, K, P, sc, gch, sign)
        end
        part[:, ch + 1] .= gch
    end
    g = zeros(S, nacc)
    for ch in 1:nch, i in 1:nacc
        g[i] += part[i, ch]
    end
    return g
end

function ho_logsum(L::HOLayout, P::AbstractVector{S}) where {S <: Real}
    s = zero(S)
    for i in eachindex(L.wcell)
        s += L.wcnt[i] * log(P[L.wcell[i] + 1])
    end
    return s
end

# Log-likelihood sum of log q over the windows of (L1, L0) and, with wantg, its gradient with respect to the
# component rates (by mask, length 2^(p+1)) and the weights (length K).
function ho_pair!(L1::HOLayout, L0::HOLayout, p::Int, theta::AbstractVector{S}, w::AbstractVector{S}, K::Int,
        P1::Vector{S}, P0::Vector{S}, nt::Int, wantg::Bool) where {S <: Real}
    top = 1 << p
    m = zeros(S, top)
    for T in 1:(top - 1)
        m[T + 1] = theta[T + 1] + theta[(T | top) + 1]
    end
    ho_fill!(L1, theta, w, K, P1, nt)
    ho_fill!(L0, m, w, K, P0, nt)
    N = sum(L1.wcnt)
    val = ho_logsum(L1, P1) - ho_logsum(L0, P0) - N * theta[top + 1]
    wantg || return (val, S[], S[])
    g1 = ho_backward!(L1, theta, w, K, P1, 1.0, nt)
    g0 = ho_backward!(L0, m, w, K, P0, -1.0, nt)
    gth = g1[1:(2 * top)]
    for T in 1:(top - 1)
        gth[T + 1] += g0[T + 1]
        gth[(T | top) + 1] += g0[T + 1]
    end
    gth[top + 1] -= N
    gw = [g1[2 * top + k + 1] + g0[top + k + 1] for k in 1:K]
    return (val, gth, gw)
end

# ------------------------------------------------------------------ weights, link, rates: derivatives
"""
    ho_borel_dw(eta, K, gp)

Weights w_k and their derivatives dw_k / d eta, k = 1..K (generic number type; the product form at eta = 0).
"""
function ho_borel_dw(eta::S, K::Int, gp::Bool) where {S <: Real}
    w = ho_borel(eta, K, gp)
    dw = zeros(S, length(w))
    gp || return (w, dw)
    if ho_value(eta) == 0
        pw = one(S)                       # eta^(k-2)
        for k in 1:K
            ek = exp(-eta * k)
            bk = exp((k - 1) * log(k) - logfactorial(k - 1))
            dw[k] = -k * w[k] + (k == 1 ? zero(S) : bk * (k - 1) * (pw * ek))
            k >= 2 && (pw *= eta)
        end
    else
        for k in 1:K
            dw[k] = w[k] * (-k + (k - 1) / eta)
        end
    end
    return (w, dw)
end

function ho_link_deriv(link::AbstractString)
    link == "log" && return exp
    link == "identity" && return x -> one(x)
    link == "relu" && return x -> x > 0 ? one(x) : zero(x)
    link == "softplus" && return x -> 1 / (1 + exp(-x))
    throw(ArgumentError("Unknown link function: $link"))
end

# the unit rates (mean = true: scaled by 1 - sum(alpha)) are affine in alpha: c' = b + A alpha
function ho_amat(p::Int)
    nU = (1 << p) - 1
    b = ho_rates(zeros(nU), p; mean = true)
    A = zeros(2 << p, nU)
    for i in 1:nU
        e = zeros(nU)
        e[i] = 1.0
        A[:, i] = ho_rates(e, p; mean = true) .- b
    end
    return A
end
const HO_AMAT = [ho_amat(p) for p in 1:4]

# ------------------------------------------------------------------ engine
"""
    HOEngine(prob::HOProblem)

A problem with the table structures of the fast evaluation (built at the first use for the weight range K).
Not safe for concurrent calls of ho_eval (the structures are built on demand); ho_eval itself uses threads.
"""
mutable struct HOEngine
    prob::HOProblem
    lag::Matrix{Int}
    builtK::Int
    L1::HOLayout
    L0::HOLayout
    builtw::Int
    W1::Union{Nothing, HOWinSet}
    W0::Union{Nothing, HOWinSet}
    units::Vector{HOUnit}                # orders 1 and 2: windows with the same rates, for the covariates x
    x::Union{Nothing, Matrix{Float64}}
end
HOEngine(prob::HOProblem) = HOEngine(prob, prob.win[:, 1:prob.p], -1, HOLayout(), HOLayout(), -1, nothing, nothing,
    HOUnit[], nothing)

function ho_ensure_units!(eng::HOEngine, xreg::Union{Nothing, AbstractMatrix{<:Real}})
    if isempty(eng.units) || !isequal(eng.x, xreg)
        eng.x = xreg === nothing ? nothing : Matrix{Float64}(xreg)
        eng.units = ho_units(eng.prob, eng.x)
    end
    return eng.units
end

function ho_ensure_shared!(eng::HOEngine, Ke::Int)
    eng.builtK == Ke && return eng
    eng.builtK = -1
    p = eng.prob.p
    eng.L1 = ho_layout(p + 1, eng.prob.win, Ke, p)
    eng.L0 = ho_layout(p, eng.lag, Ke, p; extra = ho_layout_bytes(eng.L1) + 8.0 * eng.L1.ncells)
    eng.builtK = Ke
    return eng
end

function ho_ensure_windows!(eng::HOEngine, Ke::Int)
    eng.builtw == Ke && return eng
    eng.builtw = -1
    p = eng.prob.p
    eng.W1 = ho_winset(p + 1, eng.prob.win, Ke)
    eng.W0 = ho_winset(p, eng.lag, Ke)
    eng.builtw = Ke
    return eng
end

# covariate path: the sum of the log-likelihood terms with gradient pieces. The terms are the windows, or at orders 1
# and 2 the units of windows with the same covariate row. q may have one more entry, a shift added to every linear
# predictor x_t' beta; gs has the derivatives of the terms with respect to their linear predictors
function ho_cov_eval(eng::HOEngine, q::AbstractVector{S}, gp::Bool, xreg::AbstractMatrix{<:Real}, link::AbstractString,
        c::Vector{S}, eta::S, w::Vector{S}, dw::Vector{S}, Ke::Int, wantg::Bool, nthreads::Int, o_beta::Int) where {S <: Real}
    prob = eng.prob
    p = prob.p
    nth = 2 << p
    direct = ho_direct(p, gp, true)
    units = direct ? ho_ensure_units!(eng, xreg) : HOUnit[]
    nterms = direct ? length(units) : size(prob.win, 1)
    row(i) = direct ? units[i].row : p + i
    lf, ldf = ho_link(link), ho_link_deriv(link)
    nb = size(xreg, 2)
    beta = q[(o_beta + 1):(o_beta + nb)]
    shift = length(q) > o_beta + nb ? q[end] : zero(S)
    sz = sizeof(S)
    if direct
        cost = Float64[ho_unit_cells(u, p, gp) for u in units]
        wcells = sum(cost)
        W1 = W0 = nothing
        per_thread = 8.0 * sz * (prob.K + 1) * (prob.K + 1 + 2 * O12_PAD)
        fixed = sz * nterms * (nth + 6.0) + 1e6
    else
        ho_ensure_windows!(eng, Ke)
        W1, W0 = eng.W1, eng.W0
        cost = Float64[W1.cells[i] + W0.cells[i] for i in 1:nterms]
        wcells = W1.totcells + W0.totcells
        per_thread = sz * (W1.maxcells + W0.maxcells + 4.0 * (Ke + 1) * nth) + 5.0 * (W1.maxnpref + W0.maxnpref)
        fixed = sz * nterms * (nth + 6.0) + ho_winset_bytes(W1) + ho_winset_bytes(W0) + 1e6
    end
    nwork = floor(Int, min(nterms, max(1.0, wcells / HO_COV_THREAD_CELLS)))
    nt = max(1, min(nthreads, nwork, floor(Int, (HO_MEM_LIMIT[] - fixed) / per_thread)))
    ho_check_limit(fixed + nt * per_thread, p)
    order = sortperm(cost; rev = true, alg = MergeSort)     # most expensive first
    lt = zeros(S, nterms)
    dl = zeros(S, nterms)
    vt = zeros(S, nterms)
    et = zeros(S, nterms)
    gt = wantg ? zeros(S, nterms, nth) : zeros(S, 0, 0)
    bad = Threads.Atomic{Bool}(false)
    ctr = Threads.Atomic{Int}(0)
    function worker()
        th = zeros(S, nth)
        gth = zeros(S, nth)
        wk = HOWork12{S}(direct ? prob.K : 0, eta)
        l1, l0 = HOLayout(), HOLayout()
        P1 = direct ? S[] : Vector{S}(undef, W1.maxcells)
        P0 = direct ? S[] : Vector{S}(undef, W0.maxcells)
        while true
            k = Threads.atomic_add!(ctr, 1) + 1
            k > nterms && break
            i = order[k]
            mh = shift
            for j in 1:nb
                mh += xreg[row(i), j] * beta[j]
            end
            r = lf(mh)
            lv = ho_value(r)
            if !(lv > 0 && isfinite(lv))
                bad[] = true
                continue
            end
            lt[i] = r
            wantg && (dl[i] = ldf(mh))
            for m in 1:(nth - 1)
                th[m + 1] = r * c[m + 1]
            end
            if direct
                vt[i], et[i] = o12_loglik!(wk, p, gp, units[i], th, eta, wantg, gth)
            else
                ho_set_window!(l1, p + 1, prob.win, i, W1, Ke)
                ho_set_window!(l0, p, eng.lag, i, W0, Ke)
                vt[i], gth, gw = ho_pair!(l1, l0, p, th, w, Ke, P1, P0, 1, wantg)
                ho_clear_window!(l1)
                ho_clear_window!(l0)
                wantg && gp && (et[i] = sum(gw[kk] * dw[kk] for kk in 1:Ke))
            end
            if wantg
                for m in 0:(nth - 1)
                    gt[i, m + 1] = gth[m + 1]
                end
            end
        end
    end
    if nt == 1
        worker()
    else
        @sync for _ in 1:nt
            Threads.@spawn worker()
        end
    end
    bad[] && return (S(Inf), zeros(S, nth), zeros(S, nb), zero(S), zeros(S, nterms))
    val = zero(S)
    geta = zero(S)
    gc = zeros(S, nth)
    gbeta = zeros(S, nb)
    gs = zeros(S, nterms)
    for i in 1:nterms
        val += vt[i]
        wantg || continue
        geta += et[i]
        gl = zero(S)
        for m in 1:(nth - 1)
            gc[m + 1] += lt[i] * gt[i, m + 1]
            gl += c[m + 1] * gt[i, m + 1]
        end
        gs[i] = gl * dl[i]
        for j in 1:nb
            gbeta[j] += gs[i] * xreg[row(i), j]
        end
    end
    return (val, gc, gbeta, geta, gs)
end

# negative log-likelihood and, with wantg, its gradient (the adjoint of the recursion); q with the shift of
# ho_cov_eval as an extra last entry: the gradient has the derivatives in the linear predictors behind the parameters
function ho_nll_grad(eng::HOEngine, q::AbstractVector{S}, gp::Bool, xreg, link::AbstractString, mean::Bool,
        wantg::Bool, nthreads::Int) where {S <: Real}
    prob = eng.prob
    p = prob.p
    nU, top = (1 << p) - 1, 1 << p
    nth = 2 * top
    cov = xreg !== nothing
    o = cov ? 0 : 1
    o_blk = o
    alpha = q[(o + 1):(o + nU)]
    o += nU
    o_eta = o
    eta = gp ? q[o + 1] : zero(S)
    gp && (o += 1)
    c = ho_rates(alpha, p; mean = mean)
    direct = ho_direct(p, gp, cov)
    Ke = gp ? max(prob.K, 1) : 1
    w, dw = direct ? (S[], S[]) : ho_borel_dw(eta, Ke, gp)
    gc = zeros(S, nth)
    glam = zero(S)
    geta = zero(S)
    gbeta = S[]
    gs = S[]
    val = zero(S)
    if !cov
        lam = q[1]
        theta = zeros(S, nth)
        for m in 1:(nth - 1)
            theta[m + 1] = lam * c[m + 1]
        end
        gth = zeros(S, nth)
        if direct
            val, geta = o12_loglik!(HOWork12{S}(prob.K, eta), p, gp, only(ho_ensure_units!(eng, nothing)), theta, eta, wantg, gth)
        else
            ho_ensure_shared!(eng, Ke)
            L1, L0 = eng.L1, eng.L0
            nacc = nth + Ke + 1
            ho_check_limit(ho_layout_bytes(L1) + ho_layout_bytes(L0) + sizeof(S) * (L1.ncells + L0.ncells) +
                           sizeof(S) * (ho_nchunks(L1) + ho_nchunks(L0)) * nacc + 1e6, p)
            val, gth, gw = ho_pair!(L1, L0, p, theta, w, Ke, Vector{S}(undef, L1.ncells), Vector{S}(undef, L0.ncells),
                nthreads, wantg)
            wantg && gp && (geta = sum(gw[k] * dw[k] for k in 1:Ke))
        end
        if wantg
            for m in 1:(nth - 1)
                gc[m + 1] = lam * gth[m + 1]
                glam += c[m + 1] * gth[m + 1]
            end
        end
    else
        val, gc, gbeta, geta, gs = ho_cov_eval(eng, q, gp, xreg, link, c, eta, w, dw, Ke, wantg, nthreads, o)
        length(q) == o + length(gbeta) && empty!(gs)
        isinf(ho_value(val)) && return (val, wantg ? zeros(S, o + length(gbeta) + length(gs)) : nothing)
    end
    wantg || return (-val, nothing)
    grad = zeros(S, max(o + length(gbeta) + length(gs), length(q)))
    cov || (grad[1] = -glam)
    sinv = 1 / (1 - sum(alpha))
    A = HO_AMAT[p]
    for i in 1:nU
        g = zero(S)
        for m in 1:(nth - 1)
            g += gc[m + 1] * (mean ? A[m + 1, i] : (A[m + 1, i] + c[m + 1]) * sinv)
        end
        grad[o_blk + i] = -g
    end
    gp && (grad[o_eta + 1] = -geta)
    for j in eachindex(gbeta)
        grad[o + j] = -gbeta[j]
    end
    for i in eachindex(gs)
        grad[o + length(gbeta) + i] = -gs[i]
    end
    return (-val, grad)
end

# ------------------------------------------------------------------ Hessian: blocks of tangents
# tangents per pass: the least estimated time among those that fit in memory (relative time per tangent, measured in
# C++: 2.4 with one, 0.92 with 5, 0.8 with 9). 5 and 9: with covariates the models have 2^p (Poisson) or 2^p + 1 (GP)
# tangents
function ho_hess_nt(n::Int, cells::Float64)
    nt = 1
    best = 2.4 * n
    for (cand, rel) in ((5, 0.92), (9, 0.8))
        t = rel * cand * cld(n, cand)
        if 8.0 * (cand + 1) * cells <= HO_HESS_VEC_MEM && t < best
            nt = cand
            best = t
        end
    end
    return nt
end

# With covariates beta enters q_t only through the linear predictor m_t = x_t' beta: one tangent, the common shift of all
# m_t, gives the derivatives h_t of the scores d(-log q_t) / d m_t, so that H_beta,beta = sum_t h_t x_t x_t'. The columns
# of beta are rows of the other columns: the number of tangents does not depend on the number of covariates.
function ho_hess_blocks(::Val{NT}, eng::HOEngine, q::Vector{Float64}, gp, xreg, link, mean, nthreads::Int, tc::Int) where {NT}
    n = length(q)
    nb = xreg === nothing ? 0 : size(xreg, 2)
    o = n - nb                                  # directions 1..o: the parameters before beta; o + 1: the shift
    nd = o + (xreg !== nothing)
    nblk = cld(nd, NT)
    direct = ho_direct(eng.prob.p, gp, xreg !== nothing)
    Hc = zeros(n, n)
    ctr = Threads.Atomic{Int}(0)
    inner = max(1, nthreads ÷ tc)
    function pass()
        while true
            blk = Threads.atomic_add!(ctr, 1) + 1
            blk > nblk && break
            seed(k) = ForwardDiff.Partials(ntuple(j -> k == (blk - 1) * NT + j ? 1.0 : 0.0, Val(NT)))
            qd = [HODual{NT}(q[k], seed(k <= o ? k : 0)) for k in 1:n]
            xreg === nothing || push!(qd, HODual{NT}(0.0, seed(o + 1)))
            _, gd = ho_nll_grad(eng, qd, gp, xreg, link, mean, true, inner)
            for j in 1:NT
                b = (blk - 1) * NT + j
                b > nd && break
                if b <= o
                    for k in 1:n
                        Hc[b, k] = ForwardDiff.partials(gd[k], j)
                        k > o && (Hc[k, b] = Hc[b, k])
                    end
                    continue
                end
                for i in (n + 1):length(gd)
                    r = direct ? eng.units[i - n].row : eng.prob.p + i - n
                    h = ForwardDiff.partials(gd[i], j)
                    for l in 1:nb, k in 1:nb
                        Hc[o + k, o + l] += h * xreg[r, k] * xreg[r, l]
                    end
                end
            end
        end
    end
    if tc == 1
        pass()
    else
        @sync for _ in 1:tc
            Threads.@spawn pass()
        end
    end
    return Hc
end

"""
    ho_eval(prob, q, gp; xreg = nothing, link = "log", mean = false, grad = :gradient, nthreads = Threads.nthreads())

Negative log-likelihood of the order-p model at q = [lambda] alpha [eta] [beta] (natural coefficients; see
ho_negloglik) with the adjoint gradient and, for grad = :hessian, the exact Hessian by forward over adjoint (blocks
of 5 or 9 tangents per pass). prob is an HOEngine (or an HOProblem, then the table structures are built for this
call only). grad is :none, :gradient or :hessian. Returns (value, gradient, hessian); fields not asked for are
nothing. The result does not depend on nthreads. A nonpositive lambda_t gives the value Inf and a zero gradient.
"""
function ho_eval(eng::HOEngine, q::AbstractVector{<:Real}, gp::Bool; xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        link::AbstractString = "log", mean::Bool = false, grad::Symbol = :gradient, nthreads::Int = Threads.nthreads())
    grad in (:none, :gradient, :hessian) || throw(ArgumentError("grad must be :none, :gradient or :hessian"))
    p = eng.prob.p
    nU = (1 << p) - 1
    cov = xreg !== nothing
    nfix = (cov ? 0 : 1) + nU + (gp ? 1 : 0)
    length(q) == (cov ? nfix + size(xreg, 2) : nfix) || throw(ArgumentError("ho_eval: wrong number of parameters"))
    cov && size(xreg, 1) < size(eng.prob.win, 1) + p && throw(ArgumentError("ho_eval: xreg has fewer rows than data"))
    qv = Float64.(q)
    val, g = ho_nll_grad(eng, qv, gp, xreg, link, mean, grad != :none, nthreads)
    grad == :none && return (value = val, gradient = nothing, hessian = nothing)
    grad == :gradient && return (value = val, gradient = g, hessian = nothing)
    isinf(val) && return (value = val, gradient = g, hessian = fill(NaN, length(qv), length(qv)))
    n = length(qv)
    # the table structures and units exist: the gradient was evaluated at the same data
    cells = ho_direct(p, gp, cov) ? 0.0 :
            cov ? Float64(eng.W1.maxcells + eng.W0.maxcells) * min(nthreads, size(eng.prob.win, 1)) :
            Float64(eng.L1.ncells + eng.L0.ncells)
    NT = ho_hess_nt(cov ? nfix + 1 : n, cells)
    tc = 1
    if !cov
        colb = 8.0 * (NT + 1) * cells
        tc = max(1, min(cld(n, NT), nthreads, floor(Int, min(HO_HESS_MEM / colb, n))))
    end
    Hc = NT == 9 ? ho_hess_blocks(Val(9), eng, qv, gp, xreg, link, mean, nthreads, tc) :
         NT == 5 ? ho_hess_blocks(Val(5), eng, qv, gp, xreg, link, mean, nthreads, tc) :
         ho_hess_blocks(Val(1), eng, qv, gp, xreg, link, mean, nthreads, tc)
    return (value = val, gradient = g, hessian = (Hc .+ Hc') ./ 2)
end

ho_eval(prob::HOProblem, q::AbstractVector{<:Real}, gp::Bool; kwargs...) = ho_eval(HOEngine(prob), q, gp; kwargs...)
