# Value, gradient and Hessian of the generic order 1-4 likelihood, on the run-based tables of Layout.jl: one table of
# Float64 gives all of them, since the derivatives of a cell in the rates and eta are sums over cells below it
# (ho_unit!). Port of ho_run, WinSet, ho_unit and ho_table_nll of higher_order.cpp. Orders 1 and 2 except Poisson
# without covariates: without tables (Order12.jl), the Hessian by ForwardDiff duals over the gradient, NT tangents per
# pass.
#
# Parametrisation of q: [lambda (no covariates)] alpha [eta (GP)] [beta (covariates)], natural coefficients
# (mean = true: lambda is the stationary mean, see ho_negloglik). The ForwardDiff path (ho_negloglik) stays
# the reference.

# terms (distinct windows, or windows with their own rates) are summed in this many blocks
const HO_BLOCKS = 64
# work per thread at least: cells of single windows, second-order terms of the distinct windows
const HO_WIN_THREAD_CELLS = 5.0e4
const HO_UNIT_THREAD_WORK = 2.0e4

struct HOTag end
const HODual{N} = ForwardDiff.Dual{HOTag, Float64, N}

# ------------------------------------------------------------------ scratch and threaded levels
struct HOScratch{S}
    c::Vector{Int}
    oth::Vector{Int}
    mn::Vector{Int}
    ss::Vector{Int}
    mk::Vector{Int}
    acc::Vector{S}
end
HOScratch{S}(maxlen::Int) where {S <: Real} = HOScratch{S}(zeros(Int, 5), zeros(Int, 5), zeros(Int, 8), zeros(Int, 8),
    zeros(Int, 8), Vector{S}(undef, maxlen))

# body(scratch, k) for k = 1..n, by nt tasks with their own scratch that pull the k from a counter
function ho_tasks(body, mkscratch, n::Int, nt::Int)
    ctr = Threads.Atomic{Int}(1)
    function work()
        sc = mkscratch()
        while (k = Threads.atomic_add!(ctr, 1)) <= n
            body(sc, k)
        end
    end
    nt <= 1 ? work() : foreach(wait, [Threads.@spawn(work()) for _ in 1:nt])
    return nothing
end

# threads for n items of the total cost work, each with at least per of it
ho_term_threads(n::Int, work::Real, per::Float64, nthreads::Int) =
    max(1, min(n, nthreads, floor(Int, min(1e4, work / per))))
ho_block(k::Int, n::Int) = ((k - 1) * n ÷ min(n, HO_BLOCKS) + 1):(k * n ÷ min(n, HO_BLOCKS))    # items of block k

# body(scratch, chunk) for all chunks of level 0, 1, ... The chunks of one level
# are independent; a level with enough work is shared by tasks that pull the chunks, most expensive first, from
# a shared counter (greedy). Which task handles a chunk does not change the result.
function ho_waves!(body, L::HOLayout, nthreads::Int, mkscratch)
    nlev = length(L.clev) - 1
    maxch = 1
    for l in 1:nlev
        maxch = max(maxch, L.clev[l + 1] - L.clev[l])
    end
    nt = L.dense ? 1 : max(1, min(nthreads, maxch, floor(Int, L.work / HO_THREAD_WORK)))
    if nt == 1
        sc = mkscratch()
        for l in 1:nlev, ch in L.clev[l]:(L.clev[l + 1] - 1)
            body(sc, ch)
        end
        return nothing
    end
    scs = [mkscratch() for _ in 1:nt]
    for l in 1:nlev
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
# The run of prefix po. Leader j = ho_rule(prefix); the sets S = {j} + sub (sub a subset of the other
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

function ho_fill!(L::HOLayout, th::AbstractVector{S}, w::AbstractVector{S}, K::Int, P::Vector{S}, nthreads::Int) where {S <: Real}
    ho_waves!(L, nthreads, () -> HOScratch{S}(L.maxlen)) do sc, ch
        for k in L.cpos[ch + 1]:(L.cpos[ch + 2] - 1)
            ho_fwd_run!(L, L.dense ? k : Int(L.pref[k + 1]), th, w, K, P, sc)
        end
    end
    return P
end

# ------------------------------------------------------------------ tables of the likelihood
# (v + sum(s), w + sum(t))
@inline ho_fold2(v, w, ::Tuple{}, ::Tuple{}) = (v, w)
@inline ho_fold2(v, w, s::Tuple, t::Tuple) = ho_fold2(v + s[1], w + t[1], Base.tail(s), Base.tail(t))

# P[at + x] = sum over s = 1..N of f(s, x), from <= x <= to; added to P[at + x] if add. Two columns at a time, which LLVM
# turns into vectors: its own vectorisation of the loop takes eight columns at a time and the rest one by one, which is
# slow for runs of up to some 30 columns.
@inline function ho_columns!(f::F, ::Val{N}, P::Vector{Float64}, at::Int, from::Int, to::Int, add::Bool) where {F, N}
    @inbounds for x in from:2:(to - 1)
        v, w = add ? (P[at + x], P[at + x + 1]) : (0.0, 0.0)
        P[at + x], P[at + x + 1] = ho_fold2(v, w, ntuple(s -> f(s, x), Val(N)), ntuple(s -> f(s, x + 1), Val(N)))
    end
    @inbounds if from <= to && isodd(to - from + 1)
        P[at + to] = +(add ? P[at + to] : 0.0, ntuple(s -> f(s, to), Val(N))...)
    end
    return nothing
end

# P[at + x] = sum over the sets s of a[s] P[r[s] + x] + b[s] P[r[s] + x - k] (the second terms for x > k), x = 1..n;
# added to P[at + x] if add
@inline function ho_terms!(P::Vector{Float64}, at::Int, n::Int, r::NTuple{N, Int}, a::NTuple{N, Float64},
        b::NTuple{N, Float64}, k::Int, add::Bool) where {N}
    m = min(k, n)
    ho_columns!((s, x) -> @inbounds(a[s] * P[r[s] + x]), Val(N), P, at, 1, m, add)
    ho_columns!((s, x) -> @inbounds(muladd(a[s], P[r[s] + x], b[s] * P[r[s] + x - k])), Val(N), P, at, m + 1, n, add)
    return nothing
end

# HO_SUBSETS[q + 1][s + 1]: the set of the bits of q that s (0, 1, ...) counts
const HO_SUBSETS = ntuple(16) do q
    bits = [1 << i for i in 0:3 if isodd((q - 1) >> i)]
    return ntuple(s -> sum(b for (i, b) in enumerate(bits) if isodd((s - 1) >> (i - 1)); init = 0), 8)
end

# ho_rule for the rules 1 and 2 without branches (c not all zero), and the set of the other positive coordinates
@inline function ho_lead(c::Vector{Int}, pd::Int, rule::Int)
    j = q = 0
    best = typemin(Int)
    @inbounds for i in 0:(pd - 1)
        x = c[i + 1]
        q |= (x > 0) << i
        v = ifelse(rule == 1, x, ifelse(x > 0, -x, typemin(Int)))
        j = ifelse(v > best, i, j)
        best = max(v, best)
    end
    return (j, q & ~(1 << j))
end

# The run (n columns behind the cell at) of the prefix with the counts c, not all zero, and the offset po, by the
# recursion of ho_fwd_run! with the rules 1 (K = 1) and 2: there the sets with the leader and any other positive
# coordinates all have the steps k = 1..min(c_leader, K). off: offsets by prefix set; start(q): the run with the offset q.
@inline function ho_table_run!(start::F, P::Vector{Float64}, at::Int, n::Int, c::Vector{Int}, pd::Int, rule::Int, po::Int,
        th::Vector{Float64}, w::Vector{Float64}, K::Int, off::Vector{Int}) where {F}
    j, q = ho_lead(c, pd, rule)
    cj = @inbounds c[j + 1]
    args = (P, at, n, 1 << j, @inbounds(HO_SUBSETS[q + 1]), 1 << pd, min(cj, K), 1.0 / cj, po, th, w, off)
    ns = count_ones(q)
    ns == 0 ? ho_table_sets!(Val(1), start, args...) : ns == 1 ? ho_table_sets!(Val(2), start, args...) :
    ns == 2 ? ho_table_sets!(Val(4), start, args...) : ho_table_sets!(Val(8), start, args...)
    return nothing
end
function ho_table_sets!(::Val{N}, start::F, P::Vector{Float64}, at::Int, n::Int, lead::Int, sub::NTuple{8, Int}, half::Int, m::Int,
        inv::Float64, po::Int, th::Vector{Float64}, w::Vector{Float64}, off::Vector{Int}) where {N, F}
    S = ntuple(s -> lead | @inbounds(sub[s]), Val(N))
    @inbounds for k in 1:m
        f = w[k] * inv
        ho_terms!(P, at, n, ntuple(s -> start(po - k * off[S[s] + 1]), Val(N)), ntuple(s -> f * th[S[s] + 1], Val(N)),
            ntuple(s -> f * th[(S[s] | half) + 1], Val(N)), k, k > 1)
    end
    return nothing
end

# the run of the zero prefix (n + 1 columns behind the cell at)
function ho_zero_run!(P::Vector{Float64}, at::Int, n::Int, th::Float64, w::Vector{Float64}, K::Int)
    P[at + 1] = 1.0
    @inbounds for x in 1:n
        a = 0.0
        @simd for k in 1:min(x, K)
            a += w[k] * P[at + x - k + 1]
        end
        P[at + x + 1] = th * a / x
    end
    return nothing
end

# offsets of the prefix sets
function ho_set_offsets!(off::Vector{Int}, L::HOLayout)
    off[1] = 0
    for A in 1:((1 << L.pd) - 1)
        off[A + 1] = off[(A & (A - 1)) + 1] + L.pstr[trailing_zeros(A) + 1]
    end
    return off
end

# shared table of a layout built with deriv
function ho_fill_shared!(L::HOLayout, th::Vector{Float64}, w::Vector{Float64}, K::Int, P::Vector{Float64}, nthreads::Int)
    off = ho_set_offsets!(zeros(Int, 1 << L.pd), L)
    ho_waves!(L, nthreads, () -> zeros(Int, L.pd)) do c, ch
        for k in L.cpos[ch + 1]:(L.cpos[ch + 2] - 1)
            po = Int(L.pref[k + 1])
            st, len = ho_run(L, po)
            if po == 0
                ho_zero_run!(P, st, len - 1, th[(1 << L.pd) + 1], w, K)
            else
                ho_table_run!(q -> first(ho_run(L, q)), P, st, len, ho_decode!(L, po, c), L.pd, L.rule, po, th, w, K, off)
            end
        end
    end
    return P
end

# table of the window i of W for the component rates th (by mask, in the order of the places of W.y); L: its layout
function ho_window_fill!(L::HOLayout, W::HOWinSet, i::Int, K::Int, th::Vector{Float64}, w::Vector{Float64},
        P::Vector{Float64}, off::Vector{Int}, c::Vector{Int})
    ho_set_box!(L, W.y, i)
    pd, rl = L.pd, L.rl
    ho_set_offsets!(off, L)
    ho_zero_run!(P, 0, rl - 1, th[(1 << pd) + 1], w, K)
    fill!(c, 0)
    if K > 1
        for q in 1:(L.npref - 1)
            j = pd
            while (c[j] += 1) == L.ext[j]
                c[j] = 0
                j -= 1
            end
            ho_table_run!(q -> q * rl, P, q * rl, rl, c, pd, 2, q, th, w, K, off)
        end
        return P
    end
    L.dense = false
    if length(L.pstart) < W.maxnpref
        resize!(L.pstart, W.maxnpref)
        resize!(L.plen, W.maxnpref)
    end
    ps = L.pstart
    ps[1] = 0
    at = rl                                      # (the first run is that of the zero prefix)
    for r in (W.off[i] + L.d):L.d:(W.off[i + 1] - 1)
        q = 0
        for j in 1:pd
            c[j] = W.runs[r + j]
            q += c[j] * L.pstr[j]
        end
        len = Int(W.runs[r + L.d])
        ho_table_run!(q -> Int(@inbounds ps[q + 1]), P, at, len, c, pd, 1, q, th, w, K, off)
        ps[q + 1] = at
        at += len
    end
    return P
end

# ------------------------------------------------------------------ derivatives from the table
"""
    HOWeights(eta, K)

b_k = exp(-k eta) (k eta)^(k-1) / k!, k = 1..K, the derivative of the scaled component probability of the count k in its
rate at rate 0 (Poisson, eta = 0: 1, 0, 0, ...), with its derivatives b1, b2 in eta, and the weights w_k = k b_k of
the recursion. Written in powers of e eta, so that eta = 0 is not special and no factor is far larger or smaller than b_k.
"""
struct HOWeights
    w::Vector{Float64}
    b::Vector{Float64}
    b1::Vector{Float64}
    b2::Vector{Float64}
end
function HOWeights(eta::Float64, K::Int)
    wt = HOWeights(zeros(K), zeros(K), zeros(K), zeros(K))
    e = exp(1.0)
    e1, e2, e3 = 1.0, 0.0, 0.0                   # (e eta)^(k-1), e (e eta)^(k-2), e^2 (e eta)^(k-3) (0 where their factor is 0)
    for i in 1:K
        k = Float64(i)
        f = exp((k - 1) * (log(k) - 1) - logfactorial(i) - k * eta)
        wt.b[i] = f * e1
        wt.b1[i] = f * ((k - 1) * e2 - k * e1)
        wt.b2[i] = f * ((k - 1) * (k - 2) * e3 - 2 * k * (k - 1) * e2 + k * k * e1)
        wt.w[i] = k * wt.b[i]
        e3, e2, e1 = e * e2, e * e1, e1 * (e * eta)
    end
    return wt
end

# scratch of a task for windows with up to d counts; mn, off by prefix set: smallest count, offset of 1_S
struct HOUnitWork
    L::HOLayout
    c::Vector{Int}
    mn::Vector{Int}
    off::Vector{Int}
    id::Vector{Int}
    ts::Vector{Float64}
    e::Vector{Float64}
end
HOUnitWork(d::Int) = HOUnitWork(HOLayout(), zeros(Int, d), zeros(Int, 1 << (d - 1)), zeros(Int, 1 << (d - 1)),
    collect(1:(1 << d)), zeros(1 << d), zeros(1 << d))

# the term b_l P(y - l 1_S), v = P(y - l 1_S), of the first derivatives; e[1]: d2/d eta2, e[S + 1]: d2/d eta d theta_S
@inline function ho_first!(::Val{GP}, g, e, id, th, wt, S, l, v) where {GP}
    @inbounds begin
        g[id[S + 1]] += wt.b[l] * v
        if GP
            g[1] += th[S + 1] * wt.b1[l] * v
            e[S + 1] += wt.b1[l] * v
            e[1] += th[S + 1] * wt.b2[l] * v
        end
    end
    return nothing
end
# m: the sums over the steps l of S and k of R of P(y - l 1_S - k 1_R) times b_l b_k, b_l b'_k, b'_l b_k, b'_l b'_k
@inline function ho_second!(::Val{GP}, G, e, id, th, S, R, m::NTuple{4, Float64}) where {GP}
    @inbounds begin
        G[id[S + 1], id[R + 1]] = G[id[R + 1], id[S + 1]] = m[1]
        if GP
            e[S + 1] += th[R + 1] * m[2]
            S != R && (e[R + 1] += th[S + 1] * m[3])
            e[1] += (S != R ? 2.0 : 1.0) * th[S + 1] * th[R + 1] * m[4]
        end
    end
    return nothing
end

"""
    ho_unit!(Val(gp), L, po, r, K, th, wt, P, wk, deriv, g, G)

log P(y) of the window y with the prefix offset po and the last count r, from the filled table P; deriv >= 1: its gradient
g, deriv = 2: and Hessian G (n x n, n = 2^d) in eta (index 1; GP only) and the rates theta_S (index S + 1). With

    dP(y)/d theta_S = sum_k b_k P(y - k 1_S),   dP(y)/d eta = sum_S theta_S sum_k b'_k P(y - k 1_S)

(k from 1 to the smallest count of y in S) the derivatives are sums over cells below y, the second ones by the same
formulas applied to the terms of the first. wk.id[S + 1]: index in g and G of the set S (the coordinates of the table
can be in another order than those of the caller).
"""
function ho_unit!(gpv::Val{GP}, L::HOLayout, po::Int, r::Int, K::Int, th::Vector{Float64}, wt::HOWeights,
        P::Vector{Float64}, wk::HOUnitWork, deriv::Int, g::Vector{Float64}, G::Matrix{Float64}) where {GP}
    pd, half = L.pd, 1 << L.pd
    b, b1 = wt.b, wt.b1
    id, mn, off, e = wk.id, wk.mn, wk.off, wk.e
    @inline cell(q) = first(ho_run(L, q)) + r + 1     # column r of the run of the prefix q
    y = cell(po)
    Y = P[y]
    lv = Y > 0 ? log(Y) : -Inf
    deriv == 0 && return lv
    fill!(g, 0.0)
    deriv > 1 && fill!(G, 0.0)
    Y > 0 || return lv                           # (not finite: the caller rejects the point)
    c = ho_decode!(L, po, wk.c)
    ho_set_offsets!(off, L)
    mn[1] = typemax(Int)
    for A in 1:(half - 1)
        mn[A + 1] = min(mn[(A & (A - 1)) + 1], c[trailing_zeros(A) + 1])
    end
    fill!(e, 0.0)
    mr = min(r, K)
    @inbounds for l in 1:mr
        ho_first!(gpv, g, e, id, th, wt, half, l, P[y - l])
    end
    @inbounds for A in 1:(half - 1), l in 1:min(mn[A + 1], K)
        q = cell(po - l * off[A + 1])
        ho_first!(gpv, g, e, id, th, wt, A, l, P[q])
        l <= r && ho_first!(gpv, g, e, id, th, wt, A | half, l, P[q - l])
    end
    if deriv > 1
        z4 = (0.0, 0.0, 0.0, 0.0)
        # S = {last}; R = {last}, or R = A and A + last
        m = z4
        @inbounds for k in 1:min(r - 1, K)
            u = v = 0.0
            @simd for l in 1:min(r - k, K)
                u += b[l] * P[y - k - l]
                GP && (v += b1[l] * P[y - k - l])
            end
            m = m .+ (b[k] * u, b1[k] * u, b[k] * v, b1[k] * v)
        end
        ho_second!(gpv, G, e, id, th, half, half, m)
        @inbounds for A in 1:(half - 1)
            m0 = m1 = z4
            for k in 1:min(mn[A + 1], K)
                q = cell(po - k * off[A + 1])
                u0 = v0 = u1 = v1 = 0.0
                ml = max(min(r - k, K), 0)
                @simd for l in 1:ml
                    u0 += b[l] * P[q - l]
                    u1 += b[l] * P[q - k - l]
                    if GP
                        v0 += b1[l] * P[q - l]
                        v1 += b1[l] * P[q - k - l]
                    end
                end
                @simd for l in (ml + 1):mr
                    u0 += b[l] * P[q - l]
                    GP && (v0 += b1[l] * P[q - l])
                end
                m0 = m0 .+ (b[k] * u0, b1[k] * u0, b[k] * v0, b1[k] * v0)
                m1 = m1 .+ (b[k] * u1, b1[k] * u1, b[k] * v1, b1[k] * v1)
            end
            ho_second!(gpv, G, e, id, th, half, A, m0)
            ho_second!(gpv, G, e, id, th, half, A | half, m1)
        end
        # (S, R) = (A, B), (A, B + last), (A + last, B), (A + last, B + last): the entries 1..4 below
        @inbounds for A in 1:(half - 1), B in A:(half - 1)
            free, both = min(K, mn[(B & ~A) + 1]), mn[(A & B) + 1]
            (mn[A + 1] == 0 || free < 1 || both < 2) && continue
            bb = bd = db = dd = z4
            for l in 1:min(K, mn[A + 1], both - 1)
                q = po - l * off[A + 1]
                u = v = z4
                for k in 1:min(free, both - l)
                    z = cell(q - k * off[B + 1])
                    x = (P[z], k <= r ? P[z - k] : 0.0, l <= r ? P[z - l] : 0.0, k + l <= r ? P[z - k - l] : 0.0)
                    u = u .+ b[k] .* x
                    GP && (v = v .+ b1[k] .* x)
                end
                bb = bb .+ b[l] .* u
                if GP
                    bd = bd .+ b[l] .* v
                    db = db .+ b1[l] .* u
                    dd = dd .+ b1[l] .* v
                end
            end
            S, R = (A, A, A | half, A | half), (B, B | half, B, B | half)
            for i in 1:4
                i == 3 && A == B && continue
                ho_second!(gpv, G, e, id, th, S[i], R[i], (bb[i], bd[i], db[i], dd[i]))
            end
        end
    end
    iv = 1 / Y
    g .*= iv
    if deriv > 1
        for S in eachindex(e)
            G[id[S], 1] = G[1, id[S]] = e[S]
        end
        @inbounds for R in eachindex(g)
            @simd for S in eachindex(g)
                G[S, R] = G[S, R] * iv - g[S] * g[R]
            end
        end
    end
    return lv
end

# Derivatives of log P(y; theta) - log P0(lags; m) - N theta_top, m_T = theta_T + theta_{T + top}, in eta and theta:
# (g, G) holds those of the first term and receives the result, (g0, G0) those of the second one in eta and m.
function ho_minus_lags!(top::Int, N::Int, deriv::Int, g0, G0, g, G)
    g[top + 1] -= N                              # (the rate that no lag has)
    @inbounds for S in 0:(2 * top - 1)
        S == top && continue
        s = S & (top - 1)
        g[S + 1] -= g0[s + 1]
        deriv > 1 || continue
        @simd for t in 1:top
            G[t, S + 1] -= G0[t, s + 1]
        end
        @simd for t in 2:top
            G[top + t, S + 1] -= G0[t, s + 1]
        end
    end
    return nothing
end

# ------------------------------------------------------------------ link, rates: derivatives
function ho_link_deriv(link::AbstractString)
    link == "log" && return exp
    link == "identity" && return x -> one(x)
    link == "relu" && return x -> x > 0 ? one(x) : zero(x)
    link == "softplus" && return x -> 1 / (1 + exp(-x))
    throw(ArgumentError("Unknown link function: $link"))
end

# the scaled unit rates are affine in alpha: (1 - sum(alpha)) c = b + A alpha (ho_rates with mean = true)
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
    buf::Vector{Vector{Float64}}         # tables
end
HOEngine(prob::HOProblem) = HOEngine(prob, prob.win[:, 1:prob.p], -1, HOLayout(), HOLayout(), -1, nothing, nothing,
    HOUnit[], nothing, Vector{Float64}[])

function ho_ensure_units!(eng::HOEngine, xreg::Union{Nothing, AbstractMatrix{<:Real}})
    if isempty(eng.units) || !isequal(eng.x, xreg)
        eng.x = xreg === nothing ? nothing : Matrix{Float64}(xreg)
        eng.units = ho_units(eng.prob, eng.x)
    end
    return eng.units
end

# the first n tables, with at least len(i) cells
function ho_buffers!(len, eng::HOEngine, n::Int)
    while length(eng.buf) < n
        push!(eng.buf, Float64[])
    end
    for i in 1:n
        length(eng.buf[i]) < len(i) && (eng.buf[i] = Vector{Float64}(undef, len(i)))
    end
    return eng.buf
end

function ho_ensure_shared!(eng::HOEngine, Ke::Int)
    eng.builtK == Ke && return eng
    eng.builtK = -1
    p = eng.prob.p
    eng.L1 = ho_layout(p + 1, eng.prob.win, Ke, p; deriv = true)
    eng.L0 = ho_layout(p, eng.lag, Ke, p; deriv = true, extra = ho_layout_bytes(eng.L1) + 8.0 * eng.L1.ncells)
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

# ------------------------------------------------------------------ likelihood from the tables
# Sums over terms (a window with its rate lambda_t = link(m_t), m_t = x_t' beta, or the whole series with a constant
# rate) of the log-likelihood and its derivatives in eta (index 1), the unit rates c_S (index S + 1) and beta; the
# component rates of a term are theta_S = lambda c_S.
mutable struct HOSums
    val::Float64
    const g::Vector{Float64}
    const H::Matrix{Float64}
    const gb::Vector{Float64}
    const Hb::Matrix{Float64}
    const Hc::Matrix{Float64}    # d2 / dc dbeta
    const q::Vector{Float64}
end
function HOSums(n::Int, nb::Int, deriv::Int)
    z(level, dims...) = zeros(ifelse.(deriv >= level, dims, 0))
    return HOSums(0.0, z(1, n), z(2, n, n), z(1, nb), z(2, nb, nb), z(2, n, nb), z(2, n))
end

# adds the term with the derivatives (gt, Gt) in (eta, theta); l1, l2: lambda', lambda'' in m; X[row, :]: covariates
function ho_add!(s::HOSums, lam::Float64, l1::Float64, l2::Float64, c::Vector{Float64}, gt::Vector{Float64},
        Gt::Matrix{Float64}, X::AbstractMatrix{<:Real}, row::Int, deriv::Int)
    n, nb, q = length(s.g), length(s.gb), s.q
    d1 = 0.0
    s.g[1] += gt[1]
    @inbounds for S in 2:n
        s.g[S] += lam * gt[S]
        d1 += c[S] * gt[S]
    end
    for j in 1:nb
        s.gb[j] += X[row, j] * l1 * d1
    end
    deriv > 1 || return nothing
    fill!(q, 0.0)
    s.H[1, 1] += Gt[1, 1]
    @inbounds for S in 2:n                       # q = Gt c (Gt is symmetric)
        cs, ll = c[S], lam * lam
        s.H[1, S] += lam * Gt[1, S]
        s.H[S, 1] += lam * Gt[1, S]
        @simd for R in 1:n
            q[R] += cs * Gt[R, S]
        end
        @simd for R in 2:n
            s.H[R, S] += ll * Gt[R, S]
        end
    end
    r = 0.0
    @inbounds for S in 2:n
        r += c[S] * q[S]
    end
    @inbounds for j in 1:nb
        xj = X[row, j]
        s.Hc[1, j] += xj * l1 * q[1]
        @simd for S in 2:n
            s.Hc[S, j] += xj * (l1 * (gt[S] + lam * q[S]))
        end
        for k in 1:nb
            s.Hb[k, j] += xj * X[row, k] * (l1 * l1 * r + l2 * d1)
        end
    end
    return nothing
end

# log P summed over the distinct windows of the shared table of L, with the derivatives in (eta, theta)
function ho_shared_sums(gpv::Val, L::HOLayout, th::Vector{Float64}, wt::HOWeights, K::Int, P::Vector{Float64}, deriv::Int,
        nthreads::Int)
    ho_fill_shared!(L, th, wt.w, K, P, nthreads)
    n, nw = 1 << L.d, length(L.wcell)
    nblk = min(nw, HO_BLOCKS)
    v = zeros(nblk)
    g = zeros(n, nblk)
    G = zeros(n * n, deriv > 1 ? nblk : 1)
    nt = deriv > 1 ? ho_term_threads(nblk, Float64(nw) * n * n, HO_UNIT_THREAD_WORK, nthreads) : 1
    ho_tasks(() -> (HOUnitWork(L.d), zeros(n), zeros(n, n)), nblk, nt) do (wk, gu, Gu), k
        for i in ho_block(k, nw)
            st, _ = ho_run(L, L.wpo[i])
            v[k] += L.wcnt[i] * ho_unit!(gpv, L, L.wpo[i], L.wcell[i] - st, K, th, wt, P, wk, deriv, gu, Gu)
            deriv > 0 && (@view(g[:, k]) .+= L.wcnt[i] .* gu)
            deriv > 1 && (@view(G[:, k]) .+= L.wcnt[i] .* vec(Gu))
        end
    end
    total(x) = (s = x[:, 1]; foreach(k -> s .+= @view(x[:, k]), 2:size(x, 2)); s)
    return (foldl(+, v), total(g), reshape(total(G), n, n))
end

# log P of the window i of W for the component rates th, with its derivatives
function ho_window_unit!(gpv::Val, W::HOWinSet, i::Int, K::Int, th::Vector{Float64}, wt::HOWeights, P::Vector{Float64},
        wk::HOUnitWork, deriv::Int, g::Vector{Float64}, G::Matrix{Float64})
    d = size(W.y, 1)
    a, b = 1 << (W.from[i] - 1), 1 << (d - 1)
    for S in 0:((1 << d) - 1)                    # the places from[i] and d changed
        R = iszero(S & a) == iszero(S & b) ? S : S ⊻ (a | b)
        wk.id[S + 1] = R + 1
        wk.ts[S + 1] = th[R + 1]
    end
    ho_window_fill!(wk.L, W, i, K, wk.ts, wt.w, P, wk.off, wk.c)
    return ho_unit!(gpv, wk.L, wk.L.npref - 1, wk.L.rl - 1, K, wk.ts, wt, P, wk, deriv, g, G)
end

# component rates of the windows and of the lag windows (margins)
function ho_theta!(th::Vector{Float64}, m::Vector{Float64}, lam::Float64, c::Vector{Float64})
    top = length(m)
    th .= lam .* c
    for T in 2:top
        m[T] = th[T] + th[top + T]
    end
    return nothing
end

"""
    ho_table_nll(Val(gp), eng, q, xreg, lf, ldf, coord, deriv, nthreads)

Negative log-likelihood from the tables of the recursion (lf, ldf: link and its derivative; coord as in ho_unit_rates);
deriv >= 1: its gradient, deriv = 2: and Hessian (not for coord = :box). One pass over the tables gives all of them (ho_unit!). The terms are summed in blocks that do
not depend on the number of threads, and so does the result.
"""
function ho_table_nll(gpv::Val{GP}, eng::HOEngine, q::Vector{Float64}, xreg, lf::F1, ldf::F2, coord::Symbol, deriv::Int,
        nthreads::Int) where {GP, F1, F2}
    prob = eng.prob
    p, np = prob.p, length(q)
    nU, top, nth = (1 << p) - 1, 1 << p, 2 << p
    cov = xreg !== nothing
    ia = (cov ? 0 : 1) .+ (1:nU)
    ie = last(ia) + 1
    ib = cov ? ((last(ia) + GP + 1):np) : (1:1)  # beta or the constant rate
    nb = length(ib)
    K = GP ? max(prob.K, 1) : 1
    c = ho_unit_rates(q[ia], p, coord)
    wt = HOWeights(GP ? q[ie] : 0.0, K)
    nterms = size(prob.win, 1)
    tot = HOSums(nth, nb, deriv)
    if !cov
        ho_ensure_shared!(eng, K)
        L1, L0 = eng.L1, eng.L0
        ho_check_limit(ho_layout_bytes(L1) + ho_layout_bytes(L0) + 8.0 * (L1.ncells + L0.ncells) + 1e7, p)
        buf = ho_buffers!(i -> (L1.ncells, L0.ncells)[i], eng, 2)
        th, m = zeros(nth), zeros(top)
        ho_theta!(th, m, q[1], c)
        v1, g, G = ho_shared_sums(gpv, L1, th, wt, K, buf[1], deriv, nthreads)
        v0, g0, G0 = ho_shared_sums(gpv, L0, m, wt, K, buf[2], deriv, nthreads)
        tot.val = v1 - v0 - nterms * th[top + 1]
        if deriv > 0
            ho_minus_lags!(top, nterms, deriv, g0, G0, g, G)
            ho_add!(tot, q[1], 1.0, 0.0, c, g, G, ones(1, 1), 1, deriv)
        end
    else
        ho_ensure_windows!(eng, K)
        W1, W0 = eng.W1::HOWinSet, eng.W0::HOWinSet
        # every task holds the tables of one window; fewer tasks if they do not fit under the cap
        nblk = min(nterms, HO_BLOCKS)
        fixed = ho_winset_bytes(W1) + ho_winset_bytes(W0) + 1e7 + 8.0 * HO_BLOCKS * (nth + nb) * (nth + nb + 1.0)
        per_thread = 8.0 * (W1.maxcells + W0.maxcells) + 5.0 * (W1.maxnpref + W0.maxnpref)
        nt = max(1, min(ho_term_threads(nblk, W1.totcells + W0.totcells, HO_WIN_THREAD_CELLS, nthreads),
            floor(Int, min(1e4, (HO_MEM_LIMIT[] - fixed) / per_thread))))
        ho_check_limit(fixed + nt * per_thread, p)
        buf = ho_buffers!(i -> isodd(i) ? W1.maxcells : W0.maxcells, eng, 2 * nt)
        tid = Threads.Atomic{Int}(0)
        blk = [HOSums(nth, nb, deriv) for _ in 1:nblk]
        beta = q[ib]
        scratch() = (2 * Threads.atomic_add!(tid, 1), HOUnitWork(p + 1), HOUnitWork(p), zeros(nth), zeros(top),
            zeros(nth), zeros(top), zeros(nth, nth), zeros(top, top))
        ho_tasks(scratch, nblk, nt) do (t, w1, w0, th, m, g, g0, G, G0), k
            for i in ho_block(k, nterms)
                mt = 0.0
                for j in 1:nb
                    mt += xreg[p + i, j] * beta[j]
                end
                lam = lf(mt)
                if !(lam > 0 && isfinite(lam))   # not in the model (identity link)
                    blk[k].val = -Inf
                    return
                end
                ho_theta!(th, m, lam, c)
                blk[k].val += ho_window_unit!(gpv, W1, i, K, th, wt, buf[t + 1], w1, deriv, g, G) -
                              ho_window_unit!(gpv, W0, i, K, m, wt, buf[t + 2], w0, deriv, g0, G0) - th[top + 1]
                deriv > 0 || continue
                ho_minus_lags!(top, 1, deriv, g0, G0, g, G)
                ho_add!(blk[k], lam, ldf(mt), ForwardDiff.derivative(ldf, mt), c, g, G, xreg, p + i, deriv)
            end
        end
        for b in blk
            tot.val += b.val
            for f in (:g, :H, :gb, :Hb, :Hc)
                getfield(tot, f) .+= getfield(b, f)
            end
        end
    end
    deriv == 0 && return (value = -tot.val, gradient = nothing, hessian = nothing)
    grad = zeros(np)
    isfinite(tot.val) || return (value = -tot.val, gradient = grad, hessian = deriv > 1 ? fill(NaN, np, np) : nothing)
    # from c to alpha: c = b + A alpha (mean), or (b + A alpha) / (1 - sum(alpha)) with d c / d alpha_i = (A_i + c) / (1 - s),
    # d2 c / d alpha_i d alpha_j = (A_i + A_j + 2 c) / (1 - s)^2
    A = HO_AMAT[p]
    si = coord === :nat ? 1 / (1 - sum(q[ia])) : 1.0
    J = coord === :box ? ForwardDiff.jacobian(u -> ho_rates_flow(u, p), q[ia]) : coord === :mean ? A : (A .+ c) .* si
    grad[ia] = -(J' * tot.g)
    grad[ib] = -tot.gb
    GP && (grad[ie] = -tot.g[1])
    deriv == 1 && return (value = -tot.val, gradient = grad, hessian = nothing)
    H = zeros(np, np)
    HJ = tot.H * J
    H[ia, ia] = J' * HJ
    if coord === :nat
        a = A' * tot.g .+ dot(c, tot.g)
        H[ia, ia] .+= (a .+ a') .* si^2
    end
    H[ib, ia] = tot.Hc' * J
    H[ia, ib] = H[ib, ia]'
    H[ib, ib] = tot.Hb
    if GP
        H[ie, ia] = H[ia, ie] = HJ[1, :]
        H[ie, ib] = H[ib, ie] = tot.Hc[1, :]
        H[ie, ie] = tot.H[1, 1]
    end
    return (value = -tot.val, gradient = grad, hessian = (H .+ H') ./ -2)
end

# ------------------------------------------------------------------ orders 1 and 2 without tables
# covariate path: the sum of the log-likelihood terms with gradient pieces. The terms are the units of windows with the
# same covariate row. q may have one more entry, a shift added to every linear
# predictor x_t' beta; gs has the derivatives of the terms with respect to their linear predictors
function ho_cov_eval(eng::HOEngine, q::AbstractVector{S}, gp::Bool, xreg::AbstractMatrix{<:Real}, link::AbstractString,
        c::Vector{S}, eta::S, wantg::Bool, nthreads::Int, o_beta::Int) where {S <: Real}
    prob = eng.prob
    p = prob.p
    nth = 2 << p
    units = ho_ensure_units!(eng, xreg)
    nterms = length(units)
    row(i) = units[i].row
    lf, ldf = ho_link(link), ho_link_deriv(link)
    nb = size(xreg, 2)
    beta = q[(o_beta + 1):(o_beta + nb)]
    shift = length(q) > o_beta + nb ? q[end] : zero(S)
    sz = sizeof(S)
    cost = Float64[ho_unit_cells(u, p, gp) for u in units]
    wcells = sum(cost)
    per_thread = 8.0 * sz * (prob.K + 1) * (prob.K + 1 + 2 * O12_PAD)
    fixed = sz * nterms * (nth + 6.0) + 1e6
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
        wk = HOWork12{S}(prob.K, eta)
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
            vt[i], et[i] = o12_loglik!(wk, p, gp, units[i], th, eta, wantg, gth)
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

# negative log-likelihood and, with wantg, its gradient; q with the shift of
# ho_cov_eval as an extra last entry: the gradient has the derivatives in the linear predictors behind the parameters
function ho_nll_grad(eng::HOEngine, q::AbstractVector{S}, gp::Bool, xreg, link::AbstractString, coord::Symbol,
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
    c = ho_unit_rates(alpha, p, coord)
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
        val, geta = o12_loglik!(HOWork12{S}(prob.K, eta), p, gp, only(ho_ensure_units!(eng, nothing)), theta, eta, wantg, gth)
        if wantg
            for m in 1:(nth - 1)
                gc[m + 1] = lam * gth[m + 1]
                glam += c[m + 1] * gth[m + 1]
            end
        end
    else
        val, gc, gbeta, geta, gs = ho_cov_eval(eng, q, gp, xreg, link, c, eta, wantg, nthreads, o)
        length(q) == o + length(gbeta) && empty!(gs)
        isinf(ho_value(val)) && return (S(Inf), wantg ? zeros(S, o + length(gbeta) + length(gs)) : nothing)
    end
    wantg || return (-val, nothing)
    grad = zeros(S, max(o + length(gbeta) + length(gs), length(q)))
    cov || (grad[1] = -glam)
    J = coord === :box ? ForwardDiff.jacobian(u -> ho_rates_flow(u, p), alpha) :
        coord === :mean ? HO_AMAT[p] : (HO_AMAT[p] .+ c) .* (1 / (1 - sum(alpha)))
    grad[(o_blk + 1):(o_blk + nU)] = -(J' * gc)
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
# tangents per pass: the least estimated time (relative time per tangent, measured in C++: 2.4 with one, 0.92 with 5,
# 0.8 with 9). 5 and 9: with covariates the models have 2^p (Poisson) or 2^p + 1 (GP) tangents
ho_hess_nt(n::Int) = argmin(nt -> (nt == 1 ? 2.4 : nt == 5 ? 0.92 : 0.8) * nt * cld(n, nt), (1, 5, 9))

# With covariates beta enters q_t only through the linear predictor m_t = x_t' beta: one tangent, the common shift of all
# m_t, gives the derivatives h_t of the scores d(-log q_t) / d m_t, so that H_beta,beta = sum_t h_t x_t x_t'. The columns
# of beta are rows of the other columns: the number of tangents does not depend on the number of covariates.
function ho_hess_blocks(::Val{NT}, eng::HOEngine, q::Vector{Float64}, gp, xreg, link, coord, nthreads::Int, tc::Int) where {NT}
    n = length(q)
    nb = xreg === nothing ? 0 : size(xreg, 2)
    o = n - nb                                  # directions 1..o: the parameters before beta; o + 1: the shift
    nd = o + (xreg !== nothing)
    nblk = cld(nd, NT)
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
            _, gd = ho_nll_grad(eng, qd, gp, xreg, link, coord, true, inner)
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
                    r = eng.units[i - n].row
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
    ho_eval(prob, q, gp; xreg = nothing, link = "log", mean = false, box = false, grad = :gradient, nthreads = Threads.nthreads())

Negative log-likelihood of the order-p model at q = [lambda] alpha [eta] [beta] (natural coefficients; see
ho_negloglik) with its exact gradient and, for grad = :hessian, Hessian. prob is an HOEngine (or an HOProblem, then the
table structures are built for this call only). grad is :none, :gradient or :hessian. Returns (value, gradient,
hessian); fields not asked for are nothing. box = true: q has the fractions u_T in place of alpha (no Hessian). The result does not depend on nthreads. A nonpositive lambda_t gives the
value Inf and a zero gradient.
"""
function ho_eval(eng::HOEngine, q::AbstractVector{<:Real}, gp::Bool; xreg::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        link::AbstractString = "log", mean::Bool = false, box::Bool = false, grad::Symbol = :gradient,
        nthreads::Int = Threads.nthreads())
    grad in (:none, :gradient, :hessian) || throw(ArgumentError("grad must be :none, :gradient or :hessian"))
    box && grad == :hessian && throw(ArgumentError("ho_eval: no Hessian in the box coordinates"))
    coord = box ? :box : mean ? :mean : :nat
    p = eng.prob.p
    nU = (1 << p) - 1
    cov = xreg !== nothing
    nfix = (cov ? 0 : 1) + nU + (gp ? 1 : 0)
    length(q) == (cov ? nfix + size(xreg, 2) : nfix) || throw(ArgumentError("ho_eval: wrong number of parameters"))
    cov && size(xreg, 1) < size(eng.prob.win, 1) + p && throw(ArgumentError("ho_eval: xreg has fewer rows than data"))
    qv = Float64.(q)
    if !ho_direct(p, gp, cov)
        deriv = grad == :none ? 0 : grad == :gradient ? 1 : 2
        return ho_table_nll(Val(gp), eng, qv, xreg, ho_link(link), ho_link_deriv(link), coord, deriv, nthreads)
    end
    val, g = ho_nll_grad(eng, qv, gp, xreg, link, coord, grad != :none, nthreads)
    grad == :none && return (value = val, gradient = nothing, hessian = nothing)
    grad == :gradient && return (value = val, gradient = g, hessian = nothing)
    isinf(val) && return (value = val, gradient = g, hessian = fill(NaN, length(qv), length(qv)))
    n = length(qv)
    NT = ho_hess_nt(cov ? nfix + 1 : n)
    tc = cov ? 1 : min(cld(n, NT), nthreads)
    Hc = NT == 9 ? ho_hess_blocks(Val(9), eng, qv, gp, xreg, link, coord, nthreads, tc) :
         NT == 5 ? ho_hess_blocks(Val(5), eng, qv, gp, xreg, link, coord, nthreads, tc) :
         ho_hess_blocks(Val(1), eng, qv, gp, xreg, link, coord, nthreads, tc)
    return (value = val, gradient = g, hessian = (Hc .+ Hc') ./ 2)
end

ho_eval(prob::HOProblem, q::AbstractVector{<:Real}, gp::Bool; kwargs...) = ho_eval(HOEngine(prob), q, gp; kwargs...)
