# Orders 1 and 2 without recursion tables: the log-likelihood with its gradient, and the law of the carried-over part
# at order 2. Port of order12.h of the R package coconots.
#
# p(k; th) = th (th + k eta)^(k-1) exp(-k eta) / k!, p(0; th) = 1 (Poisson: eta = 0) is the unscaled pmf of a
# component, * the convolution; rates by mask (position mask + 1; bit j-1 <-> element j of the window).
#
# Order 1, window (y, x); th_1 = th_2 = lambda, b = th_3:
#   q = exp(-lambda) sum_s p(y-s; lambda) p(x-s; lambda) p(s; b) / p(y; lambda + b).
# Order 2, window (y0, y1, x); th_1 = th_4 = lambda, th_3 = th_6 = b1, zeta = th_2, b2 = th_5, b3 = th_7,
# m1 = lambda + b2 (= zeta + b1), m3 = b1 + b3. The window is reversible in time: with c = min(x, y0),
# a = max(x, y0), m = y1
#   q = exp(-lambda) P3 / P2,   P2 = sum_s p(y0-s; m1) p(y1-s; m1) p(s; m3)   (the sum of order 1),
#   P3 = sum_{A=0}^{c} sum_B U_A[B] V_{a-A}[m-B],   U_A = K_A * M_{c-A},   V_n = M_n * p(.; zeta),
#   K_A[e] = p(e; b3) p(A-e; b2),   M_n[j] = p(j; b1) p(n-j; lambda),
# cubic in the counts where the recursion takes n^4 terms (Poisson: quadratic, see o12_pois_window!). All sums have
# nonnegative terms. The derivative with respect to a rate of two masks is put into one of them (order 1: 2,
# order 2: 4 and 6), 0 into the other. The number type is Float64, or a ForwardDiff dual for the Hessian.

# ------------------------------------------------------------------ windows
struct HOWindow            # order 2: (c, a, m) as above; order 1: the lag m = y (denominator); n: multiplicity
    c::Int
    a::Int
    m::Int
    n::Int
end
struct HOPair              # order 2: the unordered lag pair (denominator); order 1: the unordered window
    lo::Int
    hi::Int
    n::Int
end
# windows with the same rates: all of them (constant rate), or those of the time points with the same covariate row
struct HOUnit
    row::Int               # row of xreg
    w::Vector{HOWindow}    # sorted by c
    d::Vector{HOPair}
    sn::Int                # sum of all counts of the windows, of those without x_t; largest count
    sd::Int
    top::Int
end

function ho_units(prob::HOProblem, xreg::Union{Nothing, Matrix{Float64}})
    p, win = prob.p, prob.win
    # rows equal up to rounding (2^-36 of the median size of the entries of the column in the rows used, without zeros, exact
    # or up to rounding; not of the largest one, which can be a code for a missing value): sin(2 pi t / 12) at t = 1, 13, ...
    # differs in the last bits
    function typical(x)
        x = sort!(filter!(>(0), abs.(x)))
        isempty(x) && return 1.0
        filter!(>=(1e-12 * x[3 * length(x) ÷ 4 + 1]), x)
        return x[length(x) ÷ 2 + 1]
    end
    typ = xreg === nothing ? Float64[] : [typical(xreg[p .+ axes(win, 1), j]) for j in axes(xreg, 2)]
    seen = Dict{Vector{Float64}, Int}()
    members = Vector{Int}[]
    for i in axes(win, 1)
        u = get!(seen, xreg === nothing ? Float64[] : round.(xreg[p + i, :] ./ typ .* 2.0^36) .+ 0.0) do   # + 0.0: no -0
            push!(members, Int[])
            length(members)
        end
        push!(members[u], i)
    end
    return map(members) do idx
        nw, nd = Dict{NTuple{3, Int}, Int}(), Dict{NTuple{2, Int}, Int}()
        for i in idx
            y0, y1, x = win[i, 1], win[i, p], win[i, p + 1]
            kw = p == 1 ? (0, 0, y0) : (minmax(x, y0)..., y1)
            kd = p == 1 ? minmax(y0, x) : minmax(y0, y1)
            nw[kw] = get(nw, kw, 0) + 1
            nd[kd] = get(nd, kd, 0) + 1
        end
        HOUnit(p + first(idx), [HOWindow(k..., nw[k]) for k in sort!(collect(keys(nw)))],
            [HOPair(k..., nd[k]) for k in sort!(collect(keys(nd)))], sum(@view win[idx, :]), sum(@view win[idx, 1:p]),
            maximum(@view win[idx, :]))
    end
end

# work of a unit in cells of the recursion tables (about 30 ns each)
function ho_unit_cells(un::HOUnit, p::Int, gp::Bool)
    s = 0.0
    for v in un.w
        s += p == 1 ? 2 + 0.1 * v.m :
             gp ? 5 + 0.007 * (v.c + 4) * (min(v.c, v.m) + 4) * (max(v.a, v.m) + 4) : 1 + 0.02 * (v.c + 4) * (v.m + 4)
    end
    return s
end

# orders 1 and 2 without tables; Poisson with a constant rate: the table shared by all windows is faster
ho_direct(p::Int, gp::Bool, cov::Bool) = p <= 2 && (gp || cov)

# ------------------------------------------------------------------ workspace and convolutions
const O12_PAD = 8          # zeros on both sides of a padded array (at least the block size - 1)

# workspace of one task for counts up to K at one value of eta
struct HOWork12{S <: Real}
    p::Matrix{S}           # p(k; th) at [k + 1, rate], its derivatives in th and eta, its adjoint
    pt::Matrix{S}
    pe::Matrix{S}
    bar::Matrix{S}
    zr::Vector{S}
    bz::Vector{S}
    big::Vector{S}
    lo::Vector{Int}
    hi::Vector{Int}
    # k > 2: u^(k-3) exp(-k eta) / k! = tk^2 (u sk)^(k-3), sk a power of 2, tk <= 1; as the square of
    # tk (u sk)^((k-3)/2), which leaves the range of Float64 only if the entry does; k = 1, 2: tk = exp(-k eta) / k!
    sk::Vector{Float64}
    tk::Vector{Float64}
    f::NTuple{5, Vector{Float64}}   # Poisson: tables and rows of o12_pois_window!
    E::Matrix{Float64}
    acc::Matrix{Float64}
    g::Vector{Float64}
    h::Matrix{Float64}
end
function HOWork12{S}(K::Int, eta::Real) where {S}
    e = ho_value(eta)
    sk, tk = ones(K), zeros(K)
    m, E = 1.0, 0          # k! = m 2^E
    for k in 1:K
        m, ex = frexp(m * k)
        E += ex
        f = exp(-k * e) / m
        s = k <= 3 ? 0 : floor(Int, (E - log2(f)) / (k - 3))
        sk[k] = ldexp(1.0, -s)
        tk[k] = ldexp(f, s * (k - 3) - E)
        k > 2 && (tk[k] = sqrt(tk[k]))
    end
    n = K + 1 + 2 * O12_PAD
    tab() = Matrix{S}(undef, K + 1, 7)
    return HOWork12{S}(tab(), tab(), tab(), tab(), zeros(S, n), zeros(S, n), S[], zeros(Int, K + 1), zeros(Int, K + 1), sk,
        tk, ntuple(_ -> zeros(n), 5), zeros(7, 5), zeros(3, 6), zeros(5), zeros(5, 5))
end

@inline o12_step(acc::NTuple{L, S}, x::S, g::Vector{S}, i::Int) where {L, S} =
    ntuple(l -> @inbounds(muladd(x, g[i + l - 1], acc[l])), Val(L))

@inline function o12_block!(::Val{L}, ::Val{D}, ::Val{ADD}, f::Vector{S}, fo::Int, nf::Int, g::Vector{S}, go::Int, ng::Int,
        out::Vector{S}, oo::Int, nout::Int, r::Int) where {L, D, ADD, S}
    acc = ntuple(_ -> zero(S), Val(L))
    j0, j1 = D < 0 ? (max(0, r - ng), min(nf, r + L - 1)) : (0, min(nf, ng - r))
    @inbounds for j in j0:j1
        acc = o12_step(acc, f[fo + j], g, go + r + D * j)
    end
    @inbounds for l in 1:min(L, nout - r + 1)
        out[oo + r + l - 1] = ADD ? out[oo + r + l - 1] + acc[l] : acc[l]
    end
    return nothing
end

# out[r] = (ADD: +=) sum_j f[j] g[r + D j], r = 0..nout: convolution (D = -1) or correlation (D = 1) of f[0..nf] and
# g[0..ng]; the element 0 of f, g and out is at fo, go and oo; g has O12_PAD zeros behind and (D = -1) in front
function o12_conv!(d::Val, add::Val, f::Vector{S}, fo::Int, nf::Int, g::Vector{S}, go::Int, ng::Int, out::Vector{S}, oo::Int,
        nout::Int) where {S}
    r = 0
    if S === Float64
        while nout - r >= 4
            o12_block!(Val(8), d, add, f, fo, nf, g, go, ng, out, oo, nout, r)
            r += 8
        end
    end
    while r <= nout
        o12_block!(Val(4), d, add, f, fo, nf, g, go, ng, out, oo, nout, r)
        r += 4
    end
    return nothing
end

@inline function o12_zero!(x::Vector{S}, o::Int, n::Int) where {S}
    @inbounds for i in o:(o + n - 1)
        x[i] = zero(S)
    end
    return nothing
end

# n / D without the square of 1 / D, which overflows for tiny D
o12_ratio(n::Real, D::Real) = n / D
function o12_ratio(n::Real, D::ForwardDiff.Dual{T}) where {T}
    v = ForwardDiff.value(D)
    return ForwardDiff.Dual{T}(n / v, (ForwardDiff.partials(D) / v) * (-n / v))
end

# ------------------------------------------------------------------ tables of p(k; th) and its derivatives
@inline function o12_pow(b::NTuple{L, Float64}, q::Int) where {L}
    q == 0 && return ntuple(_ -> 1.0, Val(L))
    r = b
    for i in (62 - leading_zeros(q)):-1:0
        r = r .* r
        (q >> i) & 1 == 1 && (r = r .* b)
    end
    return r
end
# value v with the derivatives a in th and b in eta
@inline o12_chain(v::Float64, a::Float64, b::Float64, ::Float64, ::Float64) = v
@inline o12_chain(v::Float64, a::Float64, b::Float64, th::D, eta::D) where {T, D <: ForwardDiff.Dual{T}} =
    ForwardDiff.Dual{T}(v, a * ForwardDiff.partials(th) + b * ForwardDiff.partials(eta))

# tables for k = 0..n[l], the entry k times rho[l]^k
function o12_tables!(wk::HOWork12{S}, th::NTuple{L, S}, eta::S, gp::Bool, n::NTuple{L, Int},
        rho::NTuple{L, Float64}) where {S, L}
    P, T, E = wk.p, wk.pt, wk.pe
    @inbounds for l in 1:L
        P[1, l], T[1, l], E[1, l] = one(S), zero(S), zero(S)
        gp && continue
        t = th[l] * rho[l]
        for k in 1:n[l]
            T[k + 1, l], E[k + 1, l] = P[k, l] * rho[l], zero(S)
            P[k + 1, l] = P[k, l] * t * (1 / k)
        end
    end
    gp || return nothing
    t, e = map(ho_value, th), ho_value(eta)
    @inbounds for k in 1:maximum(n)
        u = t .+ k * e
        if k == 1
            c = wk.tk[k] .* rho
            d = (t .* c, c, .-t .* c, map(zero, t), .-c, t .* c)
        elseif k == 2
            c = wk.tk[k] .* rho .* rho
            d = (t .* u .* c, 2 .* (t .+ e) .* c, 2 .* t .* (1 .- u) .* c, 2 .* c, 2 .* (1 .- 2 .* (t .+ e)) .* c,
                4 .* t .* (u .- 2) .* c)
        else
            b = u .* wk.sk[k] .* rho
            r = o12_pow(b, (k - 3) ÷ 2) .* wk.tk[k]
            r = r .* r .* (rho .* rho .* rho)
            iseven(k) && (r = r .* b)
            kr, v = k .* r, t .+ e
            d = (t .* (u .* u .* r), v .* (u .* kr), t .* (k .- 1 .- u) .* (u .* kr), (u .+ (k - 2) .* v) .* kr,
                (u .+ k .* v .* (k .- 2 .- u)) .* kr, k .* t .* ((k .- 1 .- u) .* (k .- 2 .- u) .- u) .* kr)
        end
        for l in 1:L
            k <= n[l] || continue
            P[k + 1, l] = o12_chain(d[1][l], d[2][l], d[3][l], th[l], eta)
            T[k + 1, l] = o12_chain(d[2][l], d[4][l], d[5][l], th[l], eta)
            E[k + 1, l] = o12_chain(d[3][l], d[5][l], d[6][l], th[l], eta)
        end
    end
    return nothing
end

# Range of a sum P of products of nonnegative table entries, by lp = log P and the log of the product of the largest
# entries: what is lost below the range of Float64 is at most about 1e-317 of that product. As p(k; th) <= exp(th), the sum
# of the rates of all factors is an upper bound of it: the first test (the probability of the window is above 1e-300).
o12_in_range(lp::Float64, ltop::Float64) = lp > ltop - 690 && isfinite(lp)
o12_log_max(P::Matrix, l::Int, n::Int) = log(maximum(ho_value, @view P[1:(n + 1), l]))   # largest entry k = 0..n of table l

# sum_i n_i log D_i over the pairs, D = sum_s p1[lo-s] p1[hi-s] p3[s] (p1, p3: the tables l1, l3; rates: twice the first rate
# and the second one), with its derivatives in the two rates and eta. NaN if terms have left the range of Float64
function o12_pairs(d::Vector{HOPair}, wk::HOWork12{S}, l1::Int, l3::Int, rates::Float64, wantg::Bool) where {S}
    P, T, E = wk.p, wk.pt, wk.pe
    val = g1 = g3 = ge = zero(S)
    for q in d
        D = a1 = a3 = ae = zero(S)
        @inbounds for s in 0:(q.lo)
            i, j = q.lo - s + 1, q.hi - s + 1
            f, g, k = P[i, l1], P[j, l1], P[s + 1, l3]
            fg = f * g
            D = muladd(fg, k, D)
            wantg || continue
            fk, gk = f * k, g * k
            a1 = muladd(T[i, l1], gk, muladd(T[j, l1], fk, a1))
            a3 = muladd(T[s + 1, l3], fg, a3)
            ae = muladd(E[i, l1], gk, muladd(E[j, l1], fk, muladd(E[s + 1, l3], fg, ae)))
        end
        lD = ho_value(log(D))
        if !o12_in_range(lD, rates) && ho_value(D) != 0 && !o12_in_range(lD, 2 * o12_log_max(P, l1, q.hi) + o12_log_max(P, l3, q.lo))
            return S(NaN), g1, g3, ge
        end
        val += q.n * log(D)
        wantg || continue
        f = o12_ratio(q.n, D)
        g1 += a1 * f
        g3 += a3 * f
        ge += ae * f
    end
    return val, g1, g3, ge
end

# Scaling of the tables, for means far above the counts or rates close to 0, whose entries p(k; th) or products of them leave
# the range of Float64. The entries k of a component that belongs to s elements of the window times rho^(s k) give every
# term of a window or lag sum the same factor rho^(sum of its counts). The power of 2 rho with a mean count of about y, c the
# rates of the components of one count by s:
function o12_scale(c1::Float64, c2::Float64, c3::Float64, y::Float64)
    r = 1.0
    (c1 > 1e-150 && c2 >= 0 && c3 >= 0 && isfinite(c1 + c2 + c3)) || return r   # (1e-150: range of the derivatives)
    count(r) = r * (c1 + r * (c2 + r * c3))
    while count(r) > y
        r /= 2
    end
    while count(2 * r) <= y
        r *= 2
    end
    return r
end

# ------------------------------------------------------------------ order 1
# rho: scaling of the sums in the numerator and in the denominator of q (1: none); its factors stay in the result
function o12_one!(wk::HOWork12{S}, un::HOUnit, th::Vector{S}, eta::S, gp::Bool, rho::NTuple{2, Float64}, wantg::Bool,
        gth::Vector{S}) where {S}
    o12_tables!(wk, (th[3], th[4], th[3] + th[4]), eta, gp,
        (maximum(q -> q.hi, un.d), maximum(q -> q.lo, un.d), last(un.w).m), (rho[1], rho[1]^2, rho[2]))
    val, g1, g3, ge = o12_pairs(un.d, wk, 1, 2, rho[1] == 1 ? ho_value(2 * th[3] + th[4]) : Inf, wantg)
    gm = zero(S)
    nt = 0
    for v in un.w
        P = wk.p[v.m + 1, 3]
        nt += v.n
        val -= v.n * log(P)
        wantg || continue
        f = o12_ratio(v.n, P)
        gm += f * wk.pt[v.m + 1, 3]
        ge -= f * wk.pe[v.m + 1, 3]
    end
    if wantg
        fill!(gth, zero(S))
        gth[3] = g1 - gm - nt
        gth[4] = g3 - gm
    end
    return val - nt * th[3], ge
end

# ------------------------------------------------------------------ order 2, Generalized Poisson
# x[o + j] = P[j, a] P[n - j, b], j = 0..nf, with zeros behind; and its adjoint
@inline function o12_mix!(x::Vector{S}, o::Int, P::Matrix{S}, a::Int, b::Int, n::Int, nf::Int) where {S}
    @inbounds for j in 0:nf
        x[o + j] = P[j + 1, a] * P[n - j + 1, b]
    end
    o12_zero!(x, o + nf + 1, O12_PAD - 1)
    return nothing
end
@inline function o12_mix_adj!(bar::Matrix{S}, P::Matrix{S}, a::Int, b::Int, n::Int, x::Vector{S}, o::Int, nf::Int) where {S}
    @inbounds for j in 0:nf
        bar[j + 1, a] = muladd(x[o + j], P[n - j + 1, b], bar[j + 1, a])
        bar[n - j + 1, b] = muladd(x[o + j], P[j + 1, a], bar[n - j + 1, b])
    end
    return nothing
end

function o12_two_gp!(wk::HOWork12{S}, un::HOUnit, th::Vector{S}, eta::S, rho::NTuple{2, Float64}, wantg::Bool,
        gth::Vector{S}) where {S}
    LAM, ZET, B1, B2, B3, M1, M3 = 1, 2, 3, 4, 5, 6, 7
    w = un.w
    C, N, R = last(w).c, maximum(v -> v.a, w), maximum(v -> v.m, w)
    n = (N, R, min(R, N), C, min(C, R), maximum(v -> v.hi, un.d), maximum(v -> v.lo, un.d))
    s1, s2 = rho[1], rho[1]^2
    o12_tables!(wk, (th[5], th[3], th[7], th[6], th[8], th[5] + th[6], th[7] + th[8]), eta, true, n,
        (s1, s1, s2, s2, s1 * s2, rho[2], rho[2]^2))
    P, x, zr, bz = wk.p, wk.big, wk.zr, wk.bz
    lo, hi = wk.lo, wk.hi                       # V_k[B] is needed for lo[k] <= B <= hi[k]
    for k in 1:(N + 1)
        lo[k], hi[k] = R + 1, -1
    end
    for v in w, k in (v.a - v.c + 1):(v.a + 1)
        lo[k], hi[k] = min(lo[k], v.m - min(v.m, v.c)), max(hi[k], v.m)
    end
    # columns of st entries (padded): M, V (reversed: V_k[R - i] at i) and their adjoints by k; U, K and theirs by A
    st = max(R, C) + 1 + 2 * O12_PAD
    oM = O12_PAD + 1
    oV, oU = oM + st * (N + 1), oM + 2 * st * (N + 1)
    oK = oU + st * (C + 1)
    bM = oK + st * (C + 1)
    bV, bU = bM + st * (N + 1), bM + 2 * st * (N + 1)
    bK = bU + st * (C + 1)
    length(x) < bK + st * (C + 1) && resize!(x, bK + st * (C + 1))
    for i in 0:R
        zr[i + 1] = P[R - i + 1, ZET]
    end
    o12_zero!(zr, R + 2, O12_PAD - 1)
    for k in 0:N
        k > C && hi[k + 1] < 0 && continue
        nk, o, len = min(k, R), R - hi[k + 1], hi[k + 1] - lo[k + 1]
        o12_zero!(x, oM + st * k - O12_PAD, O12_PAD)
        o12_mix!(x, oM + st * k, P, B1, LAM, k, nk)
        len >= 0 && o12_conv!(Val(1), Val(false), x, oM + st * k, nk, zr, 1 + o, R - o, x, oV + st * k + o, len)
        if wantg
            o12_zero!(x, bM + st * k, nk + 1)
            len >= 0 && o12_zero!(x, bV + st * k + o, len + 1)
        end
    end
    for A in 0:C
        o12_mix!(x, oK + st * A, P, B3, B2, A, min(A, R))
        wantg && o12_zero!(x, bK + st * A, min(A, R) + 1)
    end
    val = zero(S)
    nt = 0
    rates = s1 == 1 ? ho_value(2 * (th[5] + th[7]) + th[3] + th[6] + th[8]) : Inf
    i = 1
    while i <= length(w)                        # the windows with the same c share U_A
        c = w[i].c
        j = i
        nu = 0
        while j <= length(w) && w[j].c == c
            nu = max(nu, min(c, w[j].m))
            j += 1
        end
        for A in 0:c
            o12_conv!(Val(-1), Val(false), x, oK + st * A, min(A, nu), x, oM + st * (c - A), min(c - A, R), x, oU + st * A, nu)
            wantg && o12_zero!(x, bU + st * A, nu + O12_PAD)
        end
        for v in view(w, i:(j - 1))
            q = min(c, v.m)
            P3 = zero(S)
            for A in 0:c
                u, r = oU + st * A, oV + st * (v.a - A) + (R - v.m)
                s = zero(S)
                @inbounds @simd for B in 0:q
                    s = muladd(x[u + B], x[r + B], s)
                end
                P3 += s
            end
            lP = ho_value(log(P3))
            if !o12_in_range(lP, rates) && ho_value(P3) != 0 &&
               !o12_in_range(lP, o12_log_max(P, LAM, c) + o12_log_max(P, LAM, v.a) + o12_log_max(P, B1, q) +
                                 o12_log_max(P, B1, min(v.a, v.m)) + o12_log_max(P, B2, c) + o12_log_max(P, B3, q) +
                                 o12_log_max(P, ZET, v.m))
                return S(NaN), zero(S)
            end
            val += v.n * log(P3)
            nt += v.n
            wantg || continue
            f = o12_ratio(v.n, P3)
            for A in 0:c
                u, r = oU + st * A, oV + st * (v.a - A) + (R - v.m)
                bu, br = bU + st * A, bV + st * (v.a - A) + (R - v.m)
                @inbounds @simd ivdep for B in 0:q
                    x[bu + B] = muladd(f, x[r + B], x[bu + B])
                    x[br + B] = muladd(f, x[u + B], x[br + B])
                end
            end
        end
        if wantg
            for A in 0:c
                nk, nc = min(A, nu), min(c - A, nu)
                o12_conv!(Val(1), Val(true), x, oK + st * A, nk, x, bU + st * A, nu, x, bM + st * (c - A), nc)
                o12_conv!(Val(1), Val(true), x, oM + st * (c - A), nc, x, bU + st * A, nu, x, bK + st * A, nk)
            end
        end
        i = j
    end
    v2, g1, g3, ge = o12_pairs(un.d, wk, M1, M3, rho[2] == 1 ? ho_value(2 * (th[5] + th[6]) + th[7] + th[8]) : Inf, wantg)
    val -= v2 + nt * th[5]
    wantg || return val, zero(S)
    bar = wk.bar
    for l in 1:5, k in 1:(n[l] + 1)
        bar[k, l] = zero(S)
    end
    o12_zero!(bz, 1, R + 1)
    for k in 0:N
        k > C && hi[k + 1] < 0 && continue
        nk, o, len = min(k, R), R - hi[k + 1], hi[k + 1] - lo[k + 1]
        if len >= 0
            o12_conv!(Val(1), Val(true), x, bV + st * k + o, len, zr, 1 + o, R - o, x, bM + st * k, nk)
            o12_conv!(Val(-1), Val(true), x, bV + st * k + o, len, x, oM + st * k, nk, bz, 1 + o, R - o)
        end
        o12_mix_adj!(bar, P, B1, LAM, k, x, bM + st * k, nk)
    end
    for i in 0:R
        bar[R - i + 1, ZET] = bz[i + 1]
    end
    for A in 0:C
        o12_mix_adj!(bar, P, B3, B2, A, x, bK + st * A, min(A, R))
    end
    geta = -ge
    g = ntuple(Val(5)) do l
        s = zero(S)
        @inbounds @simd for k in 1:(n[l] + 1)
            s = muladd(bar[k, l], wk.pt[k, l], s)
        end
        s
    end
    for l in 1:5
        @inbounds @simd for k in 1:(n[l] + 1)
            geta = muladd(bar[k, l], wk.pe[k, l], geta)
        end
    end
    fill!(gth, zero(S))
    gth[3], gth[5], gth[6], gth[7], gth[8] = g[ZET], g[LAM] - g1 - nt, g[B2] - g1, g[B1] - g3, g[B3] - g3
    return val, geta
end

# ------------------------------------------------------------------ order 2, Poisson
# With X = lambda + b1 v and W = b2 + b3 v, P3 is the coefficient
#   P3 = [v^m] exp(zeta v) sum_{A=0}^{c} X^(a+c-2A) W^A / ((a-A)! (c-A)! A!),
# and each of its derivatives is a coefficient at m, m-1 or m-2 of a derivative of this polynomial in X and W: value,
# gradient (DER = 1) and Hessian (DER = 2) are sums over the same rows R_n(v) = (u0 + u1 v)^n exp(zeta v) with
# u0 + u1 = 1, which follow from each other by R_{n+2} = (u0 + u1 v)^2 R_n. Tangents (duals) are propagated by the
# exact gradient and Hessian, not through the sums. Rates in the order r = (lambda, b1, b2, b3, zeta).
const O12_POIS_POS = (5, 7, 6, 8, 3)            # positions of r in the rates by mask

function o12_pois_tab!(x::Vector{Float64}, o::Int, th::Float64, n::Int)   # x[o + k] = th^k / k!, k = 0..n
    x[o] = 1.0
    @inbounds for k in 1:n
        x[o + k] = x[o + k - 1] * (th / k)
    end
    return nothing
end
o12_pois_log_max(th::Float64, n::Int) = sum(k -> log(th / k), 1:(th < n ? floor(Int, max(th, 0.0)) : n); init = 0.0)   # log of the largest of them

# P3 of the window; wk.g and wk.h (upper triangle): its first (DER >= 1) and second (DER = 2) derivatives in r
function o12_pois_window!(wk::HOWork12, ::Val{DER}, v::HOWindow, r::NTuple{5, Float64}) where {DER}
    c, a, m = v.c, v.a, v.m
    Q, NK, o = 2 * DER, 3 * DER + 1, O12_PAD + 1
    kap = r[1] + r[2]
    ik = 1 / kap
    u0, u1 = r[1] * ik, r[2] * ik
    pk, p2, p3, R, R2 = wk.f
    o12_pois_tab!(pk, 1, kap, a)
    o12_pois_tab!(p2, 1, r[3], c)
    o12_pois_tab!(p3, 1, r[4], min(c, m))
    o12_pois_tab!(R, o, r[5], m)
    E, S = wk.E, wk.acc
    fill!(S, 0.0)                               # columns: derivatives 1, X, W, XX, XW, WW; rows: coefficient m, m-1, m-2
    val = 0.0
    nr = 0                                      # R = R_nr
    q1 = q2 = 0.0                               # factors of the levels A + 1, A + 2
    @inbounds for A in c:-1:0
        n = a + c - 2 * A
        base = max(n - Q, 0)
        while nr < base                         # only the entries that later rows and sums still need
            odd = isodd(base - nr)
            nr += odd ? 1 : 2
            f0, f1, f2 = odd ? (u0, u1, 0.0) : (u0 * u0, 2 * u0 * u1, u1 * u1)
            @simd ivdep for i in (o + max(0, m - (NK - 1) - 2 * A - (base - nr))):(o + m)
                R2[i] = f0 * R[i] + f1 * R[i - 1] + f2 * R[i - 2]
            end
            R, R2 = R2, R
        end
        e0 = ntuple(_ -> 0.0, Val(3 * DER + 1))  # [v^(m-NK+j)] R_nr W^A / A!, j = 1..NK
        for e in 0:min(A, m)
            e0 = o12_step(e0, p3[e + 1] * p2[A - e + 1], R, o + m - (NK - 1) - e)
        end
        q0 = pk[a - A + 1] * pk[c - A + 1]
        if DER == 0
            val += q0 * e0[1]
            continue
        end
        for j in 1:NK
            E[j, 1] = e0[j]
        end
        off = n - nr
        for i in 1:off, j in (i + 1):NK
            E[j, i + 1] = u0 * E[j, i] + u1 * E[j - 1, i]
        end
        nk, nk2 = n * ik, (n - 2) * ik          # n / kap at the levels A and A + 1
        for k in 0:DER
            j = NK - k
            S[k + 1, 1] += q0 * E[j, off + 1]
            n >= 1 && (S[k + 1, 2] += q0 * nk * E[j, off])
            n >= 2 && (S[k + 1, 3] += q1 * E[j, off - 1])
            DER == 2 || continue
            n >= 2 && (S[k + 1, 4] += q0 * nk * ((n - 1) * ik) * E[j, off - 1])
            n >= 3 && (S[k + 1, 5] += q1 * nk2 * E[j, off - 2])
            n >= 4 && (S[k + 1, 6] += q2 * E[j, off - 3])
        end
        q1, q2 = q0, q1
    end
    DER == 0 && return val
    g, h = wk.g, wk.h
    g[1], g[2], g[3], g[4], g[5] = S[1, 2], S[2, 2], S[1, 3], S[2, 3], S[2, 1]
    if DER == 2
        h[1, 1], h[1, 2], h[1, 3], h[1, 4], h[1, 5] = S[1, 4], S[2, 4], S[1, 5], S[2, 5], S[2, 2]
        h[2, 2], h[2, 3], h[2, 4], h[2, 5] = S[3, 4], S[2, 5], S[3, 5], S[3, 2]
        h[3, 3], h[3, 4], h[3, 5] = S[1, 6], S[2, 6], S[2, 3]
        h[4, 4], h[4, 5], h[5, 5] = S[3, 6], S[3, 3], S[3, 1]
    end
    return S[1, 1]
end

# log-likelihood of the unit with its gradient and Hessian in r; NaN if terms can have left the range of Float64 (means far
# above the counts)
function o12_pois_unit!(wk::HOWork12, der::Val{DER}, un::HOUnit, r::NTuple{5, Float64}) where {DER}
    val = 0.0
    nt = 0
    G, H = zeros(5), zeros(5, 5)
    g, h = wk.g, wk.h
    kap = r[1] + r[2]
    for v in un.w
        P = o12_pois_window!(wk, der, v, r)
        lP = log(P)
        if !o12_in_range(lP, 2 * kap + r[3] + r[4] + r[5]) &&
           !o12_in_range(lP, o12_pois_log_max(kap, v.c) + o12_pois_log_max(kap, v.a) + o12_pois_log_max(r[3], v.c) +
                             o12_pois_log_max(r[4], min(v.c, v.m)) + o12_pois_log_max(r[5], v.m))
            return NaN, G, H
        end
        val += v.n * lP
        nt += v.n
        for i in 1:(DER >= 1 ? 5 : 0)
            g[i] /= P
            G[i] += v.n * g[i]
            for j in 1:(DER == 2 ? i : 0)
                H[j, i] += v.n * (h[j, i] / P - g[j] * g[i])
            end
        end
    end
    A, B = wk.f[1], wk.f[3]                     # P2 and its shifts by the lags: the derivatives in m1 and m3
    m1, m3 = r[1] + r[3], r[2] + r[4]
    o12_pois_tab!(A, 1, m1, maximum(q -> q.hi, un.d))
    o12_pois_tab!(B, 1, m3, maximum(q -> q.lo, un.d))
    function P2(q, i, j)
        s = 0.0
        @inbounds for k in 0:min(q.lo - i, q.hi - j)
            s += A[q.lo - i - k + 1] * A[q.hi - j - k + 1] * B[k + 1]
        end
        return s
    end
    for q in un.d
        D = P2(q, 0, 0)
        lD = log(D)
        o12_in_range(lD, 2 * m1 + m3) || o12_in_range(lD, 2 * o12_pois_log_max(m1, q.hi) + o12_pois_log_max(m3, q.lo)) ||
            return NaN, G, H
        val -= q.n * lD
        DER == 0 && continue
        d1, d3 = (P2(q, 1, 0) + P2(q, 0, 1)) / D, P2(q, 1, 1) / D
        for i in 1:4
            G[i] -= q.n * (isodd(i) ? d1 : d3)
        end
        DER == 1 && continue
        h11 = q.n * ((P2(q, 2, 0) + P2(q, 0, 2)) / D + 2 * d3 - d1 * d1)
        h13 = q.n * ((P2(q, 2, 1) + P2(q, 1, 2)) / D - d1 * d3)
        h33 = q.n * (P2(q, 2, 2) / D - d3 * d3)
        for i in 1:4, j in 1:i
            H[j, i] -= isodd(i) != isodd(j) ? h13 : isodd(i) ? h11 : h33
        end
    end
    G[1] -= nt
    return val - nt * r[1], G, H
end

function o12_two_pois!(wk::HOWork12{Float64}, un::HOUnit, th::Vector{Float64}, wantg::Bool, gth::Vector{Float64})
    r = map(i -> th[i], O12_POIS_POS)
    wantg || return first(o12_pois_unit!(wk, Val(0), un, r))
    val, G, _ = o12_pois_unit!(wk, Val(1), un, r)
    fill!(gth, 0.0)
    for i in 1:5
        gth[O12_POIS_POS[i]] = G[i]
    end
    return val
end
function o12_two_pois!(wk::HOWork12{D}, un::HOUnit, th::Vector{D}, ::Bool, gth::Vector{D}) where {T, D <: ForwardDiff.Dual{T}}
    val, G, H = o12_pois_unit!(wk, Val(2), un, map(i -> ho_value(th[i]), O12_POIS_POS))
    tangent(i) = ForwardDiff.partials(th[O12_POIS_POS[i]])
    fill!(gth, zero(D))
    for i in 1:5
        gth[O12_POIS_POS[i]] = ForwardDiff.Dual{T}(G[i], sum(H[min(i, j), max(i, j)] * tangent(j) for j in 1:5))
    end
    return ForwardDiff.Dual{T}(val, sum(G[i] * tangent(i) for i in 1:5))
end

# ------------------------------------------------------------------ all cases
# sum of log q over the windows of the unit, th: rates by mask; with wantg (duals: always) gth is overwritten by the
# derivatives with respect to th. Returns the value and the derivative with respect to eta
function o12_loglik!(wk::HOWork12{S}, p::Int, gp::Bool, un::HOUnit, th::Vector{S}, eta::S, wantg::Bool,
        gth::Vector{S}) where {S}
    # the Poisson kernel divides by (th_4 + th_6)^2, which can be 0 at the unit root of the scaled rates
    if p == 2 && !gp && ho_value(th[5] + th[7]) > 1.0e-150
        v = o12_two_pois!(wk, un, th, wantg, gth)
        isnan(ho_value(v)) || return v, zero(S)
    end
    run(rho) = p == 1 ? o12_one!(wk, un, th, eta, gp, rho, wantg, gth) : o12_two_gp!(wk, un, th, eta, rho, wantg, gth)
    val, geta = run((1.0, 1.0))
    isfinite(ho_value(val)) && return val, geta
    y, r = Float64(max(un.top, 1)), map(ho_value, th)
    rho = p == 1 ? (o12_scale(r[3], r[4], 0.0, y), o12_scale(r[3] + r[4], 0.0, 0.0, y)) :
          (o12_scale(r[5], r[6] + r[7], r[8], y), o12_scale(r[5] + r[6], r[7] + r[8], 0.0, y))
    if rho != (1.0, 1.0)
        val, geta = run(rho)
        val -= un.sn * log(rho[1]) - un.sd * log(rho[2])
    end
    return ho_value(val) < Inf ? val : S(NaN), geta           # (Inf: a denominator of 0, out of range)
end

# ------------------------------------------------------------------ order 2: law of the carried-over part
const O12_CK = [Float64(big(k)^(k - 1) * exp(-big(k)) / factorial(big(k))) for k in 1:HO_MAX_COUNT]

"""
    o12_rlaw(th, eta, y0, y1)

g[r + 1] = P(R = r | y0, y1), r = 0..y0 + y1, of X_t = R + innovation at order 2, for any nonnegative rates by mask
(th[5], the innovation, is not used; eta = 0 for Poisson):

    g = sum_s w_s T(y0-s; th_5, th_1) * T(y1-s; th_6, th_2) * T(s; th_7, th_3),
    w_s = p(y0-s; m_1) p(y1-s; m_2) p(s; m_3) / P2,   m_T = th_T + th_{T+4},

with the thinning T(n; a, b)[k] = p(k; a) p(n-k; b) / p(n; a+b) (Poisson: binomial). Every factor is a probability, so
nothing leaves the range of Float64. `nothing` if a margin rate is 0 or something is not finite (the caller takes the
tables). Poisson: quadratic in the counts; Generalized Poisson: two convolutions per s, cubic.
"""
function o12_rlaw(th::Vector{Float64}, eta::Float64, y0::Int, y1::Int)
    m1, m2, m3 = th[2] + th[6], th[3] + th[7], th[4] + th[8]
    (m1 > 0 && m2 > 0 && m3 >= 0 && isfinite(m1 + m2 + m3) && max(y0, y1) <= HO_MAX_COUNT) || return nothing
    return eta == 0 ? o12_rlaw_pois(th, m1, m2, m3, y0, y1) : o12_rlaw_gp(th, eta, m1, m2, m3, y0, y1)
end

# with A, B, C = q + p v, the generating functions of one trial of the three thinnings, and m = min(y0, y1):
# Horner's rule for sum_s w_s (A B)^(m-s) C^s, then the factor A^(y0-m) or B^(y1-m)
function o12_rlaw_pois(th::Vector{Float64}, m1::Float64, m2::Float64, m3::Float64, y0::Int, y1::Int)
    m = min(y0, y1)
    w = ones(m + 1)
    for s in 1:m
        w[s + 1] = w[s] * (m3 / m1 / m2 * (y0 - s + 1) * (y1 - s + 1) / s)
        w[s + 1] > 1e200 && (w .*= 1e-200)
    end
    w ./= sum(w)
    all(isfinite, w) || return nothing
    p1, q1, p2, q2 = th[6] / m1, th[2] / m1, th[7] / m2, th[3] / m2
    p3, q3 = m3 > 0 ? (th[8] / m3, th[4] / m3) : (0.0, 1.0)
    d0, d1, d2 = q1 * q2, q1 * p2 + p1 * q2, p1 * p2
    o = 3                                       # two zeros in front
    H, Hn, C, Cn = ntuple(_ -> zeros(y0 + y1 + o), 4)
    H[o] = w[1]
    C[o] = 1.0
    for s in 1:m
        @inbounds @simd ivdep for k in o:(o + 2 * s)
            Cn[k] = q3 * C[k] + p3 * C[k - 1]
            Hn[k] = d0 * H[k] + d1 * H[k - 1] + d2 * H[k - 2] + w[s + 1] * Cn[k]
        end
        H, Hn, C, Cn = Hn, H, Cn, C
    end
    p, q = y0 > y1 ? (p1, q1) : (p2, q2)
    for i in 1:(max(y0, y1) - m)
        @inbounds @simd ivdep for k in o:(o + 2 * m + i)
            Hn[k] = q * H[k] + p * H[k - 1]
        end
        H, Hn = Hn, H
    end
    return H[o:end]
end

function o12_rlaw_gp(th::Vector{Float64}, eta::Float64, m1::Float64, m2::Float64, m3::Float64, y0::Int, y1::Int)
    m = m3 > 0 ? min(y0, y1) : 0
    N = max(y0, y1)
    # t[k + 1, l] = p(k; rate_l) rho^k = rate_l C_k ((eta + rate_l / k) / q)^(k-1) / q with rho = exp(eta - 1) / q, q the
    # same for the three rates of a thinning (rho cancels)
    r1, r2, r3 = eta + m1 / max(y0, 1), eta + m2 / max(y1, 1), eta + m3 / max(m, 1)
    rate = (th[6], th[2], m1, th[7], th[3], m2, th[8], th[4], m3)
    iq = 1 ./ (r1, r1, r1, r2, r2, r2, r3, r3, r3)
    t = Matrix{Float64}(undef, N + 1, 9)
    t[1, :] .= 1.0
    @inbounds for k in 1:N
        v = rate .* iq .* O12_CK[k] .* o12_pow((eta .+ rate ./ k) .* iq, k - 1)
        for l in 1:9
            t[k + 1, l] = v[l]
        end
    end
    # w_s = t[y0-s, 3] t[y1-s, 6] t[s, 9] kap^s; the powers start at the end where they are largest
    kap = exp(eta - 1) * r3 / (r1 * r2)
    w = zeros(m + 1)
    x = 1.0
    for s in (kap > 1 ? (m:-1:0) : (0:1:m))
        w[s + 1] = t[y0 - s + 1, 3] * t[y1 - s + 1, 6] * t[s + 1, 9] * x
        x *= min(kap, 1 / kap)
    end
    sw = sum(w)
    (sw > 0 && isfinite(sw)) || return nothing
    o = O12_PAD + 1
    a, b, d, c = ntuple(_ -> zeros(y0 + y1 + 1 + 2 * O12_PAD), 4)
    g = zeros(y0 + y1 + 1)
    function thin!(z, l, n, f)                  # z = f T(n; rate_l, rate_{l+1})
        f /= t[n + 1, l + 2]
        @inbounds @simd for k in 0:n
            z[o + k] = f * t[k + 1, l] * t[n - k + 1, l + 1]
        end
        o12_zero!(z, o + n + 1, O12_PAD)
    end
    for s in 0:m
        w[s + 1] == 0 && continue
        n0, n1 = y0 - s, y1 - s
        thin!(a, 1, n0, w[s + 1] / sw)
        thin!(b, 4, n1, 1.0)
        if s == 0
            o12_conv!(Val(-1), Val(true), a, o, n0, b, o, n1, g, 1, n0 + n1)
        else
            o12_conv!(Val(-1), Val(false), a, o, n0, b, o, n1, c, o, n0 + n1)
            o12_zero!(c, o + n0 + n1 + 1, O12_PAD)
            thin!(d, 7, s, 1.0)
            o12_conv!(Val(-1), Val(true), d, o, s, c, o, n0 + n1, g, 1, y0 + y1 - s)
        end
    end
    return g
end

# d[x + 1] = sum_r g[r + 1] z[x - r + 1], x = 0..K: law of R + innovation (z: pmf of the innovation on 0..K)
function ho_add_innov(g::Vector{Float64}, z::Vector{Float64}, K::Int)
    d = Vector{Float64}(undef, K + 1)
    pad = zeros(O12_PAD)
    o12_conv!(Val(-1), Val(false), g, 1, length(g) - 1, vcat(pad, z, pad), O12_PAD + 1, K, d, 1, K)
    return d
end
