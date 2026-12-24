# Generic convolution-closed (Generalized) Poisson models of order 1 to 4 (every nonempty lag set has its
# own coefficient). Port of the C++ path of the R package coconots (higher_order.cpp, utils.R): lag sets,
# unit rates, admissible set, parameter names, weights.
#
# A window (X_1, ..., X_{p+1}) is the sum of independent components Z_S ~ GP(theta_S, eta), S a nonempty
# subset of {1, ..., p+1}. Sets are bit masks: bit j-1 <-> element j; element p+1 is the newest observation.
# Vectors indexed by a mask (rates theta, c) have length 2^(p+1) and the entry of mask m at position m + 1
# (position 1 is unused and zero), as in R.

# largest supported count (factorials are exact in double up to 170)
const HO_MAX_COUNT = 170
# bytes one table of the recursion may take
const HO_MEM_CAP = 2.0e9

# exact zero: value and all derivatives vanish (the recursion skips such terms; a zero value with a
# nonzero derivative, e.g. alpha = 0 under ForwardDiff, must not be skipped)
ho_exactzero(x::Real) = iszero(x)
ho_exactzero(x::ForwardDiff.Dual) = ho_exactzero(ForwardDiff.value(x)) &&
                                    all(ho_exactzero, ForwardDiff.partials(x).values)
ho_value(x::Real) = x
ho_value(x::ForwardDiff.Dual) = ho_value(ForwardDiff.value(x))

"""
    ho_lagsets(p)

Masks over the lags (bit l-1 <-> lag l) of the 2^p - 1 nonempty lag sets, ordered by size, then
lexicographically (the set containing the smaller element first).
"""
function ho_lagsets(p::Int)
    function lex_less(a, b)
        pa, pb = count_ones(a), count_ones(b)
        pa != pb && return pa < pb
        for l in 0:(p - 1)
            ba, bb = (a >> l) & 1, (b >> l) & 1
            ba != bb && return ba > bb
        end
        return false
    end
    return sort!(collect(1:((1 << p) - 1)); lt = lex_less)
end

# window mask (bit p, the newest element, plus the elements p+1-l, l in the lag set) of every coefficient
function ho_alpha_masks(p::Int)
    top = 1 << p
    return [top | sum((1 << (p - l)) for l in 1:p if (m >> (l - 1)) & 1 == 1) for m in ho_lagsets(p)]
end

"""
    ho_rates(alpha, p; mean = false)

Unit rates (lambda = 1) of the components by mask from the lag-set coefficients, length 2^(p+1).
With `mean = true` the rates are scaled by 1 - sum(alpha), so that lambda is replaced by the
stationary mean mu = lambda / (1 - sum(alpha)); the likelihood is smooth in (mu, alpha) up to the unit
root. Not clamped at zero.
"""
function ho_rates(alpha::AbstractVector{S}, p::Int; mean::Bool = false) where {S <: Real}
    top = 1 << p
    c = zeros(S, 2 * top)
    s = zero(S)
    for a in alpha
        s += a
    end
    c[top + 1] = mean ? 1 - s : one(S)
    scale = mean ? one(S) : 1 / (1 - s)
    for (a, m) in zip(alpha, ho_alpha_masks(p))
        c[m + 1] = a * scale
    end
    for t in (top - 1):-1:1
        c[t + 1] = c[(t << 1) + 1] + c[((t << 1) | 1) + 1] - c[(t | top) + 1]
    end
    return c
end

"""
    ho_unit_rates(blk, p, coord)

Unit rates of the likelihood from its coordinates coord: :nat the coefficients, :mean the coefficients with the stationary
mean in place of lambda (ho_rates), :box the fractions u_T (ho_rates_flow). The box reaches beyond the bound
1 - sum(alpha) >= 1e-8 of all estimates: no value there (NaN).

Rates that are 0 in exact arithmetic come out of the differences of ho_rates as +-1e-17, and the ratio of a window and a lag
probability that are both 0 as any number: rates below 1e-14 times the stationary mean count as 0 (in complete fits the
rounding errors are below that, up to a few at orders 3 and 4), also negative ones down to -1e-8 times it (steps of the
optimiser leave the bounds by up to 1e-9). Only their values, the derivatives are those of the face. The innovation rate (the
masks 1 and 2^p) is not 0 next to the unit root, however small it is against the mean.
"""
function ho_unit_rates(blk::AbstractVector{S}, p::Int, coord::Symbol) where {S <: Real}
    top = 1 << p
    c = coord === :box ? ho_rates_flow(blk, p) : ho_rates(blk, p; mean = coord === :mean)
    mu = sum(ho_value, @view c[(top + 1):end])
    if coord === :box
        mu > 1.000001e8 && (c[top + 1] = S(NaN))
        return c
    end
    for m in 2:(2 * top - 1)
        v = ho_value(c[m + 1])
        m != top && -1e-8 * mu < v < 1e-14 * mu && (c[m + 1] -= v)
    end
    return c
end

# rates for the density and the simulators: rounding can leave rates that are zero in exact arithmetic
# slightly negative; they are set to zero
ho_clamp_rates(c::AbstractVector) = max.(c, zero(eltype(c)))

"""
    ho_check_par(alpha, eta, gp, p, lambda = nothing)

The admissible parameter set: lambda finite and positive, 0 <= alpha <= 1, sum(alpha) <= 1, component
rates times 1 - sum(alpha) at least -1e-12, 0 <= eta <= 1 (GP). Returns `(alpha, eta)` to compute
with; on the boundary sum(alpha) = 1 or eta = 1 the limit from the inside (1 - 1e-12) is used.
"""
function ho_check_par(alpha::AbstractVector{<:Real}, eta::Real, gp::Bool, p::Int, lambda = nothing)
    if lambda !== nothing && (any(!isfinite, lambda) || any(<=(0), lambda))
        throw(ArgumentError("The innovation rate lambda must be finite and positive " *
                            "(with covariates lambda_t = link(x_t' beta) at every t)"))
    end
    if !all(isfinite, alpha) || !isfinite(eta) || any(<(0), alpha) || any(>(1), alpha) ||
       (gp && (eta < 0 || eta > 1))
        throw(ArgumentError("alpha and eta must be between or equal to zero and one"))
    end
    s = sum(alpha)
    s > 1 && throw(ArgumentError("The condition sum(alpha) <= 1 is not satisfied"))
    lim = 1 - 1e-12
    s > lim && (alpha = alpha .* (lim / s))
    eta = min(eta, lim)
    if any((ho_rates(alpha, p) .* (1 - sum(alpha)))[2:end] .< -1e-12)
        throw(ArgumentError("The alpha parameters imply a negative component rate for order $p " *
                            "(they are outside the admissible region)"))
    end
    return (alpha, eta)
end

"""
    ho_par_names(p, gp, k = 0)

Names of the parameters in the layout `[lambda | (no covariates)] alpha [eta] [beta1..betak]`;
the coefficients are named by their lag set (`alpha_1, alpha_2, alpha_12, ...`).
"""
function ho_par_names(p::Int, gp::Bool, k::Int = 0)
    alpha = ["alpha_" * join(l for l in 1:p if (m >> (l - 1)) & 1 == 1) for m in ho_lagsets(p)]
    return vcat(k == 0 ? ["lambda"] : String[], alpha, gp ? ["eta"] : String[], ["beta$j" for j in 1:k])
end

# names of the fits of orders 1 and 2: alpha, or alpha1, alpha2, alpha3 (lag sets {1}, {2}, {1,2})
function ho_par_names_12(p::Int, gp::Bool, k::Int = 0)
    alpha = p == 1 ? ["alpha"] : ["alpha1", "alpha2", "alpha3"]
    return vcat(k == 0 ? ["lambda"] : String[], alpha, gp ? ["eta"] : String[], ["beta$j" for j in 1:k])
end

"""
    ho_borel(eta, K, gp)

Weights w_k = k B_eta(k) = exp(-eta k) (eta k)^(k-1) / (k-1)!, k = 1..K (Poisson: w_1 = 1 only, length 1).
At eta = 0 the weights are computed by products (w_1 = 1, w_k = 0), so that the derivatives in eta are exact.
"""
function ho_borel(eta::S, K::Int, gp::Bool) where {S <: Real}
    w = zeros(S, max(K, 1))
    if !gp
        w[1] = one(S)
        return w
    end
    if ho_value(eta) == 0
        pw = one(S)
        for k in 1:K
            w[k] = exp((k - 1) * log(k) - logfactorial(k - 1)) * (pw * exp(-eta * k))
            pw *= eta
        end
        return w
    end
    for k in 1:K
        t = eta * k
        w[k] = exp(-t + (k - 1) * log(t) - logfactorial(k - 1))
    end
    return w
end

# innovation pmf on 0..K: GP(theta, eta), Poisson for !gp
function ho_innov(theta::Real, eta::Real, gp::Bool, K::Int)
    z = Vector{float(typeof(theta))}(undef, K + 1)
    z[1] = exp(-theta)
    for k in 1:K
        z[k + 1] = gp ? exp(log(theta) + (k - 1) * log(theta + eta * k) - theta - eta * k - logfactorial(k)) :
                   exp(k * log(theta) - theta - logfactorial(k))
    end
    return z
end

# link function of the innovation rate (the value 1e-10 of relu has derivative zero)
function ho_link(link::AbstractString)
    link == "log" && return exp
    link == "identity" && return x -> x
    link == "relu" && return x -> x > 0 ? x : oftype(x, 1e-10)
    link == "softplus" && return softplus
    throw(ArgumentError("Unknown link function: $link"))
end
