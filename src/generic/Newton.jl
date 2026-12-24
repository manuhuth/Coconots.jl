# Active-set Newton method of the generic fit (port of coco_ho_newton, coco_ho_face_step, coco_ho_face_vcov
# of R/cocoReg_ho.R). Linear constraints A x + b >= 0, exact Hessian, KKT / Newton-decrement certificate.

using LinearAlgebra: I, Symmetric, cholesky!, eigen, issuccess, lu, qr, cond, norm, dot

# Columns of M that are linearly independent in the sense of R's qr() (LINPACK dqrdc2: Householder QR with
# limited pivoting, a column is moved to the end when its remaining norm is below tol times its original
# norm), in their order of use. These are the rows of the active constraints that count for the rank.
function fit_independent_columns(M::AbstractMatrix{<:Real}; tol::Float64 = 1e-7)
    n, pc = size(M)
    x = Matrix{Float64}(M)
    piv = collect(1:pc)
    qraux = [norm(view(x, :, j)) for j in 1:pc]
    work = [q == 0 ? 1.0 : q for q in qraux]
    k = pc + 1
    for l in 1:min(n, pc)
        while l < k && qraux[l] < work[l] * tol
            col, pl, ql, wl = x[:, l], piv[l], qraux[l], work[l]
            for j in l:(pc - 1)
                x[:, j] = x[:, j + 1]
                piv[j] = piv[j + 1]
                qraux[j] = qraux[j + 1]
                work[j] = work[j + 1]
            end
            x[:, pc] = col
            piv[pc], qraux[pc], work[pc] = pl, ql, wl
            k -= 1
        end
        l == n && break
        nrmxl = norm(view(x, l:n, l))
        nrmxl == 0 && continue
        x[l, l] != 0 && (nrmxl = copysign(nrmxl, x[l, l]))
        x[l:n, l] ./= nrmxl
        x[l, l] += 1
        for j in (l + 1):pc
            t = -dot(view(x, l:n, l), view(x, l:n, j)) / x[l, l]
            x[l:n, j] .+= t .* view(x, l:n, l)
            if qraux[j] != 0
                tt = max(1 - (abs(x[l, j]) / qraux[j])^2, 0.0)
                if abs(tt) < 1e-6
                    qraux[j] = norm(view(x, (l + 1):n, j))
                else
                    qraux[j] *= sqrt(tt)
                end
            end
        end
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    end
    return piv[1:min(k - 1, n)]
end

# Orthonormal basis Q1 of the span of the (independent) rows of AW, basis Z of its null space, and the indices
# of the independent rows (columns of AW').
function fit_face_basis(AW::AbstractMatrix{Float64})
    n = size(AW, 2)
    idx = fit_independent_columns(AW')
    isempty(idx) && return (Q1 = zeros(n, 0), Z = Matrix{Float64}(I, n, n), idx = idx)
    Q = qr(AW[idx, :]').Q * Matrix{Float64}(I, n, n)
    r = length(idx)
    return (Q1 = Q[:, 1:r], Z = Q[:, (r + 1):n], idx = idx)
end

# R's qr.coef for the rows AW: least squares multipliers of the independent rows, zero for the others
function fit_multipliers(AW::AbstractMatrix{Float64}, idx::Vector{Int}, y::AbstractVector{Float64})
    lam = zeros(size(AW, 1))
    isempty(idx) || (lam[idx] = AW[idx, :]' \ y)
    return lam
end

# the move onto the face AW x + b[W] = 0 of least norm
fit_move_onto(AW, Q1, rhs) = isempty(rhs) || size(Q1, 2) == 0 ? zeros(size(AW, 2)) : Q1 * ((AW * Q1) \ rhs)

"""
    ho_face_step(Mz, gz; delta = 1e-6)

Step on a face: v minimising g'v + v'Mv / 2 for a symmetric reduced Hessian. Positive definite (Cholesky
succeeds): the Newton step, `pd`. Otherwise the step of the Hessian with the eigenvalues replaced by their
absolute values, at least `delta` (saddle-free Newton), and the eigenvector of the most negative eigenvalue
(`vneg`, nothing if none is below -delta). Nothing if Mz or gz is not finite.
"""
function ho_face_step(Mz::AbstractMatrix{Float64}, gz::AbstractVector{Float64}; delta::Float64 = 1e-6)
    (all(isfinite, Mz) && all(isfinite, gz)) || return nothing
    C = cholesky!(Symmetric(copy(Mz), :U); check = false)
    issuccess(C) && return (v = -(C \ gz), pd = true, vneg = nothing)
    e = eigen(Symmetric((Mz + Mz') / 2))
    a = e.vectors' * gz
    v = -(e.vectors * (a ./ max.(abs.(e.values), delta)))
    return (v = v, pd = false, vneg = e.values[1] < -delta ? e.vectors[:, 1] : nothing)
end

"""
    ho_newton(fgh, f, x, A, b; tol_act, tol_lam, tol_dec, tol_move, maxit, project0)

Active-set Newton method for the constraints `A x + b >= 0` with the exact derivatives `fgh(x)` (named tuple
value, gradient, hessian of the negative log-likelihood) and the value `f(x)`. Returns
`(par, derivs, status, active)`; status is `:ok` (certified: positive definite reduced Hessian, nonnegative
multipliers, Newton decrement at most tol_dec), `:singular` (first-order conditions hold, reduced Hessian singular, no
direction of negative curvature), `:diverged` (gradient above 1e6 times its start value), `:maxit`, `:not_pd`
or `:no_decrease`. `derivs` are the derivatives at the returned point (nothing if the last evaluation is elsewhere).
Port of coco_ho_newton; see R/cocoReg_ho.R for the discussion of the release rule, the kept Hessian and the
projected start.
"""
function ho_newton(fgh, f, x0::AbstractVector{Float64}, A::AbstractMatrix{Float64}, b::AbstractVector{Float64};
        tol_act::Float64 = 1e-7, tol_lam::Float64 = 1e-6, tol_dec::Float64 = 1e-6, tol_move::Float64 = 1e-2,
        maxit::Int = 40, project0::Bool = false)
    slack(x) = A * x .+ b
    x = Vector{Float64}(x0)
    n = length(x)
    W = findall(<=(tol_act), slack(x))
    if project0 && !isempty(W)
        AW = A[W, :]
        fb = fit_face_basis(AW)
        x1 = x .+ fit_move_onto(AW, fb.Q1, -slack(x)[W])
        if all(isfinite, x1) && all(>=(-1e-12), slack(x1)) && isfinite(f(x1))
            x = x1
        end
    end
    status = :maxit
    d = nothing
    xd = Float64[]
    fresh = true
    stalled = false
    g_ref = NaN
    fx = NaN
    g = zeros(n)
    H = zeros(n, n)
    moved = 0.0
    for _ in 1:maxit
        if fresh
            d = fgh(x)
            xd = copy(x)
            fx = d.value
            g = Vector{Float64}(d.gradient)
            H = Matrix{Float64}(d.hessian)
            moved = 0.0
            isnan(g_ref) && (g_ref = max(1.0, maximum(abs, g)))
            if !isfinite(fx) || !all(isfinite, g) || !all(isfinite, H)
                status = :no_decrease
                break
            end
            if maximum(abs, g) > 1e6 * g_ref
                status = :diverged
                break
            end
        end
        released = false
        jrel = 0
        s = zeros(n)
        Z = Matrix{Float64}(I, n, n)
        gz = Float64[]
        v = Float64[]
        damped = false
        vneg = nothing
        step_failed = false
        while true
            s = zeros(n)
            Z = Matrix{Float64}(I, n, n)
            idx = Int[]
            AW = zeros(0, n)
            if !isempty(W)
                AW = A[W, :]
                fb = fit_face_basis(AW)
                Z, idx = fb.Z, fb.idx
                s = fit_move_onto(AW, fb.Q1, -slack(x)[W])
            end
            gz = Z' * (g + H * s)
            v = Float64[]
            damped = false
            vneg = nothing
            if size(Z, 2) > 0
                fs = ho_face_step(Z' * H * Z, gz)
                if fs === nothing
                    step_failed = true
                    break
                end
                v = fs.v
                damped = !fs.pd
                vneg = fs.vneg
                s = s + Z * v
                if damped && released && dot(view(A, jrel, :), s) < -1e-12
                    # the damped step does not leave the row just released: projected gradient
                    v = -(Z' * g)
                    s = Z * v
                end
            end
            if !isempty(W)
                lam = fit_multipliers(AW, idx, damped ? g : g + H * s)
                lam_x = damped ? lam : fit_multipliers(AW, idx, g)
                small = -0.5 * dot(gz, v) <= tol_dec
                # one release per step, unless the step on the face is negligible; after a step of length zero a
                # row is released only if its multiplier at x is negative too
                rel = [i for i in eachindex(lam) if lam[i] < -tol_lam && (small || lam_x[i] < 0 || !stalled)]
                if !isempty(rel) && (!released || small)
                    i = rel[argmin(lam[rel])]
                    jrel = W[i]
                    deleteat!(W, i)
                    released = true
                    continue
                end
            end
            break
        end
        escape = false
        if step_failed || -0.5 * dot(gz, v) <= tol_dec
            if !fresh
                fresh = true
                continue
            end
            if step_failed
                status = :not_pd
                break
            end
            if !damped
                return (par = x, derivs = d, status = :ok, active = W)
            end
            if vneg === nothing   # stationary, no direction of negative curvature
                status = :singular
                break
            end
            s = Z * vneg
            dot(g, s) > 0 && (s = -s)
            escape = true
        end
        # cut the step at the first inactive constraint it reaches
        sl = max.(slack(x), 0.0)
        As = A * s
        tmax = 1.0
        blk = 0
        for j in setdiff(findall(<(-1e-12), As), W)
            if -sl[j] / As[j] < tmax
                tmax = -sl[j] / As[j]
                blk = j
            end
        end
        t = tmax
        ok = false
        fn = NaN
        for _ in 1:(escape ? 45 : 30)
            fn = f(x .+ t .* s)
            if isfinite(fn) && (fn < fx || (t == tmax && tmax < 1 && fn <= fx + 1e-12 * abs(fx)))
                ok = true
                break
            end
            t /= 2
        end
        if !ok
            if !fresh
                fresh = true
                continue
            end
            status = escape ? :not_pd : :no_decrease
            break
        end
        x = x .+ t .* s
        stalled = t <= 0
        blocked = blk != 0 && t == tmax
        blocked && push!(W, blk)
        moved += maximum(abs, t .* s)
        fresh = !blocked || moved > tol_move
        if !fresh
            g = g .+ t .* (H * s)
            fx = fn
        end
    end
    keep = d !== nothing && xd == x && isfinite(d.value) && all(isfinite, d.hessian)
    return (par = x, derivs = keep ? d : nothing, status = status, active = W)
end

# step from x to the minimum of the quadratic model with the gradient g and the Hessian H on A x + b >= 0
function ho_model_step(x, g, H, A, b, tol_dec)
    model(z) = (h = H * (z - x); (value = dot(g .+ h ./ 2, z - x), gradient = g .+ h, hessian = H))
    return ho_newton(model, z -> model(z).value, x, A, b; tol_dec = tol_dec, maxit = 200).par .- x
end

"""
    ho_sqp(fgh, x, A, b; tol = 1e-8, maxit = 60)

Newton's method for the constraints `A x + b >= 0` with all of them in the quadratic model: every step goes to (or
towards) the minimum of the model over the polytope, found by ho_newton on the model, so that the active set can change
by many rows per evaluation of `fgh` (value, gradient, Hessian). An indefinite Hessian is replaced by the one with the
absolute eigenvalues; steps are halved until the value decreases. Ends when the predicted decrease is at most `tol`
(with that last step taken) or after `maxit` iterations; returns the point reached. Port of coco_ho_sqp.
"""
function ho_sqp(fgh, x0::Vector{Float64}, A::AbstractMatrix{Float64}, b::AbstractVector{Float64}; tol::Float64 = 1e-8,
        maxit::Int = 60)
    x = copy(x0)
    d = fgh(x)
    for _ in 1:maxit
        g, H = d.gradient, d.hessian
        (all(isfinite, g) && all(isfinite, H)) || break
        pd = issuccess(cholesky!(Symmetric(copy(H), :U); check = false))
        if !pd
            e = eigen(Symmetric(H))
            a = abs.(e.values)
            H = Matrix(Symmetric(e.vectors * (max.(a, 1e-8 * maximum(a)) .* e.vectors')))
        end
        s = ho_model_step(x, g, H, A, b, tol / 100)
        dec = -dot(g, s)
        dec > tol || return pd ? x .+ s : x
        t = 1.0
        dn = d
        while true
            dn = try
                fgh(x .+ t .* s)
            catch
                HO_FIT_RETHROW[] && rethrow()
                nothing
            end
            dn !== nothing && isfinite(dn.value) && dn.value < d.value - 1e-4 * t * dec && break
            t /= 2
            t < 1e-10 && return x
        end
        x = x .+ t .* s
        d = dn
    end
    return x
end

"""
    ho_face_vcov(H, AW)

Covariance of the estimate for the Hessian `H` restricted to the face of the active constraint rows `AW`
(Z (Z'HZ)^-1 Z' with Z an orthonormal basis of the null space of AW; solve(H) without active rows). Parameters
fixed by the face (zero row of Z) are `pinned`; their rows and columns are NaN (NA in R), as are all entries if
the matrix is singular.
"""
function ho_face_vcov(H::AbstractMatrix{Float64}, AW::AbstractMatrix{Float64})
    n = size(H, 1)
    na = fill(NaN, n, n)
    # R's solve(): an error if the matrix is exactly singular or its reciprocal condition is below eps
    function solve_or_nothing(M)
        (all(isfinite, M) && issuccess(lu(M; check = false))) || return nothing
        cond(M, 1) > 1 / eps() && return nothing
        return inv(M)
    end
    if size(AW, 1) == 0
        V = solve_or_nothing(Matrix{Float64}(H))
        return (vcov = V === nothing ? na : V, pinned = falses(n))
    end
    Z = fit_face_basis(AW).Z
    pinned = vec(sum(abs2, Z; dims = 2)) .< 1e-12
    V = na
    if size(Z, 2) > 0
        Mi = solve_or_nothing(Z' * H * Z)
        Mi === nothing || (V = Z * Mi * Z')
    end
    V = (V + V') / 2
    V[pinned, :] .= NaN
    V[:, pinned] .= NaN
    return (vcov = V, pinned = pinned)
end
