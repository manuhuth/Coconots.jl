# Fast evaluation (run-based layout, derivatives from the table of the value, greedy threads) against the C++ fixtures
# and the ForwardDiff reference of the generic core.
using ForwardDiff
using Random
using Test

include("fixtures/generic_fixtures.jl")

@testset "generic fast evaluation" begin
    relerr(a, b) = maximum(abs.(a .- b)) / max(maximum(abs.(b)), floatmin())
    maxerr = Dict("value" => 0.0, "gradient" => 0.0, "hessian" => 0.0, "ad_gradient" => 0.0, "ad_hessian" => 0.0)
    nth = 2

    @testset "against the C++ fixtures (value, gradient, Hessian)" begin
        for f in FIX_NLL
            prob = Coconots.HOProblem(f.data, f.p)
            r = Coconots.ho_eval(prob, f.q, f.gp; xreg = f.xreg, link = f.link, mean = f.mean,
                grad = :hessian, nthreads = nth)
            maxerr["value"] = max(maxerr["value"], abs(r.value - f.value) / abs(f.value))
            maxerr["gradient"] = max(maxerr["gradient"], relerr(r.gradient, f.grad))
            maxerr["hessian"] = max(maxerr["hessian"], relerr(r.hessian, f.hess))
            @test abs(r.value - f.value) / abs(f.value) < 1e-10
            @test relerr(r.gradient, f.grad) < 1e-10
            @test relerr(r.hessian, f.hess) < 1e-10
        end
    end

    @testset "derivatives against ForwardDiff of ho_negloglik" begin
        for f in FIX_NLL[1:3:end]
            prob = Coconots.HOProblem(f.data, f.p)
            fun(q) = Coconots.ho_negloglik(prob, q, f.gp; xreg = f.xreg, link = f.link, mean = f.mean)
            r = Coconots.ho_eval(prob, f.q, f.gp; xreg = f.xreg, link = f.link, mean = f.mean, grad = :hessian,
                nthreads = nth)
            e1 = relerr(r.gradient, ForwardDiff.gradient(fun, f.q))
            e2 = relerr(r.hessian, ForwardDiff.hessian(fun, f.q))
            maxerr["ad_gradient"] = max(maxerr["ad_gradient"], e1)
            maxerr["ad_hessian"] = max(maxerr["ad_hessian"], e2)
            @test e1 < 1e-9
            @test e2 < 1e-9
        end
        # orders 3 and 4 in the coordinates of the stationary mean, in which the fit starts
        y = [2, 1, 3, 0, 1, 2, 2, 1, 0, 3, 1, 1]
        X = hcat(ones(12), sin.(1:12))
        for p in 3:4, gp in (false, true), cov in (false, true)
            alpha = Coconots.ho_box_to_nat(collect(range(0.2, 0.7; length = 2^p - 1)), p, false, true)
            q = vcat(cov ? Float64[] : [1.3], alpha, gp ? [0.2] : Float64[], cov ? [0.3, 0.2] : Float64[])
            kw = (xreg = cov ? X : nothing, mean = true)
            prob = Coconots.HOProblem(y, p)
            fun(q) = Coconots.ho_negloglik(prob, q, gp; kw...)
            r = Coconots.ho_eval(prob, q, gp; kw..., grad = :hessian)
            @test relerr(r.gradient, ForwardDiff.gradient(fun, q)) < 1e-9
            @test relerr(r.hessian, ForwardDiff.hessian(fun, q)) < 1e-9
        end
    end

    @testset "weights and their derivatives in eta" begin
        for eta in (0.0, 1e-3, 0.2, 0.9), K in (1, 6)
            wt = Coconots.HOWeights(eta, K)
            b(e) = Coconots.ho_borel(e, K, true) ./ (1:K)
            db(e) = ForwardDiff.derivative(b, e)
            @test wt.w ≈ Coconots.ho_borel(eta, K, true) rtol = 1e-13
            @test wt.b ≈ b(eta) rtol = 1e-13
            @test wt.b1 ≈ db(eta) atol = 1e-12
            @test wt.b2 ≈ (eta == 0 ? (db(1e-7) .- db(0.0)) ./ 1e-7 : ForwardDiff.derivative(db, eta)) atol = eta == 0 ? 1e-5 : 1e-10
        end
    end

    @testset "weights for large counts and a small eta" begin
        # b_k = (k eta)^(k-1) exp(-k eta) / k! and its derivatives in eta; the powers of eta alone leave the range
        for eta in (0.001, 0.01, 0.3)
            wt = Coconots.HOWeights(eta, 170)
            e = big(eta)
            b(k, j) = big(k)^(k - 1) / factorial(big(k)) * prod(big(k - 1 - i) for i in 0:(j - 1); init = big(1)) *
                      e^(k - 1 - j)   # j-th derivative of (k eta)^(k-1) / k!
            for k in 1:170
                x = exp(-k * e)
                @test wt.b[k] ≈ Float64(b(k, 0) * x) rtol = 1e-12 atol = 1e-300
                @test wt.b1[k] ≈ Float64((b(k, 1) - k * b(k, 0)) * x) rtol = 1e-11 atol = 1e-300
                @test wt.b2[k] ≈ Float64((b(k, 2) - 2k * b(k, 1) + k^2 * b(k, 0)) * x) rtol = 1e-10 atol = 1e-300
            end
        end
    end

    @testset "ends of the range" begin
        ev(y, q, p, gp; kw...) = Coconots.ho_eval(Coconots.HOProblem(y, p), q, gp; nthreads = 1, kw...)
        # order 2: the Poisson kernel agrees with the Generalized Poisson one at eta = 0 for means far above the counts
        rng = MersenneTwister(8)
        worst, nf = 0.0, 0
        for _ in 1:400
            u = [rand(rng) < 0.5 ? 1 - 10^(-0.3 - 4.7 * rand(rng)) : rand(rng) for _ in 1:3]
            lambda = 10^(2 * rand(rng) - 1)
            y = shuffle(rng, [rand(rng, 0:10), rand(rng, vcat(0:10, 40:170)), rand(rng, 20:170)])
            kw = (xreg = ones(3, 1), link = "identity", box = true)
            G = ev(y, vcat(u, 0.0, lambda), 2, true; kw...).value
            isfinite(G) || continue
            nf += 1
            worst = max(worst, abs(ev(y, vcat(u, lambda), 2, false; kw...).value - G))   # (NaN fails too)
        end
        @test nf > 200
        @test worst < 1e-9
        # a count of 170 after zeros is the innovation
        l, eta = 1e-8, 0.01
        for p in 3:4
            v = ev(vcat(zeros(Int, p), 170), vcat(l, fill(0.05, 2^p - 1), eta), p, true).value
            @test v ≈ -(log(l) + 169 * log(l + 170 * eta) - l - 170 * eta - Coconots.logfactorial(170)) rtol = 1e-12
        end
        # covariates of the first p time points, which the likelihood does not use, have no influence
        x = sin.(1:60)
        y = [2, 3, 1, 4, 2, 2, 0, 1, 3, 5, 2, 1]
        for p in 1:2
            f(first) = ev(repeat(y, 5), vcat(fill(0.05, 2^p - 1), 0.8, 0.5), p, false; xreg = hcat(ones(60), vcat(first, x[2:end])))
            @test f(1e12).value ≈ f(0.0).value rtol = 1e-13
            @test f(1e12).gradient ≈ f(0.0).gradient rtol = 1e-12
        end
        # the rate of the set {t-1} alone is 0 by exact fractions, and 2e-16 from the differences of the coefficients: a
        # window that is impossible has no positive probability
        a = [3 // 10, 0, 3 // 20, 3 // 10, 0, 1 // 10, 0]
        @test Coconots.ho_rates(a, 3)[5] == 0 != Coconots.ho_rates(Float64.(a), 3)[5]
        y = [3, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3, 1, 1, 1, 4, 4, 2, 2, 2]
        for grad in (:none, :hessian)
            @test ev(y, vcat(1.0, Float64.(a)), 3, false; grad = grad).value == Inf
        end
    end

    @testset "orders 1 and 2: means far above the counts, rates close to 0" begin
        # the tables are scaled there; against direct sums in high precision, by the rates th of the sets (bit masks)
        pk(k, th, eta) = k == 0 ? big(1.0) : th * (th + k * eta)^(k - 1) * exp(-k * eta) / factorial(big(k))
        r(th, n) = iszero(th) ? (0:0) : (0:n)
        function nll(w, th, eta)
            if length(w) == 2
                num = sum(pk(w[1] - z, th[1], eta) * pk(w[2] - z, th[2], eta) * pk(z, th[3], eta) for z in r(th[3], minimum(w)))
                return Float64(th[2] + log(pk(w[1], th[1] + th[3], eta)) - log(num))
            end
            num = sum(pk(w[1] - z3 - z5 - z7, th[1], eta) * pk(w[2] - z3 - z6 - z7, th[2], eta) * pk(z3, th[3], eta) *
                      pk(w[3] - z5 - z6 - z7, th[4], eta) * pk(z5, th[5], eta) * pk(z6, th[6], eta) * pk(z7, th[7], eta)
            for z7 in r(th[7], minimum(w)) for z6 in r(th[6], min(w[2], w[3]) - z7)
            for z5 in r(th[5], min(w[1], w[3] - z6) - z7) for z3 in r(th[3], min(w[1] - z5, w[2] - z6) - z7))
            den = sum(pk(w[1] - s, th[1] + th[5], eta) * pk(w[2] - s, th[2] + th[6], eta) * pk(s, th[3] + th[7], eta)
            for s in 0:min(w[1], w[2]))
            return Float64(th[4] + log(den) - log(num))
        end
        far = 1 - 1e-5   # mean 1e5 at the innovation rate 1
        for (w, a, b) in (([100, 97], [far], 0.0), ([100, 97, 99], [0.0, 0.0, far], 0.0), ([9, 4], [0.6], -140.0),
                ([5, 4, 6], [0.3, 0.1, 0.25], -140.0)), gp in (b < 0 ? (false,) : (false, true))

            p = length(w) - 1
            pr = Coconots.HOProblem(w, p)
            f(q, grad = :none) = Coconots.ho_eval(pr, q, gp; xreg = ones(p + 1, 1), nthreads = 1, grad = grad)
            q = gp ? vcat(a, 0.3, b) : vcat(a, b)
            e = f(q, :hessian)
            @test e.value ≈ nll(w, big.(exp(b) .* Coconots.ho_rates(a, p)[2:end]), gp ? 0.3 : 0.0) rtol = 1e-10
            @test f(q).value ≈ e.value rtol = 1e-13
            for i in (length(a) + 1):length(q)   # derivatives in eta and in the logarithm of the innovation rate
                h = [j == i ? 1e-4 : 0.0 for j in eachindex(q)]
                @test e.gradient[i] ≈ (f(q + h).value - f(q - h).value) / 2e-4 rtol = 1e-6 atol = 1e-8
                @test e.hessian[i, :] ≈ (f(q + h, :gradient).gradient - f(q - h, :gradient).gradient) ./ 2e-4 rtol = 1e-6 atol = 1e-8
            end
        end
        # what cannot be evaluated is not a likelihood above that of every parameter
        for b in (-700.0, -600.0, -300.0, 300.0, 800.0), gp in (false, true), w in ([3, 2], [10, 0], [3, 1, 2])
            p = length(w) - 1
            v = Coconots.ho_eval(Coconots.HOProblem(w, p), vcat(fill(0.5 / (2^p - 1), 2^p - 1), gp ? [0.1] : Float64[], b), gp;
                xreg = ones(p + 1, 1), link = "softplus", grad = :none).value
            @test isnan(v) || v >= 0
        end
        # the box reaches beyond 1 - sum(alpha) = 1e-8, the bound of the estimates
        box(d) = Coconots.ho_eval(Coconots.HOProblem([2, 3, 2], 1), [1.0, 1 - d], false; box = true, grad = :none).value
        @test isfinite(box(1e-7)) && !isfinite(box(1e-9))
        # softplus is exp(x) far below 0; relu with a code for missing values in one row, which does not make others equal
        ev(y, q, p; kw...) = Coconots.ho_eval(Coconots.HOProblem(y, p), q, false; nthreads = 1, kw...)
        e, g = (ev([2, 1, 0, 1], [0.4, -50.0], 1; xreg = ones(4, 1), link = l) for l in ("softplus", "log"))
        @test e.value ≈ g.value rtol = 1e-13
        @test e.gradient ≈ g.gradient rtol = 1e-13
        for p in 1:2
            code(c) = ev(repeat([2, 3, 1, 4, 2, 0, 3, 5], 5), vcat(fill(0.1, 2^p - 1), 1, 0.8), p;
                xreg = hcat(ones(40), [t == 20 ? c : t / 40 for t in 1:40]), link = "relu").value
            @test code(-1e12) ≈ code(-1e3) rtol = 1e-13
        end
        # small component rates next to the unit root count (value by exact fractions), negative ones do not
        @test ev([4, 4, 4, 5, 5, 5, 6, 6, 6], [5e-8, 5e-13, 0.0, 1 - 1e-8 - 5e-13], 2).value ≈ 53.427462 rtol = 1e-7
        @test !isfinite(ev([1, 2, 3, 2], [3.0, 1.2], 1).value)
    end

    @testset "layout cells equal the dense table" begin
        Random.seed!(3)
        win = rand(0:6, 40, 4)
        K = 6
        L = Coconots.ho_layout(4, win, K, 3)
        th = 0.3 .* rand(16)
        th[1] = 0
        w = Coconots.ho_borel(0.2, K, true)
        P = zeros(L.ncells)
        Coconots.ho_fill!(L, th, w, K, P, 1)
        T = Coconots.ho_table(th, w, K, Tuple(vec(maximum(win; dims = 1)) .+ 1))
        for i in 1:40
            st, _ = Coconots.ho_run(L, sum(win[i, j] * L.pstr[j] for j in 1:3))
            @test P[st + win[i, 4] + 1] ≈ T[CartesianIndex(Tuple(win[i, :] .+ 1))] rtol = 1e-12
        end
        B = Coconots.ho_box_layout([7, 7, 7, 7])
        PB = zeros(B.ncells)
        Coconots.ho_fill!(B, th, w, K, PB, 1)
        # the run coordinate (last window element) varies fastest in the layout, the first in ho_table
        @test permutedims(reshape(PB, 7, 7, 7, 7), (4, 3, 2, 1)) ≈ Coconots.ho_table(th, w, K, (7, 7, 7, 7)) rtol = 1e-12
    end

    @testset "results do not depend on the number of threads (1 vs 2)" begin
        Random.seed!(11)
        for (p, n, hi, gp, cov) in ((4, 250, 14, true, false), (3, 200, 12, true, true), (2, 200, 30, false, false),
                                    (4, 120, 8, false, true), (2, 200, 30, true, true), (2, 300, 40, false, true))
            y = rand(0:hi, n)
            prob = Coconots.HOProblem(y, p)
            nU = (1 << p) - 1
            alpha = fill(0.5 / nU, nU)
            X = hcat(ones(n), sin.((1:n) ./ 7))
            q = cov ? vcat(alpha, gp ? [0.2] : Float64[], [log(4.0), 0.1]) : vcat(4.0, alpha, gp ? [0.2] : Float64[])
            xr = cov ? X : nothing
            r1 = Coconots.ho_eval(Coconots.HOEngine(prob), q, gp; xreg = xr, grad = :hessian, nthreads = 1)
            r2 = Coconots.ho_eval(Coconots.HOEngine(prob), q, gp; xreg = xr, grad = :hessian, nthreads = 2)
            @test r1.value == r2.value
            @test r1.gradient == r2.gradient
            @test r1.hessian == r2.hessian
            @test r1.value ≈ Coconots.ho_negloglik(prob, q, gp; xreg = xr) rtol = 1e-10
        end
    end

    # orders 1 and 2 without tables (Order12.jl) against ForwardDiff of the table recursion, also with zero rates
    @testset "orders 1 and 2 without tables" begin
        # y_t <= y_{t-1} + y_{t+1}: possible also with a zero rate of the component of y_t alone
        y = [2, 5, 3, 1, 4, 7, 6, 2, 3, 3, 5, 2, 8, 9, 4, 0, 1, 1, 0, 0]
        X = hcat(ones(20), sin.(1:20))
        X[11:20, 2] .= X[1:10, 2]                # repeated covariate rows share their work
        for p in 1:2, gp in (false, true), cov in (false, true), mean in (false, true)
            alphas = p == 1 ? ([0.4], [0.0]) : ([0.3, 0.15, 0.08], [0.3, 0.1, 0.0], [0.0, 0.2, 0.1], [0.45, 0.2, 0.1])
            for alpha in alphas, eta in (gp ? (0.2, 0.0) : (0.0,))
                q = vcat(cov ? Float64[] : [1.3], alpha, gp ? [eta] : Float64[], cov ? [1.5, 0.2] : Float64[])
                kw = (xreg = cov ? X : nothing, link = "identity", mean = mean)
                prob = Coconots.HOProblem(y, p)
                fun(q) = Coconots.ho_negloglik(prob, q, gp; kw...)
                r = Coconots.ho_eval(prob, q, gp; kw..., grad = :hessian)
                @test r.value ≈ fun(q) rtol = 1e-12
                @test relerr(r.gradient, ForwardDiff.gradient(fun, q)) < 1e-10
                @test relerr(r.hessian, ForwardDiff.hessian(fun, q)) < 1e-10
            end
        end
        # seasonal rows that differ in the last bits share their work as well
        X = hcat(ones(20), sin.(2 * pi / 4 .* (1:20)), cos.(2 * pi / 4 .* (1:20)), zeros(20))
        for p in 1:2
            @test length(Coconots.ho_units(Coconots.HOProblem(y, p), X)) == 4
            @test length(Coconots.ho_units(Coconots.HOProblem(y, p), hcat(ones(20), (1:20) ./ 20))) == 20 - p
        end
        # unit root of the scaled rates: x_t = x_{t-2} with probability 1, the Poisson likelihood is that of the limit
        prob = Coconots.HOProblem(repeat([1, 3], 20), 2)
        for alpha in ([0.0, 1.0, 0.0], [0.0, 0.6, 0.4])
            r, near = map((1.0, 1 - 1e-9)) do s
                Coconots.ho_eval(prob, vcat(s .* alpha, 1.3, 0.4), false; xreg = hcat(ones(40), (1:40) ./ 40),
                    link = "identity", mean = true, grad = :hessian)
            end
            @test abs(r.value) < 1e-12
            @test relerr(r.gradient, near.gradient) < 1e-7
            @test relerr(r.hessian, near.hessian) < 1e-7
        end
        # windows with a probability below 1e-154: finite Hessian, equal to the differences of the gradient
        y = rand(Xoshiro(3), 8:16, 60)
        y[[20, 40]] .= 170
        X = hcat(ones(60), sin.(1:60))
        for p in 1:2, gp in (false, true)
            prob = Coconots.HOProblem(y, p)
            q = vcat(p == 1 ? [0.4] : [0.3, 0.15, 0.08], gp ? [0.2] : Float64[], log(5), 0.1)
            grad(q) = Coconots.ho_eval(prob, q, gp; xreg = X).gradient
            e(i) = 1e-6 .* (eachindex(q) .== i)
            H = reduce(hcat, [(grad(q .+ e(i)) .- grad(q .- e(i))) ./ 2e-6 for i in eachindex(q)])
            @test Coconots.ho_eval(prob, q, gp; xreg = X, grad = :hessian).hessian ≈ H rtol = 1e-6
        end
    end

    @testset "law of the carried-over part at order 2 equals the tables" begin
        for alpha in ([0.3, 0.15, 0.08], [0.45, 0.2, 0.1], [0.3, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]), eta in (0.0, 0.3),
                hist in ([0, 0], [7, 0], [0, 4], [12, 30], [60, 41])

            gp = eta > 0
            th = Coconots.ho_clamp_rates(4.0 .* Coconots.ho_rates(alpha, 2))
            K = gp ? sum(hist) + 1 : 1
            run, den = Coconots.ho_cond_run(2, [i == 5 ? 0.0 : th[i] for i in 1:8], Coconots.ho_borel(eta, K, gp), K, hist, sum(hist))
            g = Coconots.o12_rlaw(th, eta, hist...)
            @test g ≈ run ./ den rtol = 1e-12
            z = Coconots.ho_innov(th[5], eta, gp, 20)
            @test Coconots.ho_pmf(2, th, eta, gp, hist, 20) ≈
                  [sum(g[r + 1] * z[x - r + 1] for r in 0:min(x, sum(hist))) for x in 0:20] rtol = 1e-12
        end
        @test Coconots.o12_rlaw(zeros(8), 0.0, 2, 1) === nothing     # no law: the callers take the tables
    end

    @testset "hashed prefix index gives the dense results" begin
        Random.seed!(5)
        y = rand(0:9, 80)
        prob = Coconots.HOProblem(y, 3)
        q = vcat(3.0, fill(0.07, 7), 0.15)
        r0 = Coconots.ho_eval(prob, q, true; grad = :hessian, nthreads = 1)
        old = Coconots.HO_DENSE_INDEX[]
        Coconots.HO_DENSE_INDEX[] = 10
        try
            r1 = Coconots.ho_eval(prob, q, true; grad = :hessian, nthreads = 2)
            @test r1.value ≈ r0.value rtol = 1e-13
            @test r1.gradient ≈ r0.gradient rtol = 1e-12
            @test r1.hessian ≈ r0.hessian rtol = 1e-11
        finally
            Coconots.HO_DENSE_INDEX[] = old
        end
    end

    @testset "memory limit and covariate edge cases" begin
        y = rand(Xoshiro(2), 0:60, 60)
        old = Coconots.HO_MEM_LIMIT[]
        Coconots.HO_MEM_LIMIT[] = 1.0e6
        try
            @test_throws ErrorException Coconots.ho_eval(Coconots.HOProblem(y, 4), vcat(2.0, fill(0.05, 15), 0.2), true)
        finally
            Coconots.HO_MEM_LIMIT[] = old
        end
        # nonpositive lambda_t (identity link): infinite value, zero gradient
        y2 = rand(Xoshiro(4), 0:5, 40)
        r = Coconots.ho_eval(Coconots.HOProblem(y2, 2), [0.1, 0.1, 0.1, -1.0], false;
            xreg = ones(40, 1), link = "identity")
        @test isinf(r.value) && all(iszero, r.gradient)
        # value only and gradient only
        q = vcat(2.0, 0.1, 0.1, 0.1)
        r = Coconots.ho_eval(Coconots.HOProblem(y2, 2), q, false; grad = :none)
        @test r.gradient === nothing && r.hessian === nothing
        @test_throws ArgumentError Coconots.ho_eval(Coconots.HOProblem(y2, 2), q, true)
    end

    @testset "memory limit, gate and single-window tables" begin
        old = Coconots.ho_mem_limit(8e9)
        @test Coconots.HO_MEM_LIMIT[] == max(min(8e9, 0.4 * Sys.total_memory()), Coconots.HO_MEM_CAP)
        Coconots.ho_mem_limit(-123.0)
        @test Coconots.HO_MEM_LIMIT[] == 123.0
        Coconots.ho_mem_limit(-old)
        @test Coconots.HO_MEM_LIMIT[] == old
        @test Coconots.ho_with_mem_limit(() -> Coconots.HO_MEM_LIMIT[], 0) == Coconots.HO_MEM_CAP
        @test Coconots.HO_MEM_LIMIT[] == old
        gate = Coconots.HOMemGate(1000.0, 0.5)
        Coconots.ho_gate_acquire!(gate, 300.0)
        waiter = Threads.@spawn Coconots.ho_gate_acquire!(gate, 300.0)   # 200 free: waits
        sleep(0.1)
        @test !istaskdone(waiter)
        Coconots.ho_gate_release!(gate, 300.0)
        wait(waiter)
        @test gate.free == 200.0
        # the closure tables of one window give the dense table values
        th = Coconots.ho_clamp_rates(2.0 .* Coconots.ho_rates([0.2, 0.1, 0.15], 2))
        for (gp, K) in ((false, 1), (true, 7))
            w = Coconots.ho_borel(gp ? 0.2 : 0.0, K, gp)
            run, den = Coconots.ho_cond_run(2, th, w, K, [4, 3], 6)
            P1 = Coconots.ho_table(th, w, K, (5, 4, 7))
            P0 = Coconots.ho_table(Coconots.ho_margin(th, 2), w, K, (5, 4))
            @test run ≈ [P1[5, 4, r + 1] for r in 0:6] rtol = 1e-12
            @test den ≈ P0[end] rtol = 1e-12
        end
    end

    @info "generic fast evaluation: maximum errors" maxerr
end
