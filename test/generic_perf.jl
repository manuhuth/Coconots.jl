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
            alpha = collect(1.0:(2^p - 1)) ./ 4^p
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
