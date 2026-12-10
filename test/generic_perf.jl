# Fast evaluation (run-based layout, adjoint gradient, blocked-tangent Hessian, greedy threads) against the
# C++ fixtures and the ForwardDiff reference of the generic core.
using ForwardDiff
using Random
using Test

include("fixtures/generic_fixtures.jl")

@testset "generic fast evaluation" begin
    relerr(a, b) = maximum(abs.(a .- b)) / max(maximum(abs.(b)), floatmin())
    maxerr = Dict("value" => 0.0, "gradient" => 0.0, "hessian" => 0.0, "ad_gradient" => 0.0, "ad_hessian" => 0.0)
    nth = 2

    @testset "against the C++ fixtures (value, adjoint gradient, forward-over-adjoint Hessian)" begin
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

    @testset "adjoint against ForwardDiff of ho_negloglik" begin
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
    end

    @testset "weights derivative" begin
        for eta in (0.0, 1e-3, 0.2, 0.9), K in (1, 6)
            w, dw = Coconots.ho_borel_dw(eta, K, true)
            @test dw ≈ ForwardDiff.derivative(e -> Coconots.ho_borel(e, K, true), eta) atol = 1e-12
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
                                    (4, 120, 8, false, true))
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
