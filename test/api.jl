# Public interface: lambda-first layout, key contract, generic path and legacy dispatch.

@testset "public API" begin
    pars = Dict(("Poisson", 1) => [1.0, 0.3], ("GP", 1) => [1.0, 0.3, 0.1], ("Poisson", 2) => [1.0, 0.2, 0.1, 0.1],
        ("GP", 2) => [1.0, 0.2, 0.1, 0.1, 0.1], ("Poisson", 3) => [1.0, 0.15, 0.1, 0.05, 0.02, 0.02, 0.02, 0.02],
        ("Poisson", 4) => vcat(1.0, fill(0.04, 15)))
    contract = ["parameter", "par_names", "covariance_matrix", "se", "log_likelihood", "type", "order", "data",
        "covariates", "link", "starting_values", "status", "active", "warnings", "gradient", "hessian", "legacy"]
    for ((type, order), par) in sort(collect(pars); by = first)
        @testset "$type $order" begin
            Random.seed!(10 * order)
            n = order >= 3 ? 80 : 120
            data = cocoSim(type, order, par, n)
            @test length(data) == n
            fit = cocoReg(type, order, data; threads = 2)
            @test all(haskey.(Ref(fit), contract))
            @test fit["legacy"] === false && fit["status"] isa String && fit["warnings"] isa Vector{String}
            @test length(fit["parameter"]) == length(par) == length(fit["par_names"])
            @test fit["par_names"][1] == "lambda"
            @test size(fit["covariance_matrix"]) == (length(par), length(par))
            sc = compute_scores(fit; max_x = 5)
            @test all(isfinite, (sc["logarithmic_score"], sc["quadratic_score"], sc["ranked_probability_score"]))
            pit = cocoPit(fit; n_bins = 10)
            @test length(pit["Pit_values"]) == 10 && pit["J"] == 11 && isapprox(sum(pit["Pit_values"]), 1; atol = 1e-8)
            rs = cocoResid(fit)
            @test length(rs["residuals"]) == n - order
            boot = cocoBoot(fit; lags = 1:3, n_bootstrap = 20)
            @test size(boot["acfs"]) == (20, 3) && !haskey(boot, "pacfs") && length(boot["in_interval"]) == 3
            one = cocoPredictOneStep(fit)
            @test isapprox(sum(one["density"]), 1; atol = 1e-6)
            kst = cocoPredictKsteps(fit, 2; number_simulations = 30)
            @test kst["length"] == 2
            @test isapprox(sum(kst["prediction_1"].frequency), 1; atol = 1e-6)
            # the exact one-step pmf agrees with the stand-alone density
            past = Int.(data[(end - order + 1):end])
            x = one["x"][1:5]
            @test cocoDensity(x, past, fit["parameter"]) ≈ one["density"][1:5]
            @test cocoCdf(x, past, fit["parameter"]) ≈ cumsum(one["density"])[1:5]
        end
    end

    @testset "simulation options" begin
        a = cocoSim("GP", 2, pars[("GP", 2)], 30; nrep = 4, rng = MersenneTwister(1))
        b = cocoSim("GP", 2, pars[("GP", 2)], 30; nrep = 4, rng = MersenneTwister(1))
        @test size(a) == (4, 30) && a == b
        @test length(cocoSim("Poisson", 1, [1.0, 0.3], 10; init = [2])) == 10
        @test_throws ArgumentError cocoSim("Poisson", 1, [1.0, 0.3], 10; n_burn_in = 5)
        @test_throws ArgumentError cocoSim("Poisson", 1, [1.0, 0.3], 10; nrep = 2, legacy = true)
        @test_throws ArgumentError cocoReg("Poisson", 3, fill(2, 30); legacy = true)
    end

    @testset "legacy layout is lambda first and agrees with the generic fit" begin
        Random.seed!(5)
        data = cocoSim("GP", 2, pars[("GP", 2)], 400)
        g = cocoReg("GP", 2, data; threads = 2)
        l = cocoReg("GP", 2, data; legacy = true)
        @test l["legacy"] && l["status"] == "legacy" && l["par_names"] == g["par_names"]
        @test isapprox(l["parameter"], g["parameter"]; atol = 2e-2)
        @test isapprox(l["log_likelihood"], g["log_likelihood"]; atol = 1e-2)
        @test isapprox(l["se"], g["se"]; rtol = 0.1, atol = 1e-2)
        @test cocoPredictOneStep(l)["prediction_mode"] == cocoPredictOneStep(g; max = 10)["prediction_mode"]
        @test haskey(cocoBoot(l; lags = 1:3, n_bootstrap = 10), "acfs")
        @test isapprox(cocoPit(l; n_bins = 10)["Pit_values"], cocoPit(g; n_bins = 10)["Pit_values"]; atol = 2e-2)
    end

    @testset "covariates" begin
        Random.seed!(8)
        n = 150
        X = hcat(ones(n), sin.((1:n) ./ 10))
        data = cocoSim("Poisson", 1, [0.3, 0.4, 0.5], n; covariates = X)
        fit = cocoReg("Poisson", 1, data; covariates = X, threads = 2)
        @test length(fit["parameter"]) == 3
        @test fit["par_names"] == ["alpha", "beta1", "beta2"]
        @test size(cocoBoot(fit; lags = 1:3, n_bootstrap = 10)["acfs"]) == (10, 3)
        Xf = hcat(ones(2), [0.1, 0.2])
        @test cocoPredictKsteps(fit, 2; number_simulations = 20, covariates = Xf)["length"] == 2
        @test isapprox(sum(cocoPredictOneStep(fit; covariates = Xf[1, :])["density"]), 1; atol = 1e-6)
        @test_throws ArgumentError cocoPredictOneStep(fit)
    end
end
