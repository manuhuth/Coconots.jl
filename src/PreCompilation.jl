using PrecompileTools: @compile_workload

@compile_workload begin
    Random.seed!(1)
    let
        data1 = cocoSim("Poisson", 1, [1.0, 0.3], 60)
        fit1 = cocoReg("Poisson", 1, data1; threads = 1)
        compute_scores(fit1; max_x = 10)
        cocoPit(fit1; n_bins = 5)
        cocoResid(fit1)
        cocoBoot(fit1; lags = 1:5, n_bootstrap = 4)
        cocoPredictOneStep(fit1)
        cocoPredictKsteps(fit1, 2; number_simulations = 10)

        data2 = cocoSim("GP", 2, [0.25, 0.05, 0.1, 0.1, 0.1], 60)
        fit2 = cocoReg("GP", 2, data2; threads = 1)
        compute_scores(fit2; max_x = 10)
        cocoPredictOneStep(fit2)

        covariates = hcat(ones(60), sin.((1:60) ./ 6))
        data3 = cocoSim("GP", 1, [0.3, 0.1, 0.5, 0.2], 60; covariates = covariates, init = [1, 1])
        cocoReg("GP", 1, data3; covariates = covariates, threads = 1)
    end
end
