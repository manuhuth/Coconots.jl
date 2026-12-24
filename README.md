# Coconots

<a href="https://github.com/manuhuth/Coconots.jl/actions/workflows/CI.yml?query=branch%3Amain">
    <img src="https://github.com/manuhuth/Coconots.jl/actions/workflows/CI.yml/badge.svg?branch=main" alt="CI"/>
</a>
<a href="https://codecov.io/gh/manuhuth/Coconots.jl">
    <img src="https://codecov.io/gh/manuhuth/Coconots.jl/branch/main/graph/badge.svg" alt="Coverage"/>
</a>
<a href="https://github.com/JuliaTesting/Aqua.jl">
    <img src="https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg" alt="Aqua QA"/>
</a>
<a href="https://julialang.org">
    <img src="https://img.shields.io/badge/Julia-1.10%2B-9558B2.svg?logo=julia&logoColor=white" alt="Julia 1.10+"/>
</a>
<a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"/>
</a>
<a href="https://www.repostatus.org/#active">
    <img src="https://www.repostatus.org/badges/latest/active.svg" alt="Project Status: Active"/>
</a>

The `Coconots` package provides a robust and user-friendly Julia framework for analyzing time series consisting of low counts. Likelihood-based methods for model fitting, assessment and prediction analysis of some convolution-closed count time series model are provided. The marginal distribution can be Poisson or Generalized Poisson. Regression effects can be modelled via time varying innovation rates. 

## Key Features

- Integer autoregressive models of orders 1 to 4 (generic subset-component model of the R package `coconots`)
- Supports Poisson and generalized Poisson distributions
- Inclusion of covariates with customizable link functions
- Efficient likelihood-based inference and forecasting: type-stable,
  allocation-light convolution kernels with precomputed lookup tables
- Active-set Newton method with exact derivatives and an optimality certificate (generic fit);
  Optimization.jl-based fit of orders 1 and 2 with `legacy = true`
- Comprehensive tools for model validation and diagnostics

## Installation

Install directly via Github:

```julia
using Pkg
#Pkg.add("Coconots") #Adding the package from the general repository will be available soon
Pkg.add(url="https://github.com/manuhuth/Coconots.jl")
```

## Usage Examples

All parameter vectors have lambda first: `lambda, alpha[, eta]` (order 1),
`lambda, alpha1, alpha2, alpha3[, eta]` (order 2) and, for orders 3 and 4, one
alpha per nonempty lag set (ordered by size, then lexicographically). With
covariates there is no `lambda`: `alpha[s][, eta], beta1, ..., betak`.

### Simulating Integer Autoregressive Time Series

```julia
using Coconots
using Random

Random.seed!(3)
n = 100

# First-order Generalized Poisson model: lambda, alpha, eta
data = cocoSim("GP", 1, [0.7, 0.3, 0.2], n)

# Second-order model: lambda, alpha1, alpha2, alpha3, eta
data2 = cocoSim("GP", 2, [0.7, 0.2, 0.05, 0.1, 0.2], n)

# Several paths (an nrep x n matrix), a given start, a given random number generator
paths = cocoSim("Poisson", 3, [0.7, 0.1, 0.1, 0.05, 0.02, 0.02, 0.02, 0.02], n;
    nrep = 5, rng = MersenneTwister(1))
```

### Model Fitting

```julia
fit = cocoReg("GP", 1, data)
fit2 = cocoReg("GP", 2, data2)
fit3 = cocoReg("Poisson", 3, paths[1, :])

fit["parameter"], fit["par_names"], fit["se"], fit["status"]
```

The default fit is the generic model of the R package for orders 1 to 4:
an active-set Newton method with exact derivatives and a certificate of
optimality (orders 1 and 2: after box-constrained L-BFGS-B); standard errors
are `NaN` for coefficients on an active boundary. `legacy = true` runs the frozen code of version 0.2.1
(orders 1 and 2 only; Optimization.jl solvers via `optimizer`, `adtype`,
`box_constrained`), with the parameters in the same lambda-first layout.
The key contract of the returned `Dict` is documented in `?cocoReg`.

Computations use `Threads.nthreads()` threads; start Julia with
`julia --threads=8` (or set `JULIA_NUM_THREADS`). Results do not depend on
the number of threads.

### Model Diagnostics

```julia
compute_scores(fit)            # logarithmic, quadratic, ranked probability score
cocoPit(fit; n_bins = 10)      # non-randomized PIT histogram
cocoResid(fit)                 # conditional mean, residuals, Pearson residuals
cocoBoot(fit; lags = 1:21, n_bootstrap = 1000)   # bootstrap ACF envelope, key "acfs"

# one-step pmf given the last observations (no covariates)
cocoDensity(0:5, data[end:end], fit["parameter"])
cocoCdf(0:5, data[end:end], fit["parameter"])
```

### Forecasting

```julia
cocoPredictOneStep(fit)                 # exact pmf, support until 1 - epsilon of the mass
cocoPredictKsteps(fit, 3; number_simulations = 1000)
```

Step 1 of `cocoPredictKsteps` is the exact one-step pmf unless
`simulate_one_step_ahead = true`.

### Using Covariates with Link Functions

```julia
covariates = reshape(sin.(1:n) .+ 4.2, :, 1)
parameter_cov = [0.3, 0.2, 0.7]  # alpha, eta, beta

data_cov = cocoSim("GP", 1, parameter_cov, n; covariates = covariates, link = "log")
fit_cov = cocoReg("GP", 1, data_cov; covariates = covariates, link = "log")

# forecasts need the covariates of the forecast times
cocoPredictOneStep(fit_cov; covariates = [4.0])
cocoPredictKsteps(fit_cov, 2; covariates = reshape([4.0, 4.1], :, 1))
```

## Documentation

A detailed documentation is planned to be available soon.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## References
- Jung, R. C., & Tremayne, A. R. (2011). Convolution-closed models for count time series with applications. *Journal of Time Series Analysis*, 32(3), 268-280.
- Joe, H. (1996). Time Series Models with Univariate Margins in the Convolution-Closed Infinitely Divisible Class. *Journal of Applied Probability*, 33(3), 664-677.
