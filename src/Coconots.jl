module Coconots

using LinearAlgebra: ColumnNorm, diag, inv, qr
using Random
using Statistics: cor, mean, quantile!, var
using StatsBase: autocor
using DataFrames: DataFrame
using FreqTables
using SpecialFunctions: SpecialFunctions, logfactorial
using ForwardDiff
using Optimization
using OptimizationOptimJL
using Optim: Fminbox, LBFGS, LineSearches, NelderMead
using Base.Threads: @threads, nthreads

include("Utils.jl")
include("LinkFunctions.jl")
include("CountDistributions.jl")
include("Likelihood.jl")
include("Bounds.jl")
include("StartingValues.jl")
include("CocoReg.jl")
include("CocoSim.jl")
include("CocoPredict.jl")
include("CocoBoot.jl")
include("Scores.jl")
include("generic/Rates.jl")
include("generic/Recursion.jl")
include("generic/Layout.jl")
include("generic/Order12.jl")
include("generic/Derivatives.jl")
include("generic/Newton.jl")
include("generic/Fit.jl")
include("generic/FitRun.jl")
include("generic/Sim.jl")
include("generic/Assess.jl")
include("API.jl")
include("PreCompilation.jl")

end
