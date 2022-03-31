include("util.jl")

using StatsBase: mean
using LinearAlgebra: norm
using Random


# Parameters
Random.seed!(0)
K_range = 1:25
λ_range = [0f0, 1f0, 10f0, 100f0]
λ1_pc = 0.5f0
λ2_pc = 1 - λ1_pc
hidden_pc = 0.2
alg_params = (η=1f0, num_iters=50, lower=(0f0, -Inf))


# Load data
_bson_file = BSON.load(FOS_DATA)
X0, dims, drugs, ids = [_bson_file[k] for k in [:X, :dims, :drugs, :ids]]


# Transform to log space
X = log.(X0 .+ 1)
saline = mean(X[drugs .== 10, :], dims=1)
X = Float32.(X .- saline)

# Create mask
M = rand(size(X)...) .> hidden_pc

# Save inputs
params = (K_range=K_range, hidden_pc=hidden_pc, drugs=drugs, ids=ids, dims=dims)
bson(fos_factor_results_path("inputs"), X=X, M=M, params=params)

# Fit with matrix factorization
#results = Dict()
for k in K_range
    for (i, λ) in enumerate(λ_range)
        model = MatrixFactorization(X, k, loss=MaskedLoss(SquareLoss(1f0), M))
        @time (W, H), hist = projected_gradient_descent(model; λ1=λ1_pc*λ, λ2=λ2_pc*λ, alg_params...)

        train_err = norm(M .* (W*H' - X)) / norm(M .* X)
        test_err = norm((1 .- M) .* (W*H' - X)) / norm((1 .- M) .* X)
        @show k, λ, train_err, test_err, hist[end-2:end]
        println("")

        #results[k] = (W=W, H=H, hist=hist, test_err=test_err, train_err=train_err)
        bson(
            fos_factor_results_path("results_$(k)_$(i)"), 
            W=W, H=H, hist=hist, test_err=test_err, train_err=train_err
        )
    end
end