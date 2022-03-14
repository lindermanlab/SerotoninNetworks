include("util.jl")

using StatsBase: mean
using LinearAlgebra: norm
using Random


# Parameters
Random.seed!(0)
K_range = 1:15
hidden_pc = 0.2


# Load data
_bson_file = BSON.load(FOS_DATA)
X0, dims, drugs, ids = [_bson_file[k] for k in [:X, :dims, :drugs, :ids]]


# Transform to log space
X = log.(X0 .+ 1)
saline = mean(X[drugs .== 10, :], dims=1)
X = X .- saline


# Create mask
M = rand(size(X)...) .> hidden_pc


# Fit with matrix factorization
results = Dict()
for k in K_range
    model = MatrixFactorization(X, k, loss=MaskedLoss(SquareLoss(1f0), M))
    @time (W, H), hist = projected_gradient_descent(model; η=1f0, num_iters=30, λ2=1f2, lower=(0f0, -Inf))

    test_err = norm((1 .- M) .* (W*H' - X)) / norm((1 .- M) .* X)
    @show k, test_err

    results[k] = (W=W, H=H, hist=hist, err=test_err)
end
results["X"] = X
results["M"] = M
results["params"] = (K_range=K_range, hidden_pc=hidden_pc, drugs=drugs, ids=ids, dims=dims)

bson(FOS_FACTOR_RESULTS, results)