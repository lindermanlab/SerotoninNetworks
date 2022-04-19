include("util.jl")

using StatsBase: mean
using LinearAlgebra: norm
using Random


# Parameters
Random.seed!(0)
K_range = 25:25
λ_range = [10f1]
λ1(λ) = (5λ, 0)
λ2(λ) = (0, λ)
hidden_pc = 0.1
alg_params = (opt=Flux.RMSProp(1f-1), num_iters=200, lower=(0f0, -Inf))


# Load data
_bson_file = BSON.load(FOS_DATA)
X0, dims, drugs, ids = [_bson_file[k] for k in [:X, :dims, :drugs, :ids]]

# Drop dead voxels
alive_voxels = (sum(X0, dims=1) .> 25)[1, :]
num_voxels = size(X0, 2)
X0 = X0[:, alive_voxels]

# Normalize by mouse total fos intensity
# We do this because batch effects were much larger than drug group effects on total fos
X = X0 ./ (sum(X0, dims=2) / 1f6)

# Transform to log space
X = log.(X .+ 1)
saline = mean(X[drugs .== 10, :], dims=1)
X = Float32.(X .- saline)

# Create mask
M_train = rand(size(X)...) .> hidden_pc
M_obs = (X0 .> 0)  # Include all empty voxels in the mask, since these were "unobserved"
M = M_train .& M_obs

# Save inputs
params = (K_range=K_range, hidden_pc=hidden_pc, drugs=drugs, ids=ids, dims=dims, num_voxels=num_voxels)
bson(fos_factor_results_path("inputs"), X=X, M=M_train, saline=saline, M0=M_obs, alive_voxels=alive_voxels, params=params)

# Fit with matrix factorization
#results = Dict()
for k in K_range
    for (i, λ) in enumerate(λ_range)
        model = MatrixFactorization(X, k, loss=MaskedLoss(SquareLoss(1f0), M))
        @time (W, H), hist = projected_gradient_descent(model; λ1=λ1(λ), λ2=λ2(λ), alg_params...)

        @show hist[end-4:end]

        train_err = norm(M .* (W*H' - X))^2 / norm(M .* X)^2
        test_err = norm(M_obs .* (1 .- M) .* (W*H' - X))^2 / norm(M_obs .* (1 .- M) .* X)^2
        @show k, λ, train_err, test_err
        println("")

        #results[k] = (W=W, H=H, hist=hist, test_err=test_err, train_err=train_err)
        bson(
            fos_factor_results_path("results_$(k)_$(i)"), 
            W=W, H=H, hist=hist, test_err=test_err, train_err=train_err
        )
    end
end