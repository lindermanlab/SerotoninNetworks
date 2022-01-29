using Pkg 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))
Pkg.instantiate()

import JLD

using Revise
using Random
using LinearAlgebra: norm
using StatsBase: mean

using SerotoninNetworks




# Parameters
seed_range = 1:20
k_range = 1:50
hidden_pc = 0.10

num_k = length(k_range)
num_seed = length(seed_range)




# Construct moseq data
ids = get_all_ids()
mice = make_mice(ids; use_fos=false)
m = length(mice)

make_data(keys, e) = map(m -> get_behavior_distribution(m, e; keys=keys), mice)

data = Dict()
data["s"] = reduce(vcat, adjoint.(make_data(["syllables"], 1)))
data["se"] = permutedims(
    reduce((a, b) -> cat(a, b, dims=3), make_data(["syllables"], 4)), 
    (3, 1, 2)
)
data["sep"] = permutedims(
    reduce((a, b) -> cat(a, b, dims=4), make_data(["syllables", "position"], 4)), 
    (4, 1, 2, 3)
)
data["sepv"] = permutedims(
    reduce((a, b) -> cat(a, b, dims=5), make_data(["syllables", "position", "velocity"], 4)), 
    (5, 1, 2, 3, 4)
)

models = Dict()
models["matrix"] = X -> reshape(X, m, :)
models["tensor"] = X -> X

results = Dict()

for ((data_id, X_raw), (model_id, f)) in Iterators.product(data, models)

    history = (
        train_error=zeros(num_k, num_seed), 
        test_error=zeros(num_k, num_seed),
        θ=Matrix{Any}(undef, num_k, num_seed),
    )
    X = f(X_raw)

    for seed in seed_range
        Random.seed!(seed)
        M = rand(size(X)...) .> hidden_pc

        Z_train = norm(M .* X)
        Z_test = norm((1 .- M) .* X)

        for k in k_range
            # Create mask and low rank model
            model = TensorFactorization(X, k, loss=MaskedLoss(SquareLoss(1.0), M))

            # Fit model with PGD
            θ, hist = projected_gradient_descent(model; η=1e-2, num_iters=100)
            X̂ = predict(model, θ)

            history.train_error[k, seed] += norm(M .* (X̂ - X)) / Z_train
            history.test_error[k, seed] += norm((.! M) .* (X̂ - X)) / Z_test
            history.θ[k, seed] = θ
        end
    end

    results[(data_id, model_id)] = history
end




# Save results
RESULTS_PATH = joinpath(@__DIR__, "results")
mkpath(RESULTS_PATH)

JLD.save(joinpath(RESULTS_PATH, "factorize.jld"),  "results", results)




# Optional debugging code
# using Plots

# plot(mean(history.train_error, dims=2), label="train", lw=2)
# plot!(mean(history.test_error, dims=2), label="test", lw=2)