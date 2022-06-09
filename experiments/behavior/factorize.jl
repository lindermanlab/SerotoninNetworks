using Pkg 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))

import JLD

using Revise
using Random
using LinearAlgebra: norm
using StatsBase: mean

using SerotoninNetworks




# Parameters
seed_range = 1:25
k_range = 1:100
hidden_pc = 0.20

num_k = length(k_range)
num_seed = length(seed_range)




# Construct moseq data
ids = get_all_ids()
mice = make_mice(ids; use_fos=false)
m = length(mice)

make_data(keys, e) = map(m -> get_behavior_distribution(m, e; keys=keys), mice)
colnorms(X) = sqrt.(sum(x -> x^2, X, dims=1))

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

# flatten as a config fewer factors to explain the data 168 (mice)
models = Dict()
models["matrix"] = X -> reshape(X, m, :)


flatten = true
if flatten
    models["tensor"] = X -> reshape(X, m, :)
else
    models["tensor"] = X -> X
end

results = Dict{Any, Any}("drugs" => [m.drug for m in mice], "data" => data)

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

            # Normalize parameters so that first component (mice)
            # contains all the magnitude information
            ω = colnorms.(θ)
            ω1 = reduce((a, b) -> a .* b, ω)
            
            θ = Tuple(θi ./ ωi for (θi, ωi) in zip(θ, ω))
            θ[1] .*= ω1

            history.train_error[k, seed] += norm(M .* (X̂ - X)) / Z_train
            history.test_error[k, seed] += norm((1 .- M) .* (X̂ - X)) / Z_test
            history.θ[k, seed] = θ
        end
    end

    results[(data_id, model_id)] = history
end




# Save results
RESULTS_PATH = joinpath(@__DIR__, "results")
mkpath(RESULTS_PATH)

JLD.save(joinpath(RESULTS_PATH, "factorize_full.jld"),  "results", results)




# Optional debugging code
# using Plots

# plot(mean(history.train_error, dims=2), label="train", lw=2)
# plot!(mean(history.test_error, dims=2), label="test", lw=2)


# Loading factors
# num_factors = 10
# _f = JLD.load("results/factorize.jld")["results"]
# reduced_results = Dict(k => v.θ[1:K, 1] for (k, v) in results if typeof(k) <: Tuple)
# JLD.save("results/factorize_reduced.jld")

