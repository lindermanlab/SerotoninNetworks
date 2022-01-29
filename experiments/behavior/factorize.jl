# using Pkg 
# Pkg.activate(joinpath(@__DIR__, "../../dev/"))
# Pkg.instantiate()

using Revise
using Random
using LinearAlgebra: norm

using SerotoninNetworks




# Parameters
seed_range = 1:5
k_range = 1:50
hidden_pc = 0.10

num_k = length(k_range)
num_seed = length(seed_range)




# Construct moseq data
# ids = get_all_ids()
# mice = make_mice(ids; use_fos=false)

X = mapreduce(m -> reshape(get_syllable_distribution(m, 4), 1, :), vcat, mice)
m, b = size(X)

history = (train_error=zeros(num_k), test_error=zeros(num_k))

for seed in seed_range
    Random.seed!(seed)
    M = rand(m, b) .> hidden_pc

    for k in k_range
        # Create mask and low rank model
        model = MatrixFactorization(X, k, loss=MaskedLoss(SquareLoss(1.0), M))

        # Fit model with PGD
        (w, h), hist = projected_gradient_descent(model; η=1e-2, num_iters=100)

        history.train_error[k] += norm(M .* (w*h' - X)) / (norm(M .* X) * num_seed)
        history.test_error[k] += norm((1 .- M) .* (w*h' - X)) / (norm((1 .- M) .* X) * num_seed)
    end
end




# Optional debugging code
using Plots

plot(history.train_error, label="train", lw=2)
plot!(history.test_error, label="test", lw=2)