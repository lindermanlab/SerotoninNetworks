include("../fos/util.jl")

using StatsBase: mean
using LinearAlgebra: norm
using Random




# Parameters
Random.seed!(0)
K = 25
lower = (0f0, -Inf, 0f0, 0f0, 0f0)
λ1 = (200f0, 0, 0, 0)
λ2 = (0, 100f0, 0, 0)
hidden_pc_behavior = 0.20

η = 1f-1
num_iters = 250





# Load fos data
fos_data = BSON.load(fos_factor_results_path("inputs"))

Xf = fos_data[:X]

Mf_train, Mf_obs = fos_data[:M], fos_data[:M0]
Mf = Mf_train .* Mf_obs




# Load behavioral data
make_data(keys, e) = map(m -> get_behavior_distribution(m, e; keys=keys), mice)

ids = get_all_ids()
mice = make_mice(ids; use_fos=false)
Xb = permutedims(
    reduce((a, b) -> cat(a, b, dims=4), make_data(["syllables", "position"], 4)), 
    (4, 1, 2, 3)
)
Mb = rand(size(Xb)...) .> hidden_pc_behavior




# Set up joint model
model_f = MatrixFactorization(Xf, K, loss=MaskedLoss(SquareLoss(1f2), Mf))
model_b = TensorFactorization(Xb, K, loss=MaskedLoss(SquareLoss(1f-2), Mb))

dims = [[1, 2], [1, 3, 4, 5]]  
model = CollectiveFactorization([model_f, model_b], dims)




# Solve joint model
alg_params = (η=η, num_iters=num_iters, lower=lower, λ1=λ1, λ2=λ2, verbose=true)
@time θ, history = projected_gradient_descent(model; alg_params...)




# Report variance explained
R = SerotoninNetworks.residual(model, θ)
get_error(R, X, M) = norm(M .* R)^2 / norm(M .* X)^2
println("Fos Train Error: $(get_error(R[1], Xf, Mf))")
println("Fos Test Error: $(get_error(R[1], Xf, Mf_obs .* (1 .- Mf_train)))")
println("Behavior Train Error: $(get_error(R[2], Xb, Mb))")
println("Behavior Test Error: $(get_error(R[2], Xb, 1 .- Mb))")

@show history[end-5:end]

# Save results
results = (θ=map(θi -> Float32.(θi), θ), hist=history)
bson(fos_factor_results_path("joint"); results...)

