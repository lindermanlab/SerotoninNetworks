include("../fos/util.jl")

using StatsBase: mean
using LinearAlgebra: norm
using Random




# Parameters
Random.seed!(0)

SHOULD_DEMEAN_BEHAVIOR = true

K = 25

NUM_EPOCHS = 12
NUM_POSITION = 10

factor_names = (
    "mouse",
    "fos",
    "seq",
    "pos",
    "epoch"
)

# Lower bounds of each factor
if SHOULD_DEMEAN_BEHAVIOR
    # In this case, we let moseq components by negative
    # We don't allow position or time components to be negative since
    # we consider moseq to be the "primary variable" and position/time to 
    # be "condition variables"
    lower = (0f0, -Inf, -Inf, 0f0, 0f0)
else
    lower = (0f0, -Inf, 0f0, 0f0, 0f0)
end

# Sparsity parameters
if SHOULD_DEMEAN_BEHAVIOR
    λ1 = (1f5, 0, 5f1, 0, 0)
else
    λ1 = (1f5, 0, 0, 0, 0)
end

# L2 regularization parameters
λ2 = (0, 100f0, 0, 0, 0)

# Percent of data withheld for test set
hidden_pc_behavior = 0.20

opt = Flux.RMSProp(1f-1)
num_iters = 200

results_name = "joint"




# Load fos data
fos_data = BSON.load(fos_factor_results_path("inputs"))

Xf = fos_data[:X]

Mf_train, Mf_obs = fos_data[:M], fos_data[:M0]
Mf = Mf_train .* Mf_obs




# Load behavioral data
make_data(keys, e) = map(m -> get_behavior_distribution(m, e; keys=keys), mice)

ids = get_all_ids()
mice = make_mice(ids; use_fos=false, num_position_bins=NUM_POSITION)

Xb = permutedims(
    reduce((a, b) -> cat(a, b, dims=4), make_data(["syllables", "position"], NUM_EPOCHS)), 
    (4, 1, 2, 3)
)

saline_behavior = mean(Xb, dims=1)

if SHOULD_DEMEAN_BEHAVIOR
    Xb .-= saline_behavior
    results_name = results_name * "_bd"
end

@show results_name
    

Mb = rand(size(Xb)...) .> hidden_pc_behavior



# =====
# Set up joint model
# =====
model_f = MatrixFactorization(Xf, K, loss=MaskedLoss(SquareLoss(1f2), Mf))
model_b = TensorFactorization(Xb, K, loss=MaskedLoss(SquareLoss(1f-2), Mb))

dims = [[1, 2], [1, 3, 4, 5]]  
model = CollectiveFactorization([model_f, model_b], dims)




# =====
# Solve joint model
# =====
alg_params = (opt=opt, num_iters=num_iters, lower=lower, λ1=λ1, λ2=λ2, verbose=true)
@time θ, history = projected_gradient_descent(model; alg_params...)




# =====
# Report variance explained
# =====
R = SerotoninNetworks.residual(model, θ)
get_error(R, X, M) = norm(M .* R)^2 / norm(M .* X)^2
err = (
    ftr=get_error(R[1], Xf, Mf), 
    fte=get_error(R[1], Xf, Mf_obs .* (1 .- Mf_train)), 
    btr=get_error(R[2], Xb, Mb), 
    bte=get_error(R[2], Xb, 1 .- Mb)
)
println("Fos Train Error: $(err.ftr)")
println("Fos Test Error: $(err.fte)")
println("Behavior Train Error: $(err.btr)")
println("Behavior Test Error: $(err.bte)")

@show history[end-5:end]

# Save results
results = (θ=map(θi -> Float32.(θi), θ), hist=history, err=err)
bson(fos_factor_results_path(results_name); results...)

