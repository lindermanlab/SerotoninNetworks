using Pkg; 
Pkg.activate(@__DIR__)
# Pkg.instantiate()
using Random
using LinearAlgebra: norm

using Revise
using SerotoninNetworks




# ===
# NMF
# === 

# Generate some data
Random.seed!(737)

M, D = 190, 10
k = 3
W_true, H_true = rand(m, k), rand(n, k)
X_true = W_true * H_true'
y = argmax(X[m, :] for m in 1:M)

Y = one_hot(y); error()

# Construct model
model = CrossEntropyFactorization(Y, k, 1.0)

# Fit model with PGD
params, loss_hist = projected_gradient_descent(model; η=10.0, num_iters=100)

@show norm(params[1] * params[2]' - X) / norm(X)




# ===
# Masked Model
# ===
println("\n\n\n")
M = rand(m, n) .< 0.05  # Keep 5% of the data
println("$(sum(M)) of $(length(M)) entries available.")
masked_model = MatrixFactorization(M .* X, k, loss=MaskedLoss(SquareLoss(1.0), M))

masked_params, masked_loss_hist = 
    projected_gradient_descent(masked_model; η=10.0, num_iters=100)

masked_resid = predict(masked_model, masked_params) - X

println("Masked train loss: $(norm(M .* masked_resid) / norm(M .* X))") 
println("Masked test loss: $(norm((.!M) .* masked_resid) / norm((.!M) .* X))")
@show norm(masked_params[1] * masked_params[2]' - X) / norm(X)





# ===
# Collective Factorization
# ===
println("\n\n\n")

# Generate more data
# We'll use the matrix `X` generated for the NMF experiment
# And a new matrix `Y`
# And another matrix `Z`
# Note: this is 

p = 1000
d = 500
R_true, Q_true = rand(p, k), rand(d, k)

Y = H_true * R_true'
Z = W_true * Q_true'

# Construct model, aka the gigafactory
model_X = nmf_model  # X ≈ W * H'
model_Y = MatrixFactorization(Y, k)  # Y ≈ H * R'
model_Z = MatrixFactorization(Z, k)  # Z ≈ W * Q'

# Read: model 1 uses parameters 1 and 2, model 2 uses parameters 2 and 3, etc
dims = [
    [1, 2],
    [2, 3],
    [1, 4],
]  

cmf_model = CollectiveFactorization([model_X, model_Y, model_Z], dims)

# Fit model with PGD
cmf_params, cmf_loss_hist = projected_gradient_descent(cmf_model; η=10.0, num_iters=100)

@show norm(cmf_params[1] * cmf_params[2]' - X) / norm(X)
@show norm(cmf_params[2] * cmf_params[3]' - Y) / norm(Y)
@show norm(cmf_params[1] * cmf_params[4]' - Z) / norm(Z)




# # ===
# # Tensors
# # === 

# # Now let's make a tensor
# XX = rand(m, n, d)  # TODO we need a tensor predict function

# # Construct model
# tensor_model = TensorFactorization(XX, k)

# # Fit model with PGD
# @time tensor_params, tensor_loss_hist = 
#     projected_gradient_descent(tensor_model; η=100.0, num_iters=10)

# tensor_loss_hist