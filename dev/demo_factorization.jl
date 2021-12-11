using Pkg; 
Pkg.activate(".")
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

m, n = 190, 50
k = 3
W_true, H_true = rand(m, k), rand(n, k)
X = W_true * H_true'

# Construct model
nmf_model = MatrixFactorization(X, k)

# Fit model with PGD
params, loss_hist = projected_gradient_descent(nmf_model; η=10.0, num_iters=100)

@show norm(params[1] * params[2]' - X) / norm(X)




# ===
# Collective Factorization
# ===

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




# ===
# Tensors
# === 

# Now let's make a tensor
XX = rand(m, n, d)  # TODO we need a tensor predict function

# Construct model
tensor_model = TensorFactorization(XX, k)

# Fit model with PGD
@time tensor_params, tensor_loss_hist = 
    projected_gradient_descent(tensor_model; η=10.0, num_iters=10)

tensor_loss_hist