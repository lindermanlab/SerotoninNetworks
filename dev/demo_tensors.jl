# using Pkg; 
# Pkg.activate(@__DIR__)
# Pkg.instantiate()

using Random
using LinearAlgebra: norm
using Tullio: @tullio

using Revise
using SerotoninNetworks


Random.seed!(129)


a, b, c = 180, 50, 4
k = 10

A, B, C = rand(a, k), rand(b, k), rand(c, k)
@tullio X[a, b, c, 1, 1] := A[a, k] * B[b, k] * C[c, k]

# Construct model
model = TensorFactorization(X, k)

# Fit model with PGD
params, history = projected_gradient_descent(model; η=1e-2, num_iters=100)
@show norm(predict(model, params) - X) / norm(X)
