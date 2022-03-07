include("util.jl")


# Parameters
K = 3


# Load data
_bson_file = BSON.load(FOS_DATA)
X0, dims, drugs, ids = [_bson_file[k] for k in [:X, :dims, :drugs, :ids]]


# Transform to log space
X = log.(X0 .+ 1)


# Fit with matrix factorization
model = MatrixFactorization(X, K, loss=SquareLoss(Float32(1.0)))
@time θ, hist = projected_gradient_descent(model; η=1f2, num_iters=30)

