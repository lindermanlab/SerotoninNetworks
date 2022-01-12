using Pkg; 
Pkg.activate(".")
# Pkg.instantiate()
using Random
using LinearAlgebra: norm

using Revise
using SerotoninNetworks

DIR = joinpath(@__DIR__, "../")

## PARAMETERS

k = 10 

## DATA

# Load
ids = npzread(joinpath(DIR, "notebooks/IDs.npz"))
cfos = npzread(joinpath(DIR, "notebooks/cfos.npz"))
behaviour = npzread(joinpath(DIR, "notebooks/behaviour.npz"))
cfos_dims = size(cfos)
M = cfos_dims[1]
C = prod(cfos_dims[2:end])
_, E, MS, P, V = size(behaviour)
S = E*MS*P*V

# Make design matrices
Z = reshape(cfos, (M,C)) # Y ≈ B * D'

X = zeros(M, S) # X ≈ A * B'

Y = zeros(4, S) # Z ≈ A * C'
idx_map = reshape(collect(1:S), (E,MS,P,V))
for m in 1:M
    for s in 1:MS
        for e in 1:E
            for p in 1:P
                for v in 1:V
                    X[m, idx_map[e,s,p,v]] = behaviour[m,e,s,p,v]
                    Y[:, idx_map[e,s,p,v]] = Array([e,s,p,v])
                end
            end
        end
    end
end
Y = Y'

# FIT

function cmf_residual(model::CollectiveFactorization, params)
    X,Y,Z = model.data
    X_resid = norm(params[1] * params[2]' - X) / norm(X)
    Y_resid = norm(params[2] * params[3]' - Y) / norm(Y)
    Z_resid = norm(params[1] * params[4]' - Z) / norm(Z)
    return [X_resid, Y_resid, Z_resid]
end

function fit_predict_collective_factorization(X, Y, Z, k; cross_val=false, test_split=0.2)

    # Masked model
    if cross_val
        M = rand(m, n) .< test_split  
        println("$(sum(M)) of $(length(M)) entries available.")
        model_X = MatrixFactorization(M .* X, k, loss=MaskedLoss(SquareLoss(1.0), M))
    else
        model_X = MatrixFactorization(X, k) 
    end

    model_Y = MatrixFactorization(Y, k)
    model_Z = MatrixFactorization(Z, k) 

    dims = [
        [1, 2],
        [2, 3],
        [1, 4],
    ]  

    # Fit the model
    cmf_model = CollectiveFactorization([model_X, model_Y, model_Z], dims)
    cmf_params, cmf_loss_hist = projected_gradient_descent(cmf_model; η=10.0, num_iters=100)
 
    # Extract parameters
    A = cmf_params[1]
    B = cmf_params[2]
    C = cmf_params[3]
    D = cmf_params[4]

    # Compute losses
    X_resid, Y_resid, Z_resid = cmf_residual(cmf_model, cmf_params)
    X_loss = norm(X_resid) / norm(X)
    Y_loss = norm(Y_resid) / norm(Y)
    Z_loss = norm(Z_resid) / norm(Z)

    loss = Dict("X"=>X_loss, "Y"=>Y_loss, "Z"=>Z_loss, "hist"=>cmf_loss_hist)

    if cross_val
        train_loss = norm(M .* X_resid) / norm(M .* X)
        test_loss = norm((.!M) .* X_resid) / norm((.!M) .* X)
        loss["train"] = train_loss
        loss["test"] = test_loss
    end

    return [A,B,C,D], loss
end