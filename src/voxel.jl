# Basic voxel model

mutable struct VoxelModel
    Q::Matrix
    a::Matrix
    w::Matrix
end

function VoxelModel(Q, K::Int, D::Int) 
    V = size(Q, 1)

    D_Q = MvNormal(zeros(V), Q)

    a = Matrix(rand(D_Q, K)')
    w = Matrix(rand(D_Q, D)')

    return VoxelModel(Q, a, w)
end

function sample(model::VoxelModel, drugs, T, α)
    # Unpack model
    Q, a, w = model.Q, model.a, model.w

    # Load dimensions
    M = length(drugs)
    V = size(Q, 1)

    N = zeros(M, V)
    for (m, v) in Iterators.product(1:M, 1:V)
        @views λ_mv = w[drugs[m], v] + T[:, m]' * a[:, v]
        N[m, v] = rand(Poisson(α[v] * exp(λ_mv)))
    end

    return N
end

function logprob(a, w, N, drugs, T, invQ, α)
    return loglike(a, w, N, drugs, T, α) + logprior(a, w, invQ)
end

function loglike(a, w, N, drugs, T, α)
    # Unpack dimensions
    K, V = size(a)
    D, V = size(w)
    M, V = size(N)

    scale = V

    lp = 0.0
    @inbounds for (m, v) in Iterators.product(1:M, 1:V)
        dm = drugs[m]
        @views log_λmv = w[dm, v] + T[:, m]'a[:, v]
        lp += (N[m, v] * log_λmv - α[v] * exp(log_λmv)) / scale
    end

    return lp
end

function logprior(a, w, invQ)
    # Unpack dimensions
    K, V = size(a)
    D, V = size(w)

    scale = V

    lp = 0.0
    for k in 1:K
        lp -= (1/2) * a[k, :]' * invQ * a[k, :] / scale
    end
    for d in 1:D
        lp -= (1/2) * w[d, :]' * invQ * w[d, :] / scale
    end

    return lp
end

function ∇logprob!(da, dw, a, w, N, drugs, T, invQ, α)
    # Unpack dimensions
    K, V = size(a)
    D, V = size(w)
    M, V = size(N)

    scale = V*M

    da .= 0
    dw .= 0

    # Likelihood term
    @inbounds for (m, v) in Iterators.product(1:M, 1:V)
        dm = drugs[m]
        @views log_λmv = w[dm, v] + T[:, m]'a[:, v]
        
        dw[dm, v] += (N[m, v] - α[v] * exp(log_λmv)) / scale
        @views @. da[:, v] += T[:, m] * (N[m, v] - α[v] * exp(log_λmv)) / scale
    end

    # Prior term
    da -= a * invQ / scale
    dw -= w * invQ / scale

    return da, dw
end

function ∇logprob(a, w, N, drugs, T, invQ, α)
    da = zeros(size(A))
    dw = zeros(size(W))

    return ∇logprob!(da, dw, a, w, N, drugs, T, invQ, α)
end

function train!(model::VoxelModel, train_obj, test_obj, grad!; η=1.0, num_iter=50)
    train_hist = [train_obj(model.a, model.w)]
    test_hist = [test_obj(model.a, model.w)]

    da, dw = zeros(size(model.a)), zeros(size(model.w))
    for _ in 1:num_iter
        grad!(da, dw, model.a, model.w)

        @. model.a += η*da
        @. model.w += η*dw
        
        push!(train_hist, train_obj(model.a, model.w))
        push!(test_hist, test_obj(model.a, model.w))
    end

    return train_hist, test_hist
end