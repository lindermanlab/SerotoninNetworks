# For fitting matrix factorizations (quickly)

abstract type AbstractLoss end

(l::AbstractLoss)(x) = compute(l, x)

mutable struct SquareLoss <: AbstractLoss
    weight
end

compute(l::SquareLoss, x) = (l.weight / length(x)) * sum(x -> x^2, x)

gradient(l::SquareLoss, x) = 2 * (l.weight / length(x)) * x

mutable struct AbsoluteLoss <: AbstractLoss
    weight
end

compute(l::AbsoluteLoss, x) = (l.weight / length(x)) * sum(abs, x)

gradient(l::AbsoluteLoss, x) = (l.weight / length(x)) * sign.(x)

"""
    projected_gradient_descent(X, Y, Z, k)

Fit a joint matrix factorization `X ≈ AB`, `Y ≈ B'D`, and `Z ≈ AC`.
"""
function projected_gradient_descent(
    X, 
    Y,
    Z,
    k::Int;
    loss_X=SquareLoss(1.0),
    loss_Y=SquareLoss(1.0),
    loss_Z=SquareLoss(1.0),
    η=1.0,
    num_iters=10
)
    get_loss(X, Y, Z) = loss_X(X) + loss_Y(Y) + loss_Z(Z)

    A, B, C, D = initialize_random(X, Y, Z, k)
    loss_hist = []

    for iter in 1:num_iters
        # Compute residuals and evaluate loss
        rX = A*B - X
        rY = B'*D - Y
        rZ = A*C - Z

        push!(loss_hist, get_loss(rX, rY, rZ))

        # Compute gradients
        dA = gradient(loss_X, rX) * B' + gradient(loss_Z, rZ) * C'
        dB = A' * gradient(loss_X, rX) + D * gradient(loss_Y, rY)'
        dC = A' * gradient(loss_Z, rZ)
        dD = B * gradient(loss_Y, rY)

        # Update
        for (p, dp) in zip([A, B, C, D], [dA, dB, dC, dD])
            @. p = max(0, p - η*dp)
        end
    end

    return A, B, C, D, loss_hist
end

function initialize_random(X, Y, Z, k)
    # `X ≈ AB`, `Y ≈ B'D`, and `Z ≈ AC`

    m, s = size(X)
    s, s_f = size(Y)
    m, m_f = size(Z)

    A = rand(m, k)
    B = rand(k, s)
    C = rand(k, m_f)
    D = rand(k, s_f)

    return A, B, C, D
end








abstract type AbstractFactorization end

num_modes(F::AbstractFactorization) = length(size(F))

initialize_random(F::AbstractFactorization) = Tuple(rand(dims...) for dims in size(F))

loss(F::AbstractFactorization, params, resid) = F.loss(resid)
loss(F::AbstractFactorization, params) = loss(F, params, residual(F, params))

residual(F::AbstractFactorization, params) = predict(F, params) - F.data

# Interface to implement

Base.size(F::AbstractFactorization) = error("Please implement.")

predict(F::AbstractFactorization, params) = error("Please implement")

gradient(F::AbstractFactorization, i::Int, params, resids) = error("Please implement.")

# Optionally override

# You may want to override this if there's a faster way to compute 
# multiple gradients at once
gradients(F::AbstractFactorization, params, resids) = 
    Tuple(gradient(F, i, params, resids) for i in 1:num_modes(F))




"""
    MatrixFactorization(;data, i, loss=SquareLoss(1.0))

Fit a factorization `W * H' ≈ data`.
"""
mutable struct MatrixFactorization <: AbstractFactorization
    data::Matrix
    k::Int
    loss::AbstractLoss
end

MatrixFactorization(data, k; loss=SquareLoss(1.0)) = MatrixFactorization(data, k, loss)

Base.size(M::MatrixFactorization) = ((size(M.data, 1), M.k), (size(M.data, 2), M.k))

predict(F::AbstractFactorization, (W, H)) = W * H'

function gradient(M::MatrixFactorization, i::Int, (W, H), resid)
    # `resid` is of shape (m, n)
    if i == 1  # Gradient with respect to W, size (m, k)
        return gradient(M.loss, resid) * H
    elseif i == 2  # Gradient with respect to H, size (n, k)
        return gradient(M.loss, resid)' * W
    else
        error("`MatrixFactorization` only has two parameters.")
    end
end




"""
    CollectiveFactorization

This is a really useful docstring!
"""
mutable struct CollectiveFactorization <: AbstractFactorization
    models::Vector{<: AbstractFactorization}
    dims::Vector{Vector}
end

# This defines model.data and model.loss for collective factorizations
function Base.getproperty(M::CollectiveFactorization, sym::Symbol)
    if sym === :data
        return [m.data for m in M.models]
    elseif sym === :loss
        return resids -> sum(((m, r),) -> m.loss(r), zip(M.models, resids))
    else
        return getfield(M, sym)
    end
end

function Base.size(M::CollectiveFactorization)
    # Find how many unique factors there are
    modes = sort(unique(flatten(M.dims)))

    # Find the submodel that defines a factor, and the axis within the submodel that defines
    # the factor
    sub_ids = [findfirst(d -> m in d, M.dims) for m in modes]
    axis_ids = [findfirst(==(m), M.dims[i]) for (m, i) in zip(modes, sub_ids)]

    subdims = size.(M.models)
    return Tuple(subdims[s][a] for (s, a) in zip(sub_ids, axis_ids))
end

predict(F::CollectiveFactorization, params) = 
    [predict(m, params[d]) for (m, d) in zip(F.models, F.dims)]

function gradient(M::CollectiveFactorization, i::Int, params, resids)
    grad = zeros(size(M)[i]...)

    for model_ind in 1:length(M.models)
        m = M.models[model_ind]
        subfactor_ids = M.dims[model_ind]

        for (ii, sub_id) in enumerate(subfactor_ids)
            if sub_id == i
                grad += gradient(m, ii, params[subfactor_ids], resids[model_ind])
            end
        end
    end

    return grad
end

flatten(x) = reduce(vcat, [[xi...] for xi in x])


"""
    projected_gradient_descent(model::AbstractFactorization; step_size=1.0, num_iters=10)
"""
function projected_gradient_descent(
    model::AbstractFactorization;
    η=1.0,
    num_iters=10,
    params=nothing
)

    params = isnothing(params) ? initialize_random(model) : params
    loss_hist = []

    for iter in 1:num_iters
        # Compute residuals and store loss
        r = residual(model, params)
        push!(loss_hist, loss(model, params, r))

        # Compute gradients
        grads = gradients(model, params, r)

        # Gradient update
        for (p, dp) in zip(params, grads)
            @. p = p - η*dp
        end

        # Projection
        for p in params
            @. p = max(0, p)
        end
    end

    return params, loss_hist
end