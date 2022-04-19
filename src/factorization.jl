# For fitting matrix factorizations (quickly)

abstract type AbstractLoss end

(l::AbstractLoss)(x) = compute(l, x)

function gradient(l::AbstractLoss, x)
    dx = similar(x)
    gradient!(l, dx, x)
    return dx
end




mutable struct SquareLoss <: AbstractLoss
    weight
end

compute(l::SquareLoss, x) = (l.weight / length(x)) * sum(x -> x^2, x)

function gradient!(l::SquareLoss, dx, x)
    @. dx = 2 * (l.weight / length(x)) * x
    return dx
end




mutable struct AbsoluteLoss <: AbstractLoss
    weight
end

compute(l::AbsoluteLoss, x) = (l.weight / length(x)) * sum(abs, x)

function gradient!(l::AbsoluteLoss, dx, x)
    @. dx = (l.weight / length(x)) * sign(x)
    return dx
end




mutable struct MaskedLoss <: AbstractLoss
    base_loss
    mask
end

compute(l::MaskedLoss, x) = compute(l.base_loss, x .* l.mask) * (length(x) / sum(l.mask))

function gradient!(l::MaskedLoss, dx, x)
    @. dx = x * l.mask
    gradient!(l.base_loss, dx, dx)
    return dx * (length(x) / sum(l.mask))
end




abstract type AbstractFactorization end

num_modes(F::AbstractFactorization) = length(size(F))

function initialize_random(F::AbstractFactorization)
    params = Tuple(randn(eltype(F.data), dims...) for dims in size(F))

    ω = norm(F.data) / norm(predict(F, params))
    z = length(params)

    # Reweight
    params = Tuple(p * ω^Float32(1/z) for p in params)

    return params
end

loss(F::AbstractFactorization, params, resid) = F.loss(resid)
loss(F::AbstractFactorization, params) = loss(F, params, residual(F, params))

residual(F::AbstractFactorization, params) = predict(F, params) - F.data

function residual!(F::AbstractFactorization, R, params)
    predict!(F, R, params)
    @. R -= F.data
    return R
end




"""
    projected_gradient_descent(model::AbstractFactorization; step_size=1.0, num_iters=10)
"""
function projected_gradient_descent(
    model::AbstractFactorization;
    #η=1f0,
    num_iters=10,
    params=nothing,
    verbose=false,
    #adaptive_steps=true,
    step_inc=Float32(1.05),
    step_dec=Float32(0.7),
    λ1=0f0,
    λ2=0f0,
    lower=1f-5,
    opt=AdpativeDescent(1f0),
)
    TOL = 1f-5

    tupelize(x) = typeof(x) <: Real ? Tuple(x for _ in params) : x

    params = isnothing(params) ? initialize_random(model) : params
    lower = tupelize(lower)
    λ1 = tupelize(λ1)
    λ2 = tupelize(λ2)

    @assert length(λ1) == length(λ2) == length(params)

    # Project initialization
    for (l, p) in zip(lower, params)
        @. p = max(p, l)
    end

    loss_hist = []

    # Cache
    r = residual(model, params)
    dr = residual(model, params)  # These values don't matter---just need to create a similar shape

    for iter in 1:num_iters
        verbose && print("$iter-")

        # Compute residuals and loss
        r = residual!(model, r, params)
        l = loss(model, params, r)
        push!(loss_hist, l)

        # Update step size
        if (iter >= 2) && (loss_hist[end] < (1 - TOL) * loss_hist[end-1])
            change_stepsize!(opt, step_inc)  #η *= step_inc
        else
            change_stepsize!(opt, step_dec)  #.η *= step_dec
        end

        # Compute gradients
        # Note: this overwrites `dr`
        grads = gradients(model, params, r, dr)

        # Gradient update
        for (p, dp, λ1p, λ2p) in zip(params, grads, λ1, λ2)
            # Apply L2/L1 regularization
            @. dp += λ2p * p
            @. dp += λ1p * sign.(p)
            update!(opt, p, dp)
            #@. p = p - η*(dp / (norm(dp) + TOL))
        end

        # Projection
        for (l, p) in zip(lower, params)
            @. p = max(p, l)
        end
    end

    verbose && print("\n")

    return params, loss_hist
end

mutable struct AdaptiveDescent
    η
    step_inc
    step_dec
end

AdaptiveDescent(η) = AdaptiveDescent(η, 1.05, 0.7)

function Flux.update!(opt::AdaptiveDescent, p, dp)
    TOL = 1f-5
    @. p = p - opt.η*(dp / (norm(dp) + TOL))
end

change_stepsize!(opt, α) = nothing

function change_stepsize!(opt::AdaptiveDescent, α)
    opt.η *= α
end





# ===
# Interface to implement
# ===

Base.size(F::AbstractFactorization) = error("Please implement.")

predict(F::AbstractFactorization, params) = error("Please implement")

gradient(F::AbstractFactorization, i::Int, params, resids, dR) = error("Please implement.")

# Optionally override

# You may want to override this if there's a faster way to compute 
# multiple gradients at once
gradients(F::AbstractFactorization, params, resids, dR) = 
    Tuple(gradient(F, i, params, resids, dR) for i in 1:num_modes(F))

function predict!(F::AbstractFactorization, x, params)
    x .= predict(F, params)
end




"""
    MatrixFactorization(data, k, loss=SquareLoss(1.0))

Fit a factorization `W * H' ≈ data`.
"""
mutable struct MatrixFactorization <: AbstractFactorization
    data::Matrix
    k::Int
    loss::AbstractLoss
end
MatrixFactorization(data, k; loss=SquareLoss(1.0)) = MatrixFactorization(data, k, loss)

Base.size(M::MatrixFactorization) = ((size(M.data, 1), M.k), (size(M.data, 2), M.k))

function predict!(F::MatrixFactorization, X, (W, H))
    mul!(X, W, transpose(H))
    return X
end

predict(F::MatrixFactorization, (W, H)) = W * H'

function gradient(M::MatrixFactorization, i::Int, (W, H), resid, dR)
    gradient!(M.loss, dR, resid)
    
    # `resid` is of shape (m, n)
    if i == 1  # Gradient with respect to W, size (m, k)
        return dR * H
    elseif i == 2  # Gradient with respect to H, size (n, k)
        return dR' * W
    else
        error("`MatrixFactorization` only has two parameters.")
    end
end




"""
    MatrixFactorization(data, k, loss=SquareLoss(1.0))

<<<<<<< HEAD
Fit a five tensor factorization `W1 ⊗ W2 ⊗ ... ⊗ W5 ≈ data`.
=======
Fit a factorization `W1 ⊗ W2 ⊗ ... ⊗ Wr ≈ data`.
>>>>>>> main
"""
mutable struct TensorFactorization <: AbstractFactorization
    data::Array
    k::Int
    loss::AbstractLoss
end
TensorFactorization(data, k; loss=SquareLoss(1.0)) = TensorFactorization(data, k, loss)

Base.size(M::TensorFactorization) = Tuple((m, M.k) for m in size(M.data))

function predict(F::TensorFactorization, Ws)
    A, B, C, D, E = _unpack(F, Ws)

    return @tullio X̂[a, b, c, d, e] := A[a, k] * B[b, k] * C[c, k] * D[d, k] * E[e, k]
end

function gradient(M::TensorFactorization, i::Int, Ws, resid, dR)
    A, B, C, D, E = _unpack(M, Ws)
    dL = gradient!(M.loss, dR, resid)

    # TODO: Learn how to programatically create Julia expressions
    if i == 1
        @tullio grad[a, k] := dL[a, b, c, d, e] * B[b, k] * C[c, k] * D[d, k] * E[e, k]
    elseif i == 2
        @tullio grad[b, k] := dL[a, b, c, d, e] * A[a, k] * C[c, k] * D[d, k] * E[e, k]
    elseif i == 3
        @tullio grad[c, k] := dL[a, b, c, d, e] * A[a, k] * B[b, k] * D[d, k] * E[e, k]
    elseif i == 4
        @tullio grad[d, k] := dL[a, b, c, d, e] * A[a, k] * B[b, k] * C[c, k] * E[e, k]
    elseif i == 5
        @tullio grad[e, k] := dL[a, b, c, d, e] * A[a, k] * B[b, k] * C[c, k] * D[d, k]
    else
        error("`TensorFactorization` has at most five parameters.")
    end

    return grad
end

function _unpack(F::TensorFactorization, Ws)
    k = size(Ws[1], 2)
    return (Ws..., [ones(1, k) for _ in (length(Ws)+1):5]...)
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
        return resids -> sum(((m, r),) -> m.loss(r), zip(M.models, resids)) / length(M.models)
    else
        return getfield(M, sym)
    end
end

function initialize_random(F::CollectiveFactorization)
    subparams = initialize_random.(F.models)
    
    params = [zeros(dims...) for dims in size(F)]
    for (θ, modes) in zip(subparams, F.dims)
        for (θm, m) in zip(θ, modes)
            params[m] += θm / sum(vcat(F.dims...) .== m)
        end
    end

    return params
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

function gradient(M::CollectiveFactorization, i::Int, params, resids, dR)
    grad = zeros(size(M)[i]...)

    for model_ind in 1:length(M.models)
        m = M.models[model_ind]
        subfactor_ids = M.dims[model_ind]

        for (ii, sub_id) in enumerate(subfactor_ids)
            if sub_id == i
                δ = gradient(m, ii, params[subfactor_ids], resids[model_ind], dR[model_ind])
                grad += δ  #gradient(m, ii, params[subfactor_ids], resids[model_ind], dR[model_ind])
            end
        end
    end

    return grad
end

flatten(x) = reduce(vcat, [[xi...] for xi in x])

