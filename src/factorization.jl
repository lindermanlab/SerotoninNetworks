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

mutable struct MaskedLoss <: AbstractLoss
    base_loss
    mask
end

compute(l::MaskedLoss, x) = compute(l.base_loss, x .* l.mask) * (length(x) / sum(l.mask))

gradient(l::MaskedLoss, x) = gradient(l.base_loss, x .* l.mask) * (length(x) / sum(l.mask))




abstract type AbstractFactorization end

num_modes(F::AbstractFactorization) = length(size(F))

initialize_random(F::AbstractFactorization) = Tuple(rand(dims...) for dims in size(F))

loss(F::AbstractFactorization, params, resid) = F.loss(resid)
loss(F::AbstractFactorization, params) = loss(F, params, residual(F, params))

residual(F::AbstractFactorization, params) = predict(F, params) - F.data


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
        print(iter)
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





# ===
# Interface to implement
# ===

Base.size(F::AbstractFactorization) = error("Please implement.")

predict(F::AbstractFactorization, params) = error("Please implement")

gradient(F::AbstractFactorization, i::Int, params, resids) = error("Please implement.")

# Optionally override

# You may want to override this if there's a faster way to compute 
# multiple gradients at once
gradients(F::AbstractFactorization, params, resids) = 
    Tuple(gradient(F, i, params, resids) for i in 1:num_modes(F))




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

predict(F::MatrixFactorization, (W, H)) = W * H'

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
    MatrixFactorization(data, k, loss=SquareLoss(1.0))

Fit a factorization `W1 ⊗ W2 ⊗ ... ⊗ Wr ≈ data`.
"""
mutable struct TensorFactorization <: AbstractFactorization
    data::Array
    k::Int
    loss::AbstractLoss
end
TensorFactorization(data, k; loss=SquareLoss(1.0)) = TensorFactorization(data, k, loss)

Base.size(M::TensorFactorization) = Tuple((m, M.k) for m in size(M.data))

# TODO use Tullio, or some tensor library
function predict(F::TensorFactorization, Ws)
    X̂ = zeros(size(F.data)...)
    
    # for ki in 1:F.k
    #     for ind in Iterators.product(Base.OneTo.(size(F.data))...)
    #         X̂[ind...] += prod([W[j, ki] for (W, j) in zip(Ws, ind)])
    #     end
    # end
    # return X̂

    for ki in 1:F.k
        X̂ += tensor_outer(Tuple(w[:, ki] for w in Ws)...)
    end

    return X̂
end

# TODO Tullio! or tensor package...
function gradient(M::TensorFactorization, i::Int, Ws, resid)
    r = num_modes(M)
    n, k = size(Ws[i])

    @assert 1 <= i <= r

    dR = gradient(M.loss, resid)
    other_Ws = Ws[[(1:i-1)..., (i+1:r)...]]
    # ω = c -> prod([other_Ws[i][ci] for (i, ci) in enumerate(Tuple(c))])

    # grad = zeros(n, k)
    # for ki in 1:k
    #     for j in 1:n
    #         dRj = selectdim(dR, i, j)  # Slice ith mode
    #         grad[j, ki] = mapreduce(c -> dRj[c] * ω(c), +, CartesianIndices(dRj))
    #     end
    # end

    grad = zeros(n, k)
    for ki in 1:k
    end

    return grad
end

function tensor_outer(ws...)
    if length(ws) == 2
        return tensor(ws[1], ws[2])
    else
        return tensor(ws[1], tensor_outer(ws[2:end]))
    end
end

# What is the gradient for ||a ⊗ b ⊗ c - X ||^2
# The elementwise loss is 
#   ∑ (a[i] b[j] c[k] - X[i,j,k])^2
#
# And the derivative with respect to a[i] is then 
#   ∑_{j, k} 2 b[j] c[k] (a[i] b[j] c[k] - X[i, j, k])
# = 2 ∑_{j, k} b[j] c[k] R[i, j, k]
# = b' * (2 R[i, :, ;]) * c
#
# So the gradient with respect to a is
# = collapse(2R, b, c)
# or something like that

# Man, a tensor package would be nice here...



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

