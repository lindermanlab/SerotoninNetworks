# For fitting matrix factorizations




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
    predict!(F, R, params) #replaces R with the product of the parameters
    @. R -= F.data #@. makes everything elementwise
    return R
end




"""
    projected_gradient_descent(model::AbstractFactorization; step_size=1.0, num_iters=10)
"""
function projected_gradient_descent(
    model::AbstractFactorization;
    num_iters=10,
    params=nothing,
    verbose=false,
    step_inc=Float32(1.05),
    step_dec=Float32(0.7),
    λ1=0f0,
    λ2=0f0,
    constr=nothing,
    opt=AdpativeDescent(1f0),
)
    TOL = 1f-5

    tupelize(x) = typeof(x) <: Tuple ? x : Tuple(x for _ in params)

    params = isnothing(params) ? initialize_random(model) : params

    opt = tupelize(opt)
    constr = tupelize(constr)
    λ1 = tupelize(λ1)
    λ2 = tupelize(λ2)

    @assert length(λ1) == length(λ2) == length(params)

    # Project initialization
    for (c, p) in zip(constr, params)
        project!(c, p)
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
        l += sum([λ1p*norm(p, 1) + (1/2)*λ2p*norm(p, 2)^2 for (p, λ1p, λ2p) in zip(params, λ1, λ2)])
        push!(loss_hist, l)

        #verbose && println(l)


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
        for (opt_p, p, dp, λ1p, λ2p) in zip(opt, params, grads, λ1, λ2)
            # Apply L2/L1 regularization
            @. dp += λ2p * p
            @. dp += λ1p * sign.(p)
            update!(opt_p, p, dp)
        end

        # Projection
        for (c, p) in zip(constr, params)
            project!(c, p)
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

#note that Base.size has only 2 entries, which works for the alternating approach for W and H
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

#=Begin AllenFactorization
Note that as implemented AllenFactorization works only with non-negative H
We could adjust simply by considering the absolute value of H
=#
mutable struct AllenFactorization <: AbstractFactorization
    data::Matrix
    regions::Vector #a vector of length n mapping each voxel to a region
    region_ids::Vector #a vector of length a containing the unique region ids
    voxels_to_regions::Matrix #a boolean matrix giving a way to translate from voxels to regions, size (a,n)
    n::Int #number of voxels
    k::Int
    a::Int #unumber of regions
    base_factorization::AbstractFactorization
    loss::AbstractLoss
    weight #weight to place on the Allen Region
end
AllenFactorization(data::Matrix{<:Real}, regions::Vector{<:Int}, k; loss=SquareLoss(1.0), weight=0) = 
    AllenFactorization(data, regions, unique(regions), (unique(regions) .== regions'), 
    length(regions), k, length(unique(regions)), MatrixFactorization(data, k), loss, weight)

#note that Base.size has only 2 entries, which works for the alternating approach for W and H
Base.size(F::AllenFactorization) = ((size(F.data, 1), F.k), (size(F.data, 2), F.k))

function predict(F::AllenFactorization, params)
    return predict(F.base_factorization, params)
end

function gradient(F::AllenFactorization, i::Int, (W, H), resid, dR)
    gradient!(F.loss, dR, resid)

    # `resid` is of shape (m, n)
    if i == 1  # Gradient with respect to W, size (m, k)
        return dR * H
    elseif i == 2  # Gradient with respect to H, size (n, k)
        if F.weight == 0
            return dR' * W
        else
            # compute intermediate terms for entropy derivative
            Hk = sum(H, dims=1) #get the total for each factor, size (1,k)
            Hn = H ./ Hk #normalize each factor so that it sums to 1, size (n,k)
            pAK = transpose((F.voxels_to_regions * Hn)) # gives the probability mass factor k gives to region a, size (k,a)
            expandpAK = reshape(ones(F.n), (F.n, 1, 1)) .* reshape(pAK, (1,F.k,F.a)) #size (n,k,a)
            expandHk = reshape(ones(F.n), (F.n, 1, 1)) .* reshape(Hk, (1, F.k, 1)) .* reshape(ones(F.a), (1, 1, F.a)) # size(n,k,a)
            LogpAK = 1 .+ log.(expandpAK .+ floatmin(eltype(H))) #size (n,k,a). Add in floatmin to stablize log
            expandVtoR = reshape(transpose(F.voxels_to_regions), (F.n, 1, F.a)) .* reshape(ones(F.k), (1, F.k, 1)) #size (n,k,a)
            U = - LogpAK .* (expandVtoR .- expandpAK) ./ expandHk #size (n,k,a)
            compU = sum(U, dims=3) #size (n,k,1)
            return (dR' * W) + F.weight * compU[:, :, 1] #size (n,k)
        end
    else
        error("`MatrixFactorization` only has two parameters.")
    end
end

#=End AllenFactorization=#


mutable struct CrossEntropyFactorization <: AbstractFactorization
    data::Matrix
    k::Int
    base_factorization::AbstractFactorization
    loss::AbstractLoss
    weight #weight to place on cross entropy los
end
# CrossEntropyFactorization(data::Matrix{<:Real}, k; weight=1.0) = 
#     CrossEntropyFactorization(data, k, MatrixFactorization(data, k), SumLoss(weight), weight)
CrossEntropyFactorization(data, k; weight=1.0) = 
    CrossEntropyFactorization(data, k, MatrixFactorization(data, k), SumLoss(weight), weight)

CrossEntropyFactorization(drugs::Vector{<:Int}, k) = error()

function residual(F::CrossEntropyFactorization, params) 
    R = zeros(size(F.data)...)
    return residual!(F, R, params)
end

function residual!(F::CrossEntropyFactorization, R, params)
    P = predict(F, params)
    @. R = -Y * log(P) # you should understand this expression better, but I don't think this is the residual you want
    return R
end

Base.size(F::CrossEntropyFactorization) = ((size(F.data, 1), F.k), (size(F.data, 2), F.k))

function predict(F::CrossEntropyFactorization, params)
    A = predict(F.base_factorization, params)
    return row_softmax(A)
end

function gradient(F::CrossEntropyFactorization, i::Int, (W, H), resid, dA)
    # Dimensions
    # M, D = size(F.data)

    # Get drug identities
    # y = [argmax(Y[m, :]) for m in 1:M]

    # Get non-exponentiated predictions
    A = predict(F.base_factorization, params)

    # Compute gradient
    # - ∑_m e_m ∑_d Y_{md} (e_d - σ(a_m))^T
    # = - (Y - σ(A))
    dA = F.weight * (row_softmax(A) - Y)

    if i == 1  # Gradient with respect to W, size (m, k)
        return dA * H
    elseif i == 2  # Gradient with respect to H, size (d, k)
        return dA' * W
    else
        error("`MatrixFactorization` only has two parameters.")
    end
end


function row_softmax(A)
    E = exp.(A)
    return E ./ sum(E, dims=2)
end

# function unit(d, D)
#     # I have no idea what this function is supposed to do
# end





"""
    TensorFactorization(data, k, loss=SquareLoss(1.0))

Fit a factorization `W1 ⊗ W2 ⊗ ... ⊗ Wr ≈ data`.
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

Collective factorization takes in
* a vector of models
* the dimensions where the parameters should output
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

# """
#     SemiSupervisedFactorization

# I want to be able to wrap any model with semi-supervision, so we are also using the latent matrix W to predict some outputs
# So this wrapper needs to be able to take in
# * another model
# * something to predict

# # I think the other methods you need to figure out are 
# predict
# grad
# """

# mutable struct SemiSupervisedFactorization <: AbstractFactorization
#     submodel::AbstractFactorization
#     y::Vector{Vector}
# end

# function initialize_random(F::SemiSupervisedFactorization)
#     subparams = initialize_random.(F.submodel)
    
#     params = [zeros(dims...) for dims in size(F)]
#     for (θ, modes) in zip(subparams, F.dims)
#         for (θm, m) in zip(θ, modes)
#             params[m] += θm / sum(vcat(F.dims...) .== m)
#         end
#     end

#     return params
# end



