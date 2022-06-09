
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




mutable struct SumLoss <: AbstractLoss
    weight
end

compute(l::SumLoss, x) = (l.weight / length(x)) * sum(x)

function gradient!(l::AbsoluteLoss, dx, x)
    @. dx = (l.weight / length(x))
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





abstract type AbstractConstraint end

struct NonNeg end

struct Simplex end

struct ColumnSimplex end

project!(constr::AbstractConstraint, p) = error()

project!(constr::Nothing, p) = nothing

function project!(constr::NonNeg, p)
    @. p = max(p, 0)
end

function project!(constr::Simplex, p)
    @. p = max(p, 0)
    w = sum(abs, p)
    @. p /= w
end

function project!(constr::ColumnSimplex, p)
    @. p = max(p, 0)
    w = sum(abs, p, dims=1)
    p ./= w
end

