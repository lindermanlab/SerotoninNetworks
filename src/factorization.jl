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