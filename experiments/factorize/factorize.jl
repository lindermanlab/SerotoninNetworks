# To run
# julia factorize.jl CONFIG_MY_CONFIG

# something odd is going on with the joint maps that I don't fully understand

include("util.jl")
include("config.jl")

# cfg gives us the hyperparameters we wil use 
cfg = length(ARGS) > 0 ? eval(Symbol(ARGS[1])) : CONFIG_BASE


function run(cfg)
    @show cfg.name, cfg.id
    @show cfg.λ1
    @show cfg.K
    @show cfg.flatten
    @show cfg.seed
    Random.seed!(cfg.seed)

    # =====
    # Load fos data
    # =====
    Xf, Mf_train, Mf_obs = get_fos_data(; 
        log_transform=cfg.log_neural,
        should_center=cfg.center_neural,
        standardize_voxel_weights=cfg.standardize_neural, 
        hidden_pc=cfg.hidden_pc,
    )
    if cfg.wf == 0
        Xf = Xf[:, 1:1]
        Mf_train = Mf_train[:, 1:1]
        Mf_obs = Mf_obs[:, 1:1]
    end
    Mf = Mf_train .* Mf_obs

    # =====
    # Load behavioral data
    # =====
    Xb, Mb = get_behavioral_data(; 
        num_epoch=cfg.num_epoch, 
        num_position=cfg.num_position, 
        should_center=cfg.center_behavior, 
        hidden_pc=cfg.hidden_pc,
    )

    A = get_allen()

    # =====
    # Set up joint model
    # =====
    if cfg.wa == 0
        model_f = MatrixFactorization(Xf, cfg.K, loss=MaskedLoss(SquareLoss(cfg.wf), Mf))
    else
        model_f = AllenFactorization(Xf, A, cfg.K, loss=MaskedLoss(SquareLoss(cfg.wf), Mf), weight=cfg.wa)
    end
    model_b = TensorFactorization(Xb, cfg.K, loss=MaskedLoss(SquareLoss(cfg.wb), Mb))

    dims = [[1, 2], [1, 3, 4, 5]]
    model = CollectiveFactorization([model_f, model_b], dims)

    # =====
    # Solve joint model
    # =====
    alg_params = (opt=cfg.opt, num_iters=cfg.num_iters, constr=cfg.constr, λ1=cfg.λ1, λ2=cfg.λ2, verbose=true)
    @time θ, history = projected_gradient_descent(model; alg_params...) #this line is where learning occurs, i.e. with projected_gradient_descent

    # =====
    # Report variance explained
    # =====
    R = SerotoninNetworks.residual(model, θ)
    get_error(R, X, M) = norm(M .* R)^2 / norm(M .* X)^2
    err = (
        ftr=get_error(R[1], Xf, Mf), 
        fte=get_error(R[1], Xf, Mf_obs .* (1 .- Mf_train)), 
        btr=get_error(R[2], Xb, Mb), 
        bte=get_error(R[2], Xb, 1 .- Mb)
    )
    sparsity = sum(θ[3] .!= 0) / length(θ[3])
    println("Fos Train Error: $(err.ftr)")
    println("Fos Test Error: $(err.fte)")
    println("Behavior Train Error: $(err.btr)")
    println("Behavior Test Error: $(err.bte)")
    println("NNZ: $(sparsity)")

    # @show history[end-4:end]

    # =====
    # Save results
    # =====
    results = (θ=map(θi -> Float32.(θi), θ), hist=history, err=err)

    if cfg.name == "CONFIG_BEHAVIOR"
            bson(fos_factor_results_path(cfg.name, dir="../../data/20-300"); results...)
        elseif cfg.name == "CONFIG_CFOS_NON_NEG"
            bson(fos_factor_results_path(cfg.name, dir="../../data/20-300cfos"); results...)
        else
            bson(fos_factor_results_path(cfg.name); results...)
    end
    # change this for behavior vs cfos
    return err.fte , sparsity

end



function main(cfg)
    errors = Float32[]
    sparsity = Float32[]
    # wrap in a main
    if typeof(cfg) <: Array
        # loop through each config and add values
        for config in cfg
            error, NMZ = run(config)
            push!(errors, error)
            push!(sparsity, NMZ)
        end
    else
        error, NMZ = run(cfg)
        push!(errors, error)
        push!(sparsity, NMZ)
    end
    println("TEST ERRORS")
    println(errors)
    println("SPARSITY")
    println(sparsity)
end 

main(cfg)