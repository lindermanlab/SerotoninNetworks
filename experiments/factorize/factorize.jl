# To run
# julia factorize.jl CONFIG_MY_CONFIG

# something odd is going on with the joint maps that I don't fully understand

include("util.jl")
include("config.jl")

using ScikitLearn

sk = ScikitLearn

@sk_import linear_model: LogisticRegression

using ScikitLearn.GridSearch: GridSearchCV

# cfg gives us the hyperparameters we wil use 
cfg = length(ARGS) > 0 ? eval(Symbol(ARGS[1])) : CONFIG_BASE


function run(cfg)
    @show cfg.name, cfg.id
    @show cfg.constr
    @show cfg.λ1
    @show cfg.λ2
    @show cfg.K
    # pre-processing
    @show cfg.batch_norm
    @show cfg.log_neural
    @show cfg.center_neural
    @show cfg.standardize_neural
    @show cfg.flatten
    @show cfg.seed
    Random.seed!(cfg.seed)

    # =====
    # Load fos data
    # =====
    Xf, Mf_train, Mf_obs, y = get_fos_data(; 
        log_transform=cfg.log_neural,
        should_center=cfg.center_neural,
        standardize_voxel_weights=cfg.standardize_neural, 
        hidden_pc=cfg.hidden_pc,
        normalize_batches=cfg.batch_norm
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
    # need to pay attention to which matrix on which sparsity comp based on
    sparsity = sum(θ[2] .-= 0) / length(θ[2])
    println("Fos Train Error: $(err.ftr)")
    println("Fos Test Error: $(err.fte)")
    # println("Behavior Train Error: $(err.btr)")
    # println("Behavior Test Error: $(err.bte)")
    println("NMZ: $(sparsity)")

    # @show history[end-4:end]

    #=
    Get average accuracy on drug classification task
    =#
    lr = LogisticRegression(multi_class="ovr", solver="liblinear", max_iter=1000)
    parameters = Dict(:C => 10.0.^(-15:1:15))
    gridsearch = GridSearchCV(lr, parameters)
    fit!(gridsearch, θ[1], y)
    drg_clf_acc = gridsearch.best_score_

    println("Drug Classification Accuracy: $(drg_clf_acc)")


    # =====
    # Save results
    # =====
    results = (θ=map(θi -> Float32.(θi), θ), hist=history, err=err, drg_clf_acc=drg_clf_acc)

    if cfg.name == "CONFIG_BEHAVIOR"
            bson(fos_factor_results_path(cfg.name, dir="../../data/20-300"); results...)
        elseif cfg.name == "CONFIG_CFOS_NON_NEG"
            bson(fos_factor_results_path(cfg.name, dir="../../data/20-300cfos"); results...)
        else
            bson(fos_factor_results_path(cfg.name); results...)
    end
    # change this for behavior vs cfos
    return err.fte , sparsity, drg_clf_acc, Xf

end



function main(cfg)
    h1s= Float32[]
    w1s= Float32[]
    errors = Float32[]
    sparsity = Float32[]
    drg_clf_accs = Float32[]
    Ks = Int[]
    iters = Int[]
    logs = Bool[]
    stands = Bool[]
    # wrap in a main
    if typeof(cfg) <: Array
        # loop through each config and add values
        for config in cfg
            error, NMZ, acc, X = run(config)
            push!(logs, config[:log_neural])
            push!(stands, config[:standardize_neural])
            push!(Ks, config[:K])
            push!(iters, config[:num_iters])
            push!(w1s, config[:λ1][1])
            push!(h1s, config[:λ1][2])
            push!(drg_clf_accs, acc)
            push!(sparsity, NMZ)
            push!(errors, error)
            hist_name = config[:history_name]
        end
    else
        error, NMZ, acc, X = run(cfg)
        push!(logs, cfg[:log_neural])
        push!(stands, cfg[:standardize_neural])
        push!(Ks, cfg[:K])
        push!(iters, cfg[:num_iters])
        push!(w1s, cfg[:λ1][1])
        push!(h1s, cfg[:λ1][2])
        push!(drg_clf_accs, acc)
        push!(sparsity, NMZ)
        push!(errors, error)
        hist_name = cfg[:history_name]
    end
    println("TEST ERRORS")
    println(errors)
    println("SPARSITY")
    println(sparsity)
    println("DRUG CLASSIFICATION ACCURACY")
    println(drg_clf_accs)
    bson(fos_factor_results_path(hist_name), 
        Dict(
        :data => X,
        :logs => logs,
        :stands => stands,
        :Ks => Ks,
        :iters => iters,
        :h1s => h1s,
        :w1s => w1s,
        :drg_clf_acc => drg_clf_accs,
        :sparsity => sparsity,
        :errors => errors,
        ))
end 

main(cfg)