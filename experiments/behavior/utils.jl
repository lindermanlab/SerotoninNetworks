using Pkg; Pkg.activate(joinpath(@__DIR__, "../../dev/")); Pkg.instantiate()

using Revise
using SerotoninNetworks
import JLD

using SerotoninNetworks: normalized_bincount
using StatsBase: mean
using ScikitLearn: @sk_import, fit!, predict
using ScikitLearn.CrossValidation: StratifiedKFold
using ScikitLearn.GridSearch: GridSearchCV

@sk_import linear_model: LogisticRegression
@sk_import metrics: precision_recall_fscore_support

NUM_FOLDS = 10
NUM_SEEDS = 50
LOG_INV_L2_WEIGHTS = -10:10
NUM_SCALAR_BINS = 50

RESULTS_PATH = joinpath(@__DIR__, "results")
mkpath(RESULTS_PATH)

function score_and_save(
    name,
    X, 
    y; 
    num_folds=NUM_FOLDS, 
    num_seeds=NUM_SEEDS, 
    log_inv_l2_weights=LOG_INV_L2_WEIGHTS
)

    s, p, t = score_drug_classifier(
        X, y; 
        num_folds=num_folds, num_seeds=num_seeds, log_inv_l2_weights=log_inv_l2_weights
    )

    JLD.save(joinpath(RESULTS_PATH, name), 
        "fscores", s,
        "predictions", p,
        "test_sets", t,
        "labels", y,
    )

    return s, p, t, y
end

function score_drug_classifier(
    X, 
    y; 
    num_folds=NUM_FOLDS, 
    num_seeds=NUM_SEEDS, 
    log_inv_l2_weights=LOG_INV_L2_WEIGHTS
)
    model_kwargs = (multi_class="ovr", solver="liblinear", max_iter=1000)
    base_model = LogisticRegression(; model_kwargs...)

    fscores = Array{Any}(undef, num_folds, num_seeds)
    test_sets = Array{Any}(undef, num_folds, num_seeds)
    predictions = Array{Any}(undef, num_folds, num_seeds)
    optimal_weights = []

    # Find the optimal choice of regularization weight
    for seed in 1:num_seeds
        # Split across K even folds
        folds = StratifiedKFold(y; n_folds=num_folds, shuffle=true, random_state=seed)

        # Choose regularization weight
        gridparams = Dict(:C => 10.0 .^ log_inv_l2_weights)
        gridsearch = GridSearchCV(base_model, gridparams, cv=folds)
        fit!(gridsearch, X, y)

        push!(optimal_weights, gridsearch.best_params_[:C])
    end

    C = mean(optimal_weights)
    @show log10(C)
    
    # For each seed and fold, fit a model with the optimal regularization weight and evaluate
    # its performance on a test set
    for seed in 1:num_seeds
        folds = StratifiedKFold(y; n_folds=num_folds, shuffle=true, random_state=NUM_SEEDS+seed)

        for (fold, (train, test)) in enumerate(folds)
            # Fit model
            model = LogisticRegression(; C=C, model_kwargs...)
            fit!(model, X[train, :], y[train])

            # Compute precision, recall, and f1 score
            r = precision_recall_fscore_support(y[test], predict(model, X[test, :]), zero_division=0)
            
            fscores[fold, seed] = r[3]
            predictions[fold, seed] = predict(model, X)
            test_sets[fold, seed] = test
        end
    end

    @show mean(mean(fscores))

    return fscores, predictions, test_sets
end