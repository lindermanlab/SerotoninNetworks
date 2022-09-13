using Pkg; Pkg.activate(joinpath(@__DIR__, "../../dev"))

using ScikitLearn
using ScikitLearn.CrossValidation: StratifiedKFold


using BSON

sk = ScikitLearn

@sk_import linear_model: LogisticRegression

import StatsBase
stats = StatsBase

TRAIN_FOLD_SEEDS = 1:3

function stand_X(X)
    return (X .- stats.mean(X)) ./ stats.std(X)
end

function get_models()
    _linear_model(λ) = LogisticRegression(multi_class="ovr", solver="liblinear", max_iter=1000, C=1/λ)
    
    models = []
    append!(models, [_linear_model(10.0^logλ) for logλ in -15:15])

    return models
end

function get_training_folds(y)
    return append!([StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in TRAIN_FOLD_SEEDS]...)
end

function train_classifier(
    X, y;
    get_models=get_models, 
    score=accuracy_score, 
)
    models = get_models()
    folds = get_training_folds(y)

    train_scores = zeros(length(models), length(folds))
    test_scores = zeros(length(models), length(folds))

    # Evaluate each model on each fold
    # Note: some folds may overlap
    for (model_index, θ) in enumerate(models)
        for (fold_index, (train, test)) in enumerate(folds)
            # Fit model
            fit!(θ, X[train, :], y[train])
            # Compute train and test error
            train_scores[model_index, fold_index] = score(sk.predict(θ, X[train, :]), y[train])
            test_scores[model_index, fold_index] = score(sk.predict(θ, X[test, :]), y[test])
        end
    end

    return models, train_scores, test_scores
end




# =====
# SCORING FUNCTIONS
# =====

accuracy_score(ŷ, y) = sum(ŷ .== y) / length(y)


