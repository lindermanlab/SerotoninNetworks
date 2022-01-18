using Pkg; 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))
Pkg.instantiate()

using Revise
using SerotoninNetworks

TEST_PC = 0.30




# ====
# LOAD DATA
# ====

ids = get_all_ids()
mice = make_mice(ids; use_fos=false)
num_mice = length(mice)



# ====
# SET UP DATA
# ====

# Split into train and test set
using StatsBase: sample

test_set = sort(sample(collect(1:num_mice), round(Int, TEST_PC * num_mice); replace=false))
train_set = deleteat!(collect(1:num_mice), test_set)

@show length(train_set)
@show length(test_set)



# Create covariates and labels
X = Matrix(adjoint(reduce(hcat, [get_syllable_distribution(m) for m in mice])))
y = [m.drug for m in mice]

X_train = X[train_set, :]
X_test = X[test_set, :]

y_train = y[train_set]
y_test = y[test_set]




# ===
# REGRESS!
# ===
using ScikitLearn
@sk_import linear_model: LogisticRegression

inv_l2_weights = 10.0 .^ (-2:7)
models = []

for C in inv_l2_weights
    M = LogisticRegression(multi_class="ovr", C=C, solver="liblinear")

    fit!(M, X_train, y_train)
    push!(models, M)
end

model_scores = [score(M, X_test, y_test) for M in models]
best_model = models[argmax(model_scores)]

@show score(best_model, X_test, y_test)




# ===
# SUMMARY STATS
# ===
@sk_import metrics: classification_report

println(classification_report(y_test, ScikitLearn.predict(best_model, X_test)))