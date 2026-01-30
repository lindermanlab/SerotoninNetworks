### A Pluto.jl notebook ###
# v0.19.12

using Markdown
using InteractiveUtils

# ╔═╡ a1bd85e4-1b61-4eb6-8b6e-78f95ee7032e
using Pkg; Pkg.activate("../../dev")

# ╔═╡ 12c2e62a-d073-4dff-9331-0f9f40e8aa3f
begin
	Pkg.add("Plots")
	using Plots
end

# ╔═╡ 869e2b79-4175-4db9-a9ec-80e9e60ab9f0
begin
	Pkg.add("CairoMakie")
	using CairoMakie
end

# ╔═╡ 95480c96-20c2-4b40-95cd-b0e8a9d6383e
begin
	Pkg.add("ScikitLearn")
	using ScikitLearn
end

# ╔═╡ 950772e1-23a6-4afd-8b8a-e46128ab3fb9
using BSON

# ╔═╡ 092c9397-a8bc-4b48-9153-b5a63a403dfb
using ScikitLearn.GridSearch: GridSearchCV

# ╔═╡ c5974bb2-fb09-4144-ae42-dc4544a37b1f
using LinearAlgebra

# ╔═╡ 493697b2-2e2d-11ed-3f2e-331dabaab6a8
md"""
# Hyperparameter sweeps

Code for visualizing the results of hyperparameter sweeps for cfos data
"""

# ╔═╡ 77362766-d8ae-4f1f-a517-21d23b1c2453
begin
	import StatsBase
	stats = StatsBase
end

# ╔═╡ b7cf6701-0362-4c24-9602-fdc95f28ebf7
sk = ScikitLearn

# ╔═╡ d0bc595d-6c70-45d8-9c43-511c7c10b9ea
@sk_import linear_model: LogisticRegression

# ╔═╡ 3b0884c0-c1ac-4f79-a4ff-56c767fbe91f
module tools include("../prediction/utils.jl") end

# ╔═╡ cef0e85a-f7ba-48c6-958a-5321c39972fa
begin
	DATAPATH = joinpath(@__DIR__, "../../data/");
	FOS_DATA = joinpath(DATAPATH, "cfos_data.bson");
	_bson_file = BSON.load(FOS_DATA);
	Xall = _bson_file[:X];
	drugs = _bson_file[:drugs]
	LogXall = log.(1 .+ Xall);
	dims = _bson_file[:dims];
	maxX = maximum(LogXall);
	alive_voxels = (sum(Xall, dims=1) .> 25)[1, :];
end

# ╔═╡ 3763eb77-d68b-4eb7-933e-36c2f1ff1f34
 y = drugs

# ╔═╡ 13697aa3-0a90-4ce5-a032-350ecadca671
sweep_results = BSON.load("../../data/cfos_factor_results_history_fos_process.bson")

# ╔═╡ ee762fc3-2276-42a8-9c15-44df6950ddd9
Plots.plot(sweep_results[:Ks], sweep_results[:errors])

# ╔═╡ d75d3214-e3fc-441c-9424-b66b68ad174b
Plots.plot(sweep_results[:Ks], sweep_results[:drg_clf_acc])

# ╔═╡ d653b315-70f0-4253-a815-d3abb56c3af0
begin
	_bson_cfos_factors = BSON.load("../../data/cfos_factor_results_fos_process_k_20_log_false_stand_false.bson");
	cfos_factors_W = _bson_cfos_factors[:θ][1];
	cfos_factors_W = (cfos_factors_W .- stats.mean(cfos_factors_W)) ./ stats.std(cfos_factors_W);
	cfos_factors_H = _bson_cfos_factors[:θ][2];
	cfos_factors_H = cfos_factors_H ./ maximum(abs.(cfos_factors_H), dims=1);
	K = size(cfos_factors_H)[2]; #number of factors
	l = floor(Int,sqrt(K));
end

# ╔═╡ 1bed0399-95b1-4cb2-a834-2eb0da613153
_bson_cfos_factors[:θ][2]

# ╔═╡ 15a3f83c-623b-431f-a818-8d125c4ac6a0
y

# ╔═╡ 6c4e4110-1428-4005-a59c-b30ee3b3fe04
begin
	function make_3d(vals)
		return reshape(vals, dims...)
	end
	function promote_to_full(vals)
		#helper fxn to take vectors with values only for alive voxels
		# and send them to a full vector of voxel values
		brain = zeros(prod(dims))
		brain[alive_voxels] = vals
		return brain
	end
end

# ╔═╡ 88a8d702-3b89-43f6-b6b9-08ae8758e1a4
let
	fig = Figure(resolution=(800, 800), fontsize=14)

	for i in 1:l^2
		idx1 = mod(i, l)
		idx2 = ceil(Int,i / l)
		# Heatmap
		axL = Axis(fig[idx1,idx2], aspect=1)
		axL.yreversed=true
		hm = CairoMakie.heatmap!(axL, make_3d(promote_to_full(cfos_factors_H[:, i]))[:, 50, :], colorrange=(-1,1), colormap=:bluesreds)
	end
	fig
end

# ╔═╡ f26c1b16-ff8c-40b6-bb1f-8b2e636192dc
begin
	_bson_behav_opt_factors = BSON.load("../../data/factor_results_behav_opt_clean.bson");
	_bson_fos_opt_factors = BSON.load("../../data/factor_results_fos_opt_clean.bson");
	_bson_joint_opt_factors = BSON.load("../../data/factor_results_joint_opt_clean.bson");
end

# ╔═╡ 5cf0b121-67f0-4601-a37a-0991abb7e608


# ╔═╡ 6f0fce0f-78a3-4ed2-a4ce-4080d8602a70
_bson_joint_opt_factors[:drg_clf_acc]

# ╔═╡ 4573c415-2dee-42ed-83af-67c2efd6d690
_bson_behav_opt_factors[:θ][1]

# ╔═╡ 34a15727-0da9-4296-9ba2-fbfdeaefaba3
let
	W_fos = _bson_fos_opt_factors[:θ][1]
	W_fos = (W_fos .- stats.mean(W_fos)) ./ stats.std(W_fos)
	W_behav = _bson_behav_opt_factors[:θ][1]
	W_behav = (W_behav .- stats.mean(W_behav)) ./ stats.std(W_behav)
	W = hcat(W_fos, W_behav)
	lr = LogisticRegression(multi_class="ovr", solver="lbfgs", max_iter=1000, penalty="none")
	parameters = Dict(:C => 10.0 .^ (0:1:100))
	gridsearch = GridSearchCV(lr, parameters)
	fit!(gridsearch, W, drugs)
	print(gridsearch.best_score_)
	print(gridsearch.best_params_)
	stats.mean(gridsearch.best_estimator_.predict(W) .== drugs)
end

# ╔═╡ 1e503698-21fc-48f6-b9d8-8b4add680b15
let
	W_fos = _bson_fos_opt_factors[:θ][1]
	W_fos = (W_fos .- stats.mean(W_fos)) ./ stats.std(W_fos)
	lr = LogisticRegression(multi_class="ovr", solver="liblinear", max_iter=1000)
	parameters = Dict(:C => 10.0 .^ (-15:1:15))
	gridsearch = GridSearchCV(lr, parameters)
	fit!(gridsearch, W_fos, drugs)
	print(gridsearch.best_score_)
	print(gridsearch.best_params_)
	stats.mean(gridsearch.best_estimator_.predict(W_fos) .== drugs)
end

# ╔═╡ 7ebf07be-60d4-427e-9186-ebeffe7e5208
let
	_bson_file = BSON.load("../../data/factor_results_joint_sweep_k_30_wb_0.1.bson");
	_bson_file[:hist]
end

# ╔═╡ c685bbe3-14d0-4e52-96a1-f816a7045524
let
	k = 1000
	name = "please_work_$(round(k; digits=2))"
	print(name)
end

# ╔═╡ 4e6f9075-b441-4abe-a85c-411f6b25a342
md" # Looking at different k's for joint"

# ╔═╡ aa00407a-6394-478b-85fc-30ca2f37cfc7
begin
	joint_factorization = BSON.load("../../data/factor_results_joint_k_sweep_k_11.bson");
end

# ╔═╡ 089e3a1d-6dc5-4c69-a0b9-aed5754631ed
begin
	features = Dict()
	for i in 13:31
		features[i]=BSON.load("../../data/factor_results_joint_k_sweep_k_$i.bson")[:θ][1]
	end
end

# ╔═╡ 4b85a07f-c9e1-4284-8b60-018ef2fa96b7
begin
	results = Dict()
	for (k, X) in features
		results[k] = tools.train_classifier(tools.stand_X(X), y)
	end
end

# ╔═╡ 9c0fa5b7-497a-42f2-be6d-6fc5aff8bb31
function get_best_score(scores)
	avg_scores = StatsBase.mean(scores, dims=2)[:]
	best_model = argmax(avg_scores)
	return best_model, avg_scores[best_model]
end

# ╔═╡ 5f132df9-2397-4098-a732-144f5db14eed
get_best_model(r) = tools.get_models()[get_best_score(r[3])[1]]

# ╔═╡ c75ab645-4ca0-4fed-a4e0-9b2326118a8e
VALIDATION_FOLDS = 101:105

# ╔═╡ 3e6c7097-f18a-4a32-b0e0-92990b997d62
test_folds = append!([tools.StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in VALIDATION_FOLDS]...)

# ╔═╡ 813a82f3-2139-4911-920d-e76c71c17483
num_classes = length(unique(y))

# ╔═╡ 2f13c329-f66f-4324-a9fe-1cc13763e88a
begin
	confusion = Dict()
	for (k, X) in features
		θ = get_best_model(results[k])

		C = zeros(num_classes, num_classes, length(test_folds))
		for (j, (train, test)) in enumerate(test_folds)
			tools.fit!(θ, X[train, :], y[train])
            
			ŷ = tools.sk.predict(θ, X[test, :])

			for (yi, ŷi) in zip(y[test], ŷ)
				C[yi, ŷi, j] += 1
			end
		end

		C = C ./ sum(C, dims=2)
		C_avg = stats.mean(C, dims=3)[:, :, 1] #./ sum(C, dims=2)
		acc = diag(C_avg)
		acc_all = [stats.mean(diag(C[:, :, z])) for z in 1:size(C, 3)]

		confusion[k] = (C=C_avg, group_acc=acc, C_all=C, avg_acc=acc_all)
	end

	"Confusion matrices computed"
end

# ╔═╡ fe07d332-0e5f-4766-9fe4-170c28519ed2
begin
	labels = 13:31
	short_labels = labels
	num_datasets = length(labels)
end

# ╔═╡ df33437b-b5c8-4361-a67a-34c1f605bba4
let
	n_trials = length(confusion[labels[1]][4])

	x = repeat(1:num_datasets, inner=n_trials)
	y = [confusion[labels[i]].avg_acc for i in 1:num_datasets]
	y = reduce(vcat, y)

	
	fig = Figure(resolution=(600, 250), fontsize=12)

	ax = Axis(fig[1, 1], xgridvisible=false, ygridvisible=false)
	boxplot!(x, y, 
		strokewidth=1, gap=0.6, whiskerwidth=0.5, 
		markersize=4, color=(:black, 0.5),
		show_outliers=false,
	)

	ylims!(ax, 0.05, 0.8)
	ax.xticks = 1:num_datasets
	ax.yticks = 0:0.25:1.0
	ax.xtickformat = xs -> uppercase.(short_labels)  #string.(labels)"

	save("../../data/prediction/fig_accuracy.pdf", fig)
	fig
end

# ╔═╡ Cell order:
# ╟─493697b2-2e2d-11ed-3f2e-331dabaab6a8
# ╠═a1bd85e4-1b61-4eb6-8b6e-78f95ee7032e
# ╠═950772e1-23a6-4afd-8b8a-e46128ab3fb9
# ╠═12c2e62a-d073-4dff-9331-0f9f40e8aa3f
# ╠═869e2b79-4175-4db9-a9ec-80e9e60ab9f0
# ╠═77362766-d8ae-4f1f-a517-21d23b1c2453
# ╠═95480c96-20c2-4b40-95cd-b0e8a9d6383e
# ╠═b7cf6701-0362-4c24-9602-fdc95f28ebf7
# ╠═d0bc595d-6c70-45d8-9c43-511c7c10b9ea
# ╠═092c9397-a8bc-4b48-9153-b5a63a403dfb
# ╠═3b0884c0-c1ac-4f79-a4ff-56c767fbe91f
# ╠═c5974bb2-fb09-4144-ae42-dc4544a37b1f
# ╠═cef0e85a-f7ba-48c6-958a-5321c39972fa
# ╠═3763eb77-d68b-4eb7-933e-36c2f1ff1f34
# ╠═13697aa3-0a90-4ce5-a032-350ecadca671
# ╠═ee762fc3-2276-42a8-9c15-44df6950ddd9
# ╠═d75d3214-e3fc-441c-9424-b66b68ad174b
# ╠═d653b315-70f0-4253-a815-d3abb56c3af0
# ╠═1bed0399-95b1-4cb2-a834-2eb0da613153
# ╠═15a3f83c-623b-431f-a818-8d125c4ac6a0
# ╠═6c4e4110-1428-4005-a59c-b30ee3b3fe04
# ╠═88a8d702-3b89-43f6-b6b9-08ae8758e1a4
# ╠═f26c1b16-ff8c-40b6-bb1f-8b2e636192dc
# ╠═5cf0b121-67f0-4601-a37a-0991abb7e608
# ╠═6f0fce0f-78a3-4ed2-a4ce-4080d8602a70
# ╠═4573c415-2dee-42ed-83af-67c2efd6d690
# ╠═34a15727-0da9-4296-9ba2-fbfdeaefaba3
# ╠═1e503698-21fc-48f6-b9d8-8b4add680b15
# ╠═7ebf07be-60d4-427e-9186-ebeffe7e5208
# ╠═c685bbe3-14d0-4e52-96a1-f816a7045524
# ╟─4e6f9075-b441-4abe-a85c-411f6b25a342
# ╠═aa00407a-6394-478b-85fc-30ca2f37cfc7
# ╠═089e3a1d-6dc5-4c69-a0b9-aed5754631ed
# ╠═4b85a07f-c9e1-4284-8b60-018ef2fa96b7
# ╠═5f132df9-2397-4098-a732-144f5db14eed
# ╠═9c0fa5b7-497a-42f2-be6d-6fc5aff8bb31
# ╠═c75ab645-4ca0-4fed-a4e0-9b2326118a8e
# ╠═3e6c7097-f18a-4a32-b0e0-92990b997d62
# ╠═813a82f3-2139-4911-920d-e76c71c17483
# ╠═2f13c329-f66f-4324-a9fe-1cc13763e88a
# ╠═fe07d332-0e5f-4766-9fe4-170c28519ed2
# ╠═df33437b-b5c8-4361-a67a-34c1f605bba4
