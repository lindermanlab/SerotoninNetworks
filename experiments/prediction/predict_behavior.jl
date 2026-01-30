### A Pluto.jl notebook ###
# v0.19.4

using Markdown
using InteractiveUtils

# ╔═╡ 70db7f44-8bba-4cc6-9d03-60b85319f1bd
using Pkg; Pkg.activate("../../dev")

# ╔═╡ e5f85fff-47f6-405b-9d4a-edd3200c2d5a
using BSON

# ╔═╡ 488787ff-4f7f-42b5-8462-11e36a473ce6
using Random

# ╔═╡ 9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
using LinearAlgebra

# ╔═╡ 38cc281c-124a-44b6-b2da-007f050e60c2
using SerotoninNetworks

# ╔═╡ 7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
using CairoMakie

# ╔═╡ 713c4727-64bb-4ee4-b94c-6d718aec6f46
using Clustering

# ╔═╡ 385f5b84-cd21-435b-af9c-33676d4b5f70
import StatsBase

# ╔═╡ 13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
stats = StatsBase

# ╔═╡ 1d5f6399-15a4-42ef-9207-1f8cab07290b
module tools include("./utils.jl") end

# ╔═╡ f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
md"""
## Score Datasets
"""

# ╔═╡ e2969ff4-d52f-41f1-b58d-7f44c1691ed0
function get_best_score(scores)
	avg_scores = StatsBase.mean(scores, dims=2)[:]
	best_model = argmax(avg_scores)
	return best_model, avg_scores[best_model]
end

# ╔═╡ 88bb0010-1d00-41e7-9e68-9c3f51ec5c75
md"""
## Confusion Matrices
"""

# ╔═╡ f91b8212-bc00-4413-9a7d-407b95a0780a
VALIDATION_FOLDS = 101:103

# ╔═╡ 69dd42c8-9aea-4335-8c26-4b6a9b6f64f5
get_best_model(r) = tools.get_models()[get_best_score(r[3])[1]]

# ╔═╡ 09d38d7c-76ca-4be4-9553-fb74e8814edd
md"""
## Feature Importance
"""

# ╔═╡ e20f0b05-2a70-46cb-a057-9f18bd3d5d78
# begin
# 	feature_importance = Dict()
	
# 	for k in labels
# 		X = features[k]
# 		θ = get_best_model(results[k])

# 		num_examples, num_features = size(X)
		
# 		groups = get_feature_groups(X)
# 		num_feature_groups = length(unique(groups))
		
# 		w = zeros(num_classes, num_feature_groups)
# 		for g in 1:num_feature_groups
# 			X̃ = deepcopy(X)

# 			for j in 1:num_features
# 				if groups[j] == g
# 					X̃[:, j] = shuffle(X[:, j])
# 				end
# 			end
			
# 			C = zeros(num_classes, num_classes)
# 			for (train, test) in test_folds
# 				tools.fit!(θ, X̃[train, :], y[train])
	            
# 				ŷ = tools.sk.predict(θ, X̃[test, :])
# 				for (yi, ŷi) in zip(y[test], ŷ)
# 					C[yi, ŷi] += 1
# 				end
				
# 			end
			
# 			C = C ./ sum(C, dims=2)
# 			acc = diag(C)
			
# 			# Weight = accuracy lost due to shuffling feature group
# 			w[:, g] = max.(0, confusion[k].acc - acc)
# 		end

# 		feature_importance[k] = (w=w, groups=groups)
# 	end

# 	"Feature importance computed"
# end

# ╔═╡ b2d70afa-105f-48c9-9b98-efd2cac9c627
# let
# 	fig = Figure(resolution=(500, 400))
# 	ax = Axis(fig[1, 1])
	
# 	hm = heatmap!(ax, 
# 		feature_importance[:moseq].w', 
# 		colormap=:magma)
	
# 	Colorbar(fig[1, 2], hm)
# 	fig
# end

# ╔═╡ ceb96c7c-3690-4eba-9022-cc215a593313
md"""
## Feature Correlations
"""

# ╔═╡ f53f27f6-eba1-4635-8a43-57e1ff7df98c
feature_correlation_dataset = :moseq

# ╔═╡ 22f0db08-d154-45e7-8019-424e3ca7383d
function get_feature_groups(X; h=1.0)
	Σ = stats.cor(X)
	dendro = hclust(1 .- Σ, linkage=:complete)
	groups = cutree(dendro; h=h)

	return groups
end

# ╔═╡ 716fce5b-bb4a-4acb-b171-16800d890740
md"""
## Create Data
"""

# ╔═╡ 92fea346-b687-47ed-807c-0c553eddff6c
drug_names = ["2A", "2AC", "2C", "(2A)", "(2C)", "1A", "1B", "(1A)", "(1B)", ""]

# ╔═╡ fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
md"""
## Load Raw Behavioral Data
"""

# ╔═╡ 75cbd2d9-66a3-4878-b635-d5b48034a159
ids = get_all_ids()

# ╔═╡ b030272a-abe5-4bfd-bf19-c1ae5c8dc276
NUM_POS = 10

# ╔═╡ 454a5cec-f2e3-450d-96af-625ed4215887
NUM_VEL = 10

# ╔═╡ de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
NUM_EPOCH = 12

# ╔═╡ bd706862-a663-49d5-978b-425212943e56
mice = make_mice(
	ids; 
	num_position_bins=NUM_POS, 
	num_velocity_bins=NUM_VEL, 
	use_fos=false
)

# ╔═╡ ae3f1e96-9493-416f-90ff-16ee653e485d
num_mice = length(mice)

# ╔═╡ c2d787ab-d66a-4f1f-a639-7901b7238954
y = [m.drug for m in mice]

# ╔═╡ d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
test_folds = append!([tools.StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in VALIDATION_FOLDS]...)

# ╔═╡ 5edd6e53-b983-45d6-8c91-62cdad350b85
num_classes = length(unique(y))

# ╔═╡ f09e6416-2916-4ddd-8d6a-ddccadbb375a
datadir(f) = joinpath("../../data/", f)

# ╔═╡ 081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

# ╔═╡ 073e7c09-2541-4208-bf08-79dca6e24edb
md"""
## Factor Data
"""

# ╔═╡ ccc54e52-f188-4626-b47b-735439426072
function get_factors()
	list_factors = []
	for index in 1:29
		push!(list_factors, BSON.load("../../data/20-300/cfos_factor_results_behavior_run_$(index).bson")[:θ][1])
	end
	return list_factors
end


# ╔═╡ 66f59112-85f5-44c4-8309-b5215a48acdb
function create_dict_and_labels()
	feature_dict = Dict(:moseq => make_data_matrix(get_syllable_distribution),)
	labels = [:moseq,]
	factors = get_factors()
	behave_num = 1
	for factor in factors
		# create unique symbol, add to label and dict
		b_symbol = Symbol("behavior$(behave_num)")
		push!(labels, b_symbol)
		push!(feature_dict, b_symbol => factor)
		behave_num = behave_num + 1
	end
	return labels, feature_dict
end

# ╔═╡ 4d293e55-1af0-4304-8bf6-64f33b9fc9b4
labels, features = create_dict_and_labels()

# ╔═╡ a667f215-a073-4874-886d-ae04447ae749
begin
	results = Dict()
	for (k, X) in features
		results[k] = tools.train_classifier(X, y)
	end
end

# ╔═╡ 39722f9f-ccbe-46d6-85af-513463ebc9fa
begin
	confusion = Dict()
	for (k, X) in features
		θ = get_best_model(results[k])

		C = zeros(num_classes, num_classes)
		for (train, test) in test_folds
			tools.fit!(θ, X[train, :], y[train])
            
			ŷ = tools.sk.predict(θ, X[test, :])

			for (yi, ŷi) in zip(y[test], ŷ)
				C[yi, ŷi] += 1
			end
		end

		C = C ./ sum(C, dims=2)
		acc = diag(C)

		confusion[k] = (C=C, acc=acc)
	end

	"Confusion matrices computed"
end

# ╔═╡ 4b5a1953-e054-4859-aebd-6f111133ecb2
function make_confusion_plot()
	fig = Figure(resolution=(750, 500), fontsize=10)
	
	axes = [Axis(fig[i, j], xticklabelrotation=π/2) for j in 1:3, i in 1:2]

	hm = nothing
	for i in 1:6
		ax = axes[i]
		i = i + 10
		k = labels[i]
		(C, a) = confusion[k]
		
		hm = heatmap!(ax, C, 
			colorrange=(0, 1.0), colormap=:magma
		)
		ax.xticks = 1:10
		ax.xtickformat = xs -> drug_names
		ax.yticks = 1:10
		ax.ytickformat = ys -> drug_names
		
		ax.title = "$k : $(round(StatsBase.mean(a), digits=2))"
	end

	rowsize!(fig.layout, 1, Aspect(1, 1.0))
	rowsize!(fig.layout, 2, Aspect(1, 1.0))

	Colorbar(fig[1:2, 4], hm)
	
	return fig
end

# ╔═╡ fb40f084-63de-4847-b7a8-184f600d319f
make_confusion_plot()

# ╔═╡ 47233608-1d40-44fb-b35a-f5786bd8010c
function plot_acc_for_k()
	accuracy = []
	# loop through the accuracies
	for i in 1:29
		
		k = labels[i]
		(C,a) = confusion[k]
		push!(accuracy, round(StatsBase.mean(a), digits=2))
	end
	
	# create the k values
	xAxis = []
	for k2 in 20: 10: 300
		push!(xAxis, k2)
	end
	x = Float64.(xAxis)

	# create the figure and plot the line
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "K", ylabel = "Accuracy",
    title = "Change in Accuracy over changing k")

	lines!(x, Float64.(accuracy), color = :darkgreen, linewidth = 4, label = "Accuracy at iterations = 50")
	scatter!(x, Float64.(accuracy))
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()
		
end

# ╔═╡ 35c4d141-e5ca-44f0-8700-ddc0a4f31a71
 plot_acc_for_k()

# ╔═╡ e549eea4-c6dc-4c73-bdbb-8a2731ef9905
let
	k = feature_correlation_dataset
	
	X = features[k]
	Σ = stats.cor(X)
	
	dendro = hclust(1 .- Σ, linkage=:complete)
	α = dendro.order
	groups = get_feature_groups(X)
	@show length(unique(groups))

	n = size(Σ, 2)

	fig = Figure(resolution=(500, 300), fontsize=10)
	ax = Axis(fig[1, 1])

	hm = heatmap!(ax, 
		n:-1:1, 1:n, Σ[α, α],
		colormap=:bluesreds, colorrange=(-1, 1))

	ax.ytickformat = xs -> string.(Int.((n+1) .- xs))
	ax.xticks = 1:n
	ax.xtickformat = xs -> string.(groups[α])
	ax.title = string.(k)
	
	Colorbar(fig[1, 2], hm)
	colsize!(fig.layout, 1, Aspect(1, 1.0))
	fig
end

# ╔═╡ 70cdfc96-e5ba-482c-9aff-631f1b89c793
num_datasets = length(features)

# ╔═╡ 83683443-eeae-48c6-a822-4ea2a8ce5e24
# behavior_factors = BSON.load("../../data/BSON30-200/cfos_factor_results_behavior_48.bson")[:θ][1];

# ╔═╡ 08bb1a53-36c4-44dc-bf0c-cd85d184bef6
factors_list = get_factors()

# ╔═╡ b69b05fb-177e-4b17-9629-535125ff58ba
md"""
## Appendix
"""

# ╔═╡ 497cd785-66a0-4aff-a0a0-489132f54446
# rfm(X; n=100) = [X max.(0, X * randn(size(X, 2), n))]

# ╔═╡ 3802d6dd-431c-411b-bc3e-787b5fb7c94a
# function pc(X; k=5)
# 	u, s, v = svd(features[:position])
# 	return u[:, 1:k] * diagm(s[1:k]) * v[:, 1:k]'
# end

# ╔═╡ 9c5837cb-a60c-45f1-b53e-045fa7f965ea
# models = [
# 	LogisticRegression(; multi_class="ovr", solver="liblinear", max_iter=1000, 
# 		C=1e-7),
# 	RandomForestClassifier(max_depth=20, n_estimators=100, max_features=1),
# 	AdaBoostClassifier(),
# 	SVC(kernel="poly", C=1e1),
# 	MultinomialNB(),
# ];

# ╔═╡ Cell order:
# ╠═70db7f44-8bba-4cc6-9d03-60b85319f1bd
# ╠═e5f85fff-47f6-405b-9d4a-edd3200c2d5a
# ╠═488787ff-4f7f-42b5-8462-11e36a473ce6
# ╠═9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
# ╠═38cc281c-124a-44b6-b2da-007f050e60c2
# ╠═385f5b84-cd21-435b-af9c-33676d4b5f70
# ╠═7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
# ╠═13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
# ╠═1d5f6399-15a4-42ef-9207-1f8cab07290b
# ╠═713c4727-64bb-4ee4-b94c-6d718aec6f46
# ╠═f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
# ╠═a667f215-a073-4874-886d-ae04447ae749
# ╠═e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╠═88bb0010-1d00-41e7-9e68-9c3f51ec5c75
# ╠═f91b8212-bc00-4413-9a7d-407b95a0780a
# ╠═d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
# ╠═69dd42c8-9aea-4335-8c26-4b6a9b6f64f5
# ╠═39722f9f-ccbe-46d6-85af-513463ebc9fa
# ╟─fb40f084-63de-4847-b7a8-184f600d319f
# ╠═4b5a1953-e054-4859-aebd-6f111133ecb2
# ╠═47233608-1d40-44fb-b35a-f5786bd8010c
# ╠═35c4d141-e5ca-44f0-8700-ddc0a4f31a71
# ╠═09d38d7c-76ca-4be4-9553-fb74e8814edd
# ╠═e20f0b05-2a70-46cb-a057-9f18bd3d5d78
# ╟─b2d70afa-105f-48c9-9b98-efd2cac9c627
# ╟─ceb96c7c-3690-4eba-9022-cc215a593313
# ╠═f53f27f6-eba1-4635-8a43-57e1ff7df98c
# ╟─e549eea4-c6dc-4c73-bdbb-8a2731ef9905
# ╟─22f0db08-d154-45e7-8019-424e3ca7383d
# ╟─716fce5b-bb4a-4acb-b171-16800d890740
# ╠═66f59112-85f5-44c4-8309-b5215a48acdb
# ╠═4d293e55-1af0-4304-8bf6-64f33b9fc9b4
# ╠═5edd6e53-b983-45d6-8c91-62cdad350b85
# ╠═92fea346-b687-47ed-807c-0c553eddff6c
# ╠═70cdfc96-e5ba-482c-9aff-631f1b89c793
# ╟─fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
# ╠═75cbd2d9-66a3-4878-b635-d5b48034a159
# ╠═b030272a-abe5-4bfd-bf19-c1ae5c8dc276
# ╠═454a5cec-f2e3-450d-96af-625ed4215887
# ╠═de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
# ╠═bd706862-a663-49d5-978b-425212943e56
# ╠═ae3f1e96-9493-416f-90ff-16ee653e485d
# ╠═c2d787ab-d66a-4f1f-a639-7901b7238954
# ╠═f09e6416-2916-4ddd-8d6a-ddccadbb375a
# ╠═081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
# ╟─073e7c09-2541-4208-bf08-79dca6e24edb
# ╠═ccc54e52-f188-4626-b47b-735439426072
# ╠═83683443-eeae-48c6-a822-4ea2a8ce5e24
# ╠═08bb1a53-36c4-44dc-bf0c-cd85d184bef6
# ╟─b69b05fb-177e-4b17-9629-535125ff58ba
# ╠═497cd785-66a0-4aff-a0a0-489132f54446
# ╠═3802d6dd-431c-411b-bc3e-787b5fb7c94a
# ╠═9c5837cb-a60c-45f1-b53e-045fa7f965ea
