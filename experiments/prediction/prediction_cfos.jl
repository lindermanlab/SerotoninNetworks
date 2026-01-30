### A Pluto.jl notebook ###
# v0.19.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
end

# ╔═╡ 6a6e0124-cbf7-11ec-11e5-d1e8d2381360
using Pkg; Pkg.activate("../../dev")

# ╔═╡ 7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
begin
	Pkg.add("CairoMakie")
	using CairoMakie
end

# ╔═╡ 3c4ab419-dc20-46d2-a0d5-42ca2e21b40c
begin
	Pkg.add("ScikitLearn")
	using ScikitLearn
	sk = ScikitLearn
end

# ╔═╡ e5f85fff-47f6-405b-9d4a-edd3200c2d5a
using BSON

# ╔═╡ 488787ff-4f7f-42b5-8462-11e36a473ce6
using Random

# ╔═╡ 9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
using LinearAlgebra

# ╔═╡ 38cc281c-124a-44b6-b2da-007f050e60c2
using SerotoninNetworks

# ╔═╡ 0b3afa5b-c356-4cf8-b7a6-a22e4c03b2f1
using PlutoUI

# ╔═╡ 713c4727-64bb-4ee4-b94c-6d718aec6f46
using Clustering

# ╔═╡ 683ea9d1-b567-4202-9bc3-9c7d0246a87e
begin
	@sk_import linear_model: LogisticRegression
	using ScikitLearn.GridSearch: GridSearchCV
end

# ╔═╡ d74b7c91-d603-48af-b3a7-a5d298d4dab9
md"""
# Drug Classification

This notebook takes various unsupervised learning approaches (eg factor analysis) and looks at their ability to make predictions about which drug was administered to a mouse.
"""

# ╔═╡ 385f5b84-cd21-435b-af9c-33676d4b5f70
import StatsBase

# ╔═╡ a69f987f-eaaa-4d6d-a1fe-5810d7e32817
import NPZ

# ╔═╡ 13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
stats = StatsBase

# ╔═╡ 1d5f6399-15a4-42ef-9207-1f8cab07290b
module tools include("./utils.jl") end

# ╔═╡ cc45b340-dda4-406c-b33e-706a6cae41ba
md"""
## Load Raw Behavioral Data

First, we load in raw behavior data, such as the position, velocity, and epoch of the mice.
"""

# ╔═╡ 165e44e0-1265-415f-9156-72a679e27743
ids = get_all_ids()

# ╔═╡ 2523f46c-bf37-4b35-919a-da5302b68acf
NUM_POS = 10

# ╔═╡ 46c4118b-e315-4fff-a15b-20ea6ac167f9
NUM_VEL = 10

# ╔═╡ 4a3068be-d2a2-4923-870a-cccb0ee912c1
NUM_EPOCH = 12

# ╔═╡ f50f16b8-6243-4cfa-bdf2-52a44d958e40
mice = make_mice(
	ids; 
	num_position_bins=NUM_POS, 
	num_velocity_bins=NUM_VEL, 
	use_fos=false
)

# ╔═╡ aa7cad5b-4f46-4e3b-b7d5-8812a1790a68
num_mice = length(mice)

# ╔═╡ 9bb13e62-1636-4012-8303-2cf15f50332d
# y are the drug ids for the 168 mice
y = [m.drug for m in mice]

# ╔═╡ 58a495d3-e253-4eef-9f71-0959bae803bc
datadir(f) = joinpath("../../data/", f)

# ╔═╡ 53399b16-647e-49e0-96a8-42a9a649e7ad
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

# ╔═╡ 96b3798a-15fb-4a76-ba9c-ae2d67ef8156
md"""
## Factor Data

Now, we load in supervised representations from factor analysis, such as
* factors trained on moseq syllables
* factors trained on cfos
* summed cfos intensity in different Allen regions
"""

# ╔═╡ 3cc03db1-bd3a-4b42-a17d-5f2682a4bdc2
begin
	_bson_cfos_factors = BSON.load("../../data/cfos_factor_results_best_cfos_low_k.bson");
	cfos_factors = _bson_cfos_factors[:θ][1];
	cfos_factors_H = _bson_cfos_factors[:θ][2]; #gives us the loadings on the 382533 live voxels
	maxH = maximum(cfos_factors_H);
end

# ╔═╡ ed7259fb-a394-49c8-ab7f-9ceb8cd89895
begin
	_bson_cfos_factors_10 = BSON.load("../../data/cfos_factor_results_best_cfos_k_10.bson");
	_bson_cfos_factors_30 = BSON.load("../../data/cfos_factor_results_best_cfos_k_30.bson");
	W_k_10 = _bson_cfos_factors_10[:θ][1];
	W_k_30 = _bson_cfos_factors_30[:θ][1];
end

# ╔═╡ fc156336-3180-468c-8ac4-dc8d464b13c4
# summed cfos intensities in different Allen regions
cfos_regions = BSON.load("../../data/atlas_factors_89x95x80.bson")[:data];

# ╔═╡ 65586322-46c2-45a4-a122-6c0df13623bd
begin
	_bson_allen_reg = BSON.load("../../data/cfos_factor_results_allen.bson");
	allen_reg_factors = _bson_allen_reg[:θ][1];
	allen_reg_factors_H = _bson_allen_reg[:θ][2]; #gives us the loadings on the 382533 live voxels
	maxA = maximum(allen_reg_factors_H);
end

# ╔═╡ b0fee816-1008-4c8c-a0c1-e888bdbd7f6d
begin
	_bson_behavior_factors = BSON.load("../../data/behavior_factor_results_best_low_k.bson");
	behavior_factors = _bson_behavior_factors[:θ][1];
end

# ╔═╡ a0aa355b-f672-4a72-b91d-6cd4f192a52a
begin
	_bson_old_cfos_factors = BSON.load("../../data/cfos_factor_results_old.bson");
	W_old_cfos = _bson_old_cfos_factors[:θ][1];
end

# ╔═╡ ad03c5b3-370c-4268-b54c-e8eacd387f87
md"""
### Visualizing Factor Data

Create visualizations of the different cfos factorizations so we see what they actually look like in brain space.
"""

# ╔═╡ 334af0a9-d6a8-4c87-bbe7-11f07e3e4e32
begin
	DATAPATH = joinpath(@__DIR__, "../../data/");
	FOS_DATA = joinpath(DATAPATH, "cfos_data.bson");
	_bson_file = BSON.load(FOS_DATA);
	Xall = _bson_file[:X];
	LogXall = log.(1 .+ Xall);
	dims = _bson_file[:dims];
	maxX = maximum(LogXall);
	alive_voxels = (sum(Xall, dims=1) .> 25)[1, :];
end

# ╔═╡ fba94658-f9b5-4d30-8d21-e70379711ddc
size(LogXall)

# ╔═╡ 1838d43d-fbcf-42e0-ada2-c491430a66a2
#helper fxns to visualize data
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
	function mouse_coronal_brain_slices(mouse, y, data)
		fig = Figure(resolution=(800, 800), fontsize=14)
	
		# Heatmap
		axL = Axis(fig[1,1], aspect = 1)
		hm = CairoMakie.heatmap!(axL, make_3d(data[mouse, :])[:, y, :], colorrange = (-maxX, maxX), colormap=:bluesreds)
		axL.title = "Coronal Slice at y=$(round(y/maximum(dims[2]), digits=2))"
	
		# Colorbar
		cb = Colorbar(fig[1, 2], hm, label="Log Cfos intensity")
		
		return fig
	end
	function factor_coronal_brain_slices(k, y, factors)
		fig = Figure(resolution=(800, 800), fontsize=14)
	
		# Heatmap
		axL = Axis(fig[1,1], aspect = 1)
		hm = CairoMakie.heatmap!(axL, make_3d(promote_to_full(factors[:, k]))[:, y, :], colorrange = (-maxH, maxH), colormap=:bluesreds)
		axL.title = "Coronal Slice at y=$(round(y/maximum(dims[2]), digits=2))"
	
		# Colorbar
		cb = Colorbar(fig[1, 2], hm, label="Log Cfos intensity")
		
		return fig
	end
	function coronal_slices(y, mouse, data, k, factors)
		f = Figure()
		CairoMakie.heatmap(f[1,1], make_3d(data[mouse, :])[:, y, :], colorrange = (-maxX, maxX), colormap=:bluesreds)
		CairoMakie.heatmap(f[1,2], make_3d(promote_to_full(factors[:, k]))[:, y, :], colorrange = (-maxH, maxH), colormap=:bluesreds)
		f
	end
end

# ╔═╡ 1b379848-f60c-4f4f-8d54-178b535a83c2
md"Coronal Slice: $(@bind slice PlutoUI.Slider(1:dims[2]; show_value=true))"

# ╔═╡ 4b991196-d25a-48ef-b387-e01ffe593b75
md"Mouse: $(@bind m PlutoUI.Slider(1:168; show_value=true))"

# ╔═╡ b6f86861-c816-4e84-83d6-681f67c13290
md"Factor: $(@bind k PlutoUI.Slider(1:size(cfos_factors_H)[2]; show_value=true))"

# ╔═╡ 5b0d5277-6b79-4ae5-a2c1-d42cd6d11ce2
coronal_slices(slice, m, LogXall, k, cfos_factors_H)

# ╔═╡ 545213fd-292b-4714-b434-16b7cd6f9f06
md"Coronal Slice: $(@bind slice2 PlutoUI.Slider(1:dims[2]; show_value=true))"

# ╔═╡ 250952e6-c716-44c8-82e1-16643bdc85f2
md"Mouse: $(@bind m2 PlutoUI.Slider(1:168; show_value=true))"

# ╔═╡ c0ce3a88-c9df-4e11-8584-bef7a8a73919
md"Factor: $(@bind k2 PlutoUI.Slider(1:size(cfos_factors_H)[2]; show_value=true))"

# ╔═╡ 78784246-613f-4b13-9706-947be23e4a8e
coronal_slices(slice2, m2, LogXall, k2, allen_reg_factors_H)

# ╔═╡ 5c85453f-62cc-4800-9cb3-5bddd6a9d1c3
md"""
## Process Data

Here we combine the behavior and factor data we have loaded in the previous two sections, and combine them into dictionaries for easy use later in the notebook.
"""

# ╔═╡ a9d3c039-4755-4f84-b8ea-0d2721e48a49
features = Dict(
	:allen_reg_factors => allen_reg_factors,
	:cfos_factors => cfos_factors,
	:cfos_factors_k_10 => W_k_10,
	:cfos_factors_k_30 => W_k_30,
	:cfos_factors_old => W_old_cfos,
	:atlas_cfos_regions => cfos_regions,
	:behavior => behavior_factors,
	:position => make_data_matrix(m -> normalized_bincount(m.position, NUM_POS)),
	:velocity => make_data_matrix(m -> normalized_bincount(m.velocity, NUM_VEL)),
	:velocity_epoch => make_data_matrix(m -> get_behavior_distribution(m, NUM_EPOCH, keys=["velocity"])),
	:moseq => make_data_matrix(get_syllable_distribution),
	:moseq_epoch => make_data_matrix(m -> get_syllable_distribution(m, NUM_EPOCH)),
	:moseq_velocity => hcat(
		make_data_matrix(get_syllable_distribution),
		make_data_matrix(m -> normalized_bincount(m.velocity, NUM_VEL))
	),
	:moseq_velocity_epoch => hcat(
		make_data_matrix(m -> get_syllable_distribution(m, NUM_EPOCH)),
		make_data_matrix(m -> get_behavior_distribution(m, NUM_EPOCH, keys=["velocity"]))
	),
);

# ╔═╡ a5c515f7-5273-4f31-af95-9a38302aaee4
num_classes = length(unique(y))

# ╔═╡ bfeb0f0f-1bf9-42b4-a4f2-9d6fa46b7937
drug_names = ["2A", "2AC", "2C", "(2A)", "(2C)", "1A", "1B", "(1A)", "(1B)", ""]

# ╔═╡ bd7c79c9-d3d7-40e9-89ef-8fc9fe7a46a3
labels = [ :position, :velocity, :moseq, :moseq_velocity, :velocity_epoch, :moseq_epoch, :moseq_velocity_epoch, :behavior , :atlas_cfos_regions, :allen_reg_factors, :cfos_factors_k_10, :cfos_factors_k_30, :cfos_factors_old]

# ╔═╡ 88789312-e7bc-48e3-8157-7de09892e18f
num_datasets = length(labels)

# ╔═╡ 28b50ba8-7a9f-4290-8207-023b3357864b
short_labels = ["p", "v", "m", "mv", "ve", "me", "mve","behav", "ROI", "allen", "10", "30", "old"]

# ╔═╡ f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
md"""
## Train Logistic Regressions

We now train logistic regressions to predict drug types from the different unsupervised representations. 
"""

# ╔═╡ 84a0ba6a-62b9-40ef-96b6-232a0158d516
parameters = Dict(:C => 10.0.^(-15:1:15))

# ╔═╡ 773d686b-50b4-42d0-8a95-c1650eefa8a0
lr = LogisticRegression()

# ╔═╡ fdd2786b-b8e8-466d-a268-c61a8966bae5
clf = GridSearchCV(lr, parameters)

# ╔═╡ 0c0f3c5d-837d-4d32-a6a6-7535e30f0741
fit!(clf, W_k_10, y)

# ╔═╡ 9f0b37e6-62ca-41fb-9b90-4f8397718315
clf.best_score_

# ╔═╡ a667f215-a073-4874-886d-ae04447ae749
# ╠═╡ disabled = true
#=╠═╡
# results is a dictionary of many logistic regression parameters
# looks at prediction/utils.jl
# is this trained on the entire dataset???
# why would we be choosing get_best_score from here...?
begin
	results = Dict()
	for (k, X) in features
		results[k] = tools.train_classifier(X, y)
	end
end
  ╠═╡ =#

# ╔═╡ e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╠═╡ disabled = true
#=╠═╡
function get_best_score(scores)
	avg_scores = StatsBase.mean(scores, dims=2)[:]
	best_model = argmax(avg_scores)
	return best_model, avg_scores[best_model]
end
  ╠═╡ =#

# ╔═╡ 76e603eb-9305-4e9c-812c-8700903f8f0b
# ╠═╡ disabled = true
#=╠═╡
VALIDATION_FOLDS = 101:105
  ╠═╡ =#

# ╔═╡ d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
# ╠═╡ disabled = true
#=╠═╡
# five fold cross validation, 5 times to create a box plot
test_folds = append!([tools.StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in VALIDATION_FOLDS]...)
  ╠═╡ =#

# ╔═╡ c185db55-ef5a-46a0-928d-062b9aae19dd
# ╠═╡ disabled = true
#=╠═╡
length(test_folds[6][1]) + length(test_folds[6][2])
  ╠═╡ =#

# ╔═╡ d0a3c0ce-55b9-4206-9037-1285845fc7e2
# ╠═╡ disabled = true
#=╠═╡
get_best_model(r) = tools.get_models()[get_best_score(r[3])[1]]
  ╠═╡ =#

# ╔═╡ 39722f9f-ccbe-46d6-85af-513463ebc9fa
# ╠═╡ disabled = true
#=╠═╡
begin
	confusion = Dict()
	for (k, X) in features
		θ = get_best_model(results[k])

		# C will ultimately be the confusion matrix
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

		# confusion is a dictionary that saves the average accuracy of a classifier
		confusion[k] = (C=C_avg, group_acc=acc, C_all=C, avg_acc=acc_all)
	end

	"Confusion matrices computed"
end
  ╠═╡ =#

# ╔═╡ 5fdc7b0a-d411-4311-bd41-528269636031
# ╠═╡ disabled = true
#=╠═╡
confusion[:cfos_factors_k_10][:avg_acc]
  ╠═╡ =#

# ╔═╡ 13351414-5f1b-4c0a-8e57-696227a67a7f
# ╠═╡ disabled = true
#=╠═╡
begin
	mkpath("../../data/prediction/confusion/")
	for (k, c) in confusion
		NPZ.npzwrite(
			"../../data/prediction/confusion/$(string(k)).npz"; 
			confusion[k]...
		)
	end

	"Confusion matrices saved"
end
  ╠═╡ =#

# ╔═╡ 14f311d3-b79f-4d7f-8286-5db8e4e4cb3b
# ╠═╡ disabled = true
#=╠═╡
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

	ylims!(ax, 0.05, 0.65)
	ax.xticks = 1:num_datasets
	ax.yticks = 0:0.25:1.0
	ax.xtickformat = xs -> uppercase.(short_labels)  #string.(labels)

	save("../../data/prediction/fig_accuracy.png", fig)
	fig
end
  ╠═╡ =#

# ╔═╡ 4b5a1953-e054-4859-aebd-6f111133ecb2
# ╠═╡ disabled = true
#=╠═╡
function make_confusion_plot()
	fig = Figure(resolution=(600, 250), fontsize=10)
	
	axes = [Axis(fig[i, j], xticklabelrotation=π/2) for j in 1:2, i in 1:1]

	hm = nothing
	for i in 1:2
		k = [:cfos_factors, :atlas_cfos_regions][i]
		title = ["Cfos", "Atlas Regions"][i]
		
		ax = axes[i]

		(C, a) = confusion[k]
		
		hm = heatmap!(ax, C, 
			colorrange=(0, 1.0), colormap=:magma
		)
		ax.xticks = 1:10
		ax.xtickformat = xs -> drug_names
		ax.yticks = 1:10
		ax.ytickformat = ys -> drug_names
		
		ax.title = "$title : $(100 * round(StatsBase.mean(a), digits=4))%"
	end

	rowsize!(fig.layout, 1, Aspect(1, 1.0))
	#rowsize!(fig.layout, 2, Aspect(1, 1.0))

	Colorbar(fig[1, 3], hm)

	save("../../data/prediction/fig_confusion.png", fig)
	return fig
end
  ╠═╡ =#

# ╔═╡ ccbf93d7-cbd6-4b19-bce5-ed640740e5e7
# ╠═╡ disabled = true
#=╠═╡
make_confusion_plot()
# note that the blank row/column is presumably saline
  ╠═╡ =#

# ╔═╡ 09d38d7c-76ca-4be4-9553-fb74e8814edd
# ╠═╡ disabled = true
#=╠═╡
md"""
## Feature Importance

What is going on in this section?

get_feature_groups seems to involve some amount of hiearchical clustering...
"""
  ╠═╡ =#

# ╔═╡ 4ae3f63d-e3c2-4e78-82e1-5c504ea4f917
# ╠═╡ disabled = true
#=╠═╡
function get_feature_groups(X; h=1.0)
	Σ = stats.cor(X)
	dendro = hclust(1 .- Σ, linkage=:complete)
	groups = cutree(dendro; h=h)

	return groups
end
  ╠═╡ =#

# ╔═╡ e20f0b05-2a70-46cb-a057-9f18bd3d5d78
# ╠═╡ disabled = true
#=╠═╡
begin
	feature_importance = Dict()
	
	for k in keys(features)
		X = features[k]
		θ = get_best_model(results[k])

		num_examples, num_features = size(X)
		
		groups = get_feature_groups(X)
		num_feature_groups = length(unique(groups))
		
		w = zeros(num_classes, num_feature_groups)
		for g in 1:num_feature_groups
			X̃ = deepcopy(X)

			for j in 1:num_features
				if groups[j] == g
					X̃[:, j] = shuffle(X[:, j])
				end
			end
			
			C = zeros(num_classes, num_classes)
			for (train, test) in test_folds
				tools.fit!(θ, X̃[train, :], y[train])
	            
				ŷ = tools.sk.predict(θ, X̃[test, :])
				for (yi, ŷi) in zip(y[test], ŷ)
					C[yi, ŷi] += 1
				end
				
			end
			
			C = C ./ sum(C, dims=2)
			acc = diag(C)
			
			# Weight = accuracy lost due to shuffling feature group
			w[:, g] = max.(0, confusion[k].group_acc - acc)
		end

		feature_importance[k] = (w=w, groups=groups)
	end

	"Feature importance computed"
end
  ╠═╡ =#

# ╔═╡ a7119b44-707c-4f40-bf99-fb9d6e325013
# ╠═╡ disabled = true
#=╠═╡
# Save feature weights
begin
	feature_groups = Dict{String, Any}()
	feature_orders = Dict{String, Any}()
	full_feature_weights = Dict{String, Any}()
	
	for k in keys(features)
		w, groups = feature_importance[k]

		feature_groups[string(k)] = groups
		feature_orders[string(k)] = hclust(1 .- stats.cor(features[k]), linkage=:complete).order
		
		full_feature_weights[string(k)] = reduce(hcat, map(g -> w[:, g], groups))
	end

	# Save
	mkpath("../../data/prediction")
	NPZ.npzwrite("../../data/prediction/feature_groups.npz", feature_groups)
	NPZ.npzwrite("../../data/prediction/feature_orders.npz", feature_orders)
	NPZ.npzwrite("../../data/prediction/feature_weights.npz", full_feature_weights)
	"Feature importance saved"
end
  ╠═╡ =#

# ╔═╡ b2d70afa-105f-48c9-9b98-efd2cac9c627
# ╠═╡ disabled = true
#=╠═╡
let
	k = "cfos_factors"
	fig = Figure(resolution=(500, 400))
	ax = Axis(fig[1, 1])
	
	hm = heatmap!(ax, 
		full_feature_weights[k][:, feature_orders[k]], 
		colormap=:magma)
	
	Colorbar(fig[1, 2], hm)
	fig
end
  ╠═╡ =#

# ╔═╡ ceb96c7c-3690-4eba-9022-cc215a593313
md"""
## Feature Correlations
"""

# ╔═╡ f53f27f6-eba1-4635-8a43-57e1ff7df98c
# ╠═╡ disabled = true
#=╠═╡
feature_correlation_dataset = :atlas_cfos_regions
  ╠═╡ =#

# ╔═╡ e549eea4-c6dc-4c73-bdbb-8a2731ef9905
# ╠═╡ disabled = true
#=╠═╡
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
  ╠═╡ =#

# ╔═╡ Cell order:
# ╟─d74b7c91-d603-48af-b3a7-a5d298d4dab9
# ╠═6a6e0124-cbf7-11ec-11e5-d1e8d2381360
# ╠═e5f85fff-47f6-405b-9d4a-edd3200c2d5a
# ╠═488787ff-4f7f-42b5-8462-11e36a473ce6
# ╠═9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
# ╠═38cc281c-124a-44b6-b2da-007f050e60c2
# ╠═385f5b84-cd21-435b-af9c-33676d4b5f70
# ╠═7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
# ╠═0b3afa5b-c356-4cf8-b7a6-a22e4c03b2f1
# ╠═a69f987f-eaaa-4d6d-a1fe-5810d7e32817
# ╠═13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
# ╠═1d5f6399-15a4-42ef-9207-1f8cab07290b
# ╠═713c4727-64bb-4ee4-b94c-6d718aec6f46
# ╠═3c4ab419-dc20-46d2-a0d5-42ca2e21b40c
# ╠═683ea9d1-b567-4202-9bc3-9c7d0246a87e
# ╟─cc45b340-dda4-406c-b33e-706a6cae41ba
# ╠═165e44e0-1265-415f-9156-72a679e27743
# ╠═2523f46c-bf37-4b35-919a-da5302b68acf
# ╠═46c4118b-e315-4fff-a15b-20ea6ac167f9
# ╠═4a3068be-d2a2-4923-870a-cccb0ee912c1
# ╠═f50f16b8-6243-4cfa-bdf2-52a44d958e40
# ╠═aa7cad5b-4f46-4e3b-b7d5-8812a1790a68
# ╠═9bb13e62-1636-4012-8303-2cf15f50332d
# ╠═58a495d3-e253-4eef-9f71-0959bae803bc
# ╠═53399b16-647e-49e0-96a8-42a9a649e7ad
# ╟─96b3798a-15fb-4a76-ba9c-ae2d67ef8156
# ╠═3cc03db1-bd3a-4b42-a17d-5f2682a4bdc2
# ╠═ed7259fb-a394-49c8-ab7f-9ceb8cd89895
# ╠═fc156336-3180-468c-8ac4-dc8d464b13c4
# ╠═65586322-46c2-45a4-a122-6c0df13623bd
# ╠═b0fee816-1008-4c8c-a0c1-e888bdbd7f6d
# ╠═a0aa355b-f672-4a72-b91d-6cd4f192a52a
# ╟─ad03c5b3-370c-4268-b54c-e8eacd387f87
# ╠═334af0a9-d6a8-4c87-bbe7-11f07e3e4e32
# ╠═fba94658-f9b5-4d30-8d21-e70379711ddc
# ╠═1838d43d-fbcf-42e0-ada2-c491430a66a2
# ╟─1b379848-f60c-4f4f-8d54-178b535a83c2
# ╟─4b991196-d25a-48ef-b387-e01ffe593b75
# ╟─b6f86861-c816-4e84-83d6-681f67c13290
# ╠═5b0d5277-6b79-4ae5-a2c1-d42cd6d11ce2
# ╟─545213fd-292b-4714-b434-16b7cd6f9f06
# ╟─250952e6-c716-44c8-82e1-16643bdc85f2
# ╟─c0ce3a88-c9df-4e11-8584-bef7a8a73919
# ╠═78784246-613f-4b13-9706-947be23e4a8e
# ╟─5c85453f-62cc-4800-9cb3-5bddd6a9d1c3
# ╠═a9d3c039-4755-4f84-b8ea-0d2721e48a49
# ╠═a5c515f7-5273-4f31-af95-9a38302aaee4
# ╠═bfeb0f0f-1bf9-42b4-a4f2-9d6fa46b7937
# ╠═88789312-e7bc-48e3-8157-7de09892e18f
# ╠═bd7c79c9-d3d7-40e9-89ef-8fc9fe7a46a3
# ╠═28b50ba8-7a9f-4290-8207-023b3357864b
# ╟─f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
# ╠═84a0ba6a-62b9-40ef-96b6-232a0158d516
# ╠═773d686b-50b4-42d0-8a95-c1650eefa8a0
# ╠═fdd2786b-b8e8-466d-a268-c61a8966bae5
# ╠═0c0f3c5d-837d-4d32-a6a6-7535e30f0741
# ╠═9f0b37e6-62ca-41fb-9b90-4f8397718315
# ╠═a667f215-a073-4874-886d-ae04447ae749
# ╠═e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╠═76e603eb-9305-4e9c-812c-8700903f8f0b
# ╠═d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
# ╠═c185db55-ef5a-46a0-928d-062b9aae19dd
# ╠═d0a3c0ce-55b9-4206-9037-1285845fc7e2
# ╠═39722f9f-ccbe-46d6-85af-513463ebc9fa
# ╠═5fdc7b0a-d411-4311-bd41-528269636031
# ╠═13351414-5f1b-4c0a-8e57-696227a67a7f
# ╠═14f311d3-b79f-4d7f-8286-5db8e4e4cb3b
# ╠═4b5a1953-e054-4859-aebd-6f111133ecb2
# ╠═ccbf93d7-cbd6-4b19-bce5-ed640740e5e7
# ╠═09d38d7c-76ca-4be4-9553-fb74e8814edd
# ╠═4ae3f63d-e3c2-4e78-82e1-5c504ea4f917
# ╠═e20f0b05-2a70-46cb-a057-9f18bd3d5d78
# ╠═a7119b44-707c-4f40-bf99-fb9d6e325013
# ╠═b2d70afa-105f-48c9-9b98-efd2cac9c627
# ╟─ceb96c7c-3690-4eba-9022-cc215a593313
# ╠═f53f27f6-eba1-4635-8a43-57e1ff7df98c
# ╠═e549eea4-c6dc-4c73-bdbb-8a2731ef9905
