### A Pluto.jl notebook ###
# v0.19.12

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

# ╔═╡ eb5cb040-2875-484a-8671-e90b61b591e7
begin
	Pkg.add("HypertextLiteral")
	using HypertextLiteral
end

# ╔═╡ 5f5c9f78-347f-4c89-b91d-00b8ac0ce70d
begin
	Pkg.add("MAT")
	import MAT
end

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

# ╔═╡ 52b81962-5d33-425d-b09b-0295da9aa978
using PlutoUI

# ╔═╡ 452bee39-5365-4458-b056-f2d3ec35860f
using HDF5

# ╔═╡ 716014c9-a818-40db-9614-32570559737e
using StatsBase: mean, median

# ╔═╡ 446aca7a-8669-4675-b48c-8771ec3f1a7b
md"""
Goal for this nb is to summarize our current status, and be a launching point for understanding how the brain decomposition and the behavior decomposition are combining to create the joint decomposition.

TODO: 
* a core question: how to compare factors with different random seeds
* maybe revisit the b+f regularization question
* you should really modify the code so that it contains the hyperparameter settings in the bson dictionary for replication
* somehow I really need to understand how brain and behavior are combining to give a joint that doesn't give much more signal than brain...
"""

# ╔═╡ 385f5b84-cd21-435b-af9c-33676d4b5f70
import StatsBase

# ╔═╡ a69f987f-eaaa-4d6d-a1fe-5810d7e32817
import NPZ

# ╔═╡ 13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
stats = StatsBase

# ╔═╡ 1d5f6399-15a4-42ef-9207-1f8cab07290b
module tools include("./utils.jl") end

# ╔═╡ fafb50ec-e7c2-47a3-a1e9-86beb86d0412
@bind screenWidth @htl("""
	<div>
	<script>
		var div = currentScript.parentElement
		div.value = screen.width
	</script>
	</div>
""")

# ╔═╡ 49ef187c-3f4e-4da8-9975-794bd6c39298
md"""
# Data wrangling

* imports behavior and brain data
* organizes into a dictionary for easy use later
"""

# ╔═╡ af97c50a-ab52-4038-815b-56601f819c11
md"""
### Importing parameters
"""

# ╔═╡ 930012d1-6946-48dd-8245-d763158c3bb4
DATAPATH = joinpath(@__DIR__, "../../data/")

# ╔═╡ 5bce00b8-9f2c-43e3-a8fe-65c31f30679c
data = BSON.load(joinpath(DATAPATH, "cfos_factor_results_inputs.bson"));

# ╔═╡ 512efaab-bbf0-4cfa-a005-0503cdf92775
params = data[:params]

# ╔═╡ 850b3a01-438f-4537-9dc9-1e8596d63efb
dims = params.dims

# ╔═╡ 8388e2cd-2cb0-4ae2-a562-bd654b80eb5a
drugs = params.drugs

# ╔═╡ db80e787-fa6c-4c63-875a-376070991197
drug_ids = sort(unique(drugs))

# ╔═╡ e608a157-7774-4219-acc8-4c6f4f5e1f18
drug_colors = [:darkgreen, :red, :gray][[1, 1, 1, 2, 2, 1, 1, 2, 2, 3]]

# ╔═╡ fa59dbc6-3cbc-4d9a-aee7-9ecc8a82796e
drug_labels = ["2A", "2AC", "2C", "2A", "2C", "1A", "1B", "1A", "1B", "S"]

# ╔═╡ 721087a9-ccfa-449a-bad2-3a3b1a2692e3
# number of factors
K = 15

# ╔═╡ 33343975-b829-440a-976b-a0d7b05e9a79
factor_titles = ["Mouse", "Moseq", "Position", "Epoch"]

# ╔═╡ 0e6a7766-44d6-48bf-aa2d-5d70835fb7f3
md"""
### Importing moseq syllables
"""

# ╔═╡ 7e6660ab-a63c-40b2-9c1e-8562dcbf8c4e
moseq_groups = h5open("../../data/behaviour/syllable_cluster.h5") do fid
	groups_raw = read(fid["labels"])
	group_ids_raw = sort(unique(groups_raw))

	map(g -> Dict(group_ids_raw .=> 1:length(group_ids_raw))[g], groups_raw)
end;

# ╔═╡ 27f2471a-2717-425d-aa15-78fb85ae2ea2
factor_labels = [
	drugs,
	moseq_groups,
	nothing,
	nothing,
	nothing
]

# ╔═╡ f4c3d8da-8fd6-4058-b05a-c259922c19ce
md"""
### Importing fos data
"""

# ╔═╡ b373cf57-da34-494f-a74d-7e08cc22b7a0
begin
	FOS_DATA = joinpath(DATAPATH, "cfos_data.bson")
	cfos_data = BSON.load(FOS_DATA)
	fos_raw = cfos_data[:X]
end

# ╔═╡ 8545c3d9-a9d1-4ddf-902a-24d16773133b
md"""
### Importing Raw Behavioral Data
"""

# ╔═╡ e3fffe66-192c-438c-84dd-d8f6166572f0
begin
	ids = get_all_ids()
	NUM_POS = 10
	NUM_VEL = 10
	NUM_EPOCH = 12
end

# ╔═╡ ea011f78-3676-418e-ae3a-915587213aa6
mice = make_mice(
	ids; 
	num_position_bins=NUM_POS, 
	num_velocity_bins=NUM_VEL, 
	use_fos=false
)

# ╔═╡ ceaa577f-3d2d-4665-b26d-ca2ed3a87c83
begin
	num_mice = length(mice)
	y = [m.drug for m in mice]
end

# ╔═╡ 418e553a-f029-4d9e-b1e6-1241766e45df
datadir(f) = joinpath("../../data/", f)

# ╔═╡ dace17cb-2de5-4722-b07d-0b6e6db58af0
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

# ╔═╡ 1e07e775-9f09-4c37-9844-55be46e471a7
md"""
### Importing brain, behavior, and joint factorizations
"""

# ╔═╡ c0a4e375-eb03-496f-bbe9-e72558a30645
# currently the joint, fos only, and behavior only all have zero regularization
# they are semi-NMF, where the factors must be non-negative, but the weights have no restriction
begin
	joint_factorization = BSON.load("../../data/factor_results_joint_sweep_k_15_wb_10.0.bson");
	fos_only_factorization = BSON.load("../../data/factor_results_only_fos_k_15.bson");
	behav_only_factorization = BSON.load("../../data/factor_results_only_behav_k_30_wb_10_iters_200.bson");
	large_K_factorization = BSON.load("../../data/factor_results_k_50.bson");
end

# ╔═╡ 6c3235a7-b0cc-46b6-94c4-7be523dcfb37
md"""
### Organizing data

Put all the data we have imported above into a dictionary for easy use
"""

# ╔═╡ 6e87e71f-8f86-4d61-8f5b-902ac51a7e95
# deprecated code from when we were demonstrating that choice of k does not matter
# for reconstruction
# begin
# 	features = Dict()
# 	for i in 13:31
# 		features[i]=BSON.load("../../data/factor_results_joint_k_sweep_k_$i.bson")[:θ][1]
# 	end
# end

# ╔═╡ 540ef434-c330-43fc-92ad-22f38218f419
features = Dict(
	:position => make_data_matrix(m -> normalized_bincount(m.position, NUM_POS)),
	:velocity => make_data_matrix(m -> normalized_bincount(m.velocity, NUM_VEL)),
	:velocity_epoch => make_data_matrix(m -> get_behavior_distribution(m, NUM_EPOCH, keys=["velocity"])),
	:moseq => make_data_matrix(get_syllable_distribution),
	:moseq_epoch => make_data_matrix(m -> get_syllable_distribution(m, NUM_EPOCH)),
	:joint => joint_factorization[:θ][1],
	:big_k => large_K_factorization[:θ][1],
	:fos_only => fos_only_factorization[:θ][1],
	:behav_only => behav_only_factorization[:θ][1],
	:fos_and_behav => hcat(fos_only_factorization[:θ][1], behav_only_factorization[:θ][1]),
	:moseq_velocity => hcat(
		make_data_matrix(get_syllable_distribution),
		make_data_matrix(m -> normalized_bincount(m.velocity, NUM_VEL))
	),
	:moseq_velocity_epoch => hcat(
		make_data_matrix(m -> get_syllable_distribution(m, NUM_EPOCH)),
		make_data_matrix(m -> get_behavior_distribution(m, NUM_EPOCH, keys=["velocity"]))
	),
);

# ╔═╡ 06109bc8-df14-434b-8bd8-41340da887ba
# labels = 13:31
labels = [ :position, :velocity, :moseq, :moseq_velocity, :velocity_epoch, :moseq_epoch, :moseq_velocity_epoch, :behav_only, :fos_only, :fos_and_behav, :joint]

# ╔═╡ 3c82c97c-789c-4814-a6f6-4a2247f7cb2a
begin
	num_classes = length(unique(y))
	drug_names = ["2A", "2AC", "2C", "(2A)", "(2C)", "1A", "1B", "(1A)", "(1B)", ""]
	num_datasets = length(labels)
end

# ╔═╡ 15f9d643-841d-4aca-9ba1-e52757189754
# short_labels = labels
short_labels = ["p", "v", "m", "mv", "vt", "mt", "mvt", "b", "f", "b+f", "j"]

# ╔═╡ f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
md"""
## Train logistic regression on datasets

The code below trains a family of different logistic regressions (with different regularizations) on the different datasets collected in the dictionary "features." The inputs are the various covariates (position, brain decomposition, etc), and the targets are the labels of the drugs administered to the mice.

In some sense, we are "scoring" the datasets by assigning a cross-validated prediction accuracy.
"""

# ╔═╡ a667f215-a073-4874-886d-ae04447ae749
# note that features is the name of the dictionary that contains
# all the different organizations of the data we are using
begin
	results = Dict()
	for (k, X) in features
		results[k] = tools.train_classifier(tools.stand_X(X), y)
	end
end

# ╔═╡ e2969ff4-d52f-41f1-b58d-7f44c1691ed0
function get_best_score(scores)
	avg_scores = StatsBase.mean(scores, dims=2)[:]
	best_model = argmax(avg_scores)
	return best_model, avg_scores[best_model]
end

# ╔═╡ 88bb0010-1d00-41e7-9e68-9c3f51ec5c75
md"""
## Performance metrics for the different datasets

Since we have fit logistic regressions with the same targets for a variety of different features, we can now examine the performance of these logistic regressions to understand which features are better. 
We currently do so in two ways
* Box plot of the drug classification performance (when the logistic regression is trained on various features)
* Confusion plots of the cross-validated predictions (shown for our three decompositions)
"""

# ╔═╡ d0a3c0ce-55b9-4206-9037-1285845fc7e2
get_best_model(r) = tools.get_models()[get_best_score(r[3])[1]]

# ╔═╡ f91b8212-bc00-4413-9a7d-407b95a0780a
VALIDATION_FOLDS = 101:105

# ╔═╡ d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
test_folds = append!([tools.StratifiedKFold(y; n_folds=5, shuffle=true, random_state=i) for i in VALIDATION_FOLDS]...)

# ╔═╡ 39722f9f-ccbe-46d6-85af-513463ebc9fa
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
# it's probably at least worth glancing at the regularization for b+f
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
	ax.xtickformat = (xs -> short_labels)  #string.(labels)

	# save("../../data/prediction/fig_accuracy.pdf", fig)
	fig
end

# ╔═╡ 4b5a1953-e054-4859-aebd-6f111133ecb2
function make_confusion_plot()
	fig = Figure(resolution=(750, 250), fontsize=10)
	
	axes = [Axis(fig[i, j], xticklabelrotation=π/2) for j in 1:3, i in 1:1]

	hm = nothing
	for i in 1:3
		k = [:fos_only, :behav_only, :joint][i]
		title = ["Fos only", "Behavior only", "Joint"][i]
		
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

	Colorbar(fig[1, 4], hm)

	save("../../data/prediction/fig_confusion.pdf", fig)
	return fig
end

# ╔═╡ fb40f084-63de-4847-b7a8-184f600d319f
make_confusion_plot()

# ╔═╡ c4e83a03-f175-403c-9106-8a0f6c561c70
md"""
## Visualizing the factors
"""

# ╔═╡ 6e033b0c-ea83-496a-b13c-2d08c2f49954
function make_3d(hk)
	c = zeros(params[:num_voxels])
	c[data[:alive_voxels]] = hk
	return reshape(c, dims...) / StatsBase.quantile(abs.(hk), 0.999)
end

# ╔═╡ b13627cf-e27b-486b-a01e-310c96cd918c
function make_fos_fig(z, k, W, H, mags)
	Random.seed!(0)
	fig = Figure(resolution=(800, 300), fontsize=14)

	rel_mag = 1 #mags[k] / sum(mags)
	Wk = 100 * rel_mag * W[:, k] / norm(W[:, k])

	# Heatmap
	axL = Axis(fig[1, 1])
	hidedecorations!(axL)
	hm = heatmap!(axL, make_3d(H[:,k])[:, z, :], colorrange=(-1, 1), colormap=:bluesreds)
	axL.title = "z=$(round(z/maximum(dims[2]), digits=2))"
	axL.yreversed=true

	# Colorbar
	cb = Colorbar(fig[1, 2], hm)

	# Factor plot
	axR = Axis(fig[1, 3])
	hidedecorations!(axR, ticks=false, ticklabels=false)
	factor_weights = [StatsBase.mean(Wk[drugs .== d]) for d in drug_ids]

	# First a barplot
	barplot!(axR, drug_ids, factor_weights, 
		color=drug_colors, 
		strokewidth=1,
	)

	hlines!(axR, [0], color=:black, lw=2)

	#upper_lim = 100*maximum(factor_weights)
	
	# Then a scatter plot
	scatter!(axR, 
		drugs .+ 0.2rand(length(drugs)) .- 0.1, 
		Wk, 
		markersize=5, 
		color=:black,
		#color=drug_colors[drugs],
		#strokewidth=2,
		#show_median=true,
	)
	
	axR.xticks = 1:10
	axR.xtickformat = xs -> drug_labels
	axR.title = "Component $k"

	# Tweak column sizes
	colsize!(fig.layout, 1, Aspect(1, 1.0))
	
	return fig
end

# ╔═╡ 404554d9-a6c6-489a-aa6b-5f329aa2ebc6
data[:alive_voxels]

# ╔═╡ ea25d742-dc06-4890-a62e-9da67882b2e4
function reorder(params...)
	K = size(params[1], 2)
	mags = [prod([norm(Wi[:, k]) for Wi in params]) for k in 1:K]
	factor_order = sortperm(mags, rev=true)
	return [Wi[:, factor_order] for Wi in params], mags[factor_order]
end

# ╔═╡ 6cc9a5a7-537a-4ea9-a8a7-2bbb57af8dc9
begin
	(Wj, Hj, Sj, Ej, Pj), magsj = reorder(joint_factorization[:θ]...);
	Hf = fos_only_factorization[:θ][2];
	Sb = behav_only_factorization[:θ][3];
end

# ╔═╡ 7e36cc7c-d680-4be7-9a09-cc15aab65513
function make_component_plot(k)
	factors = (Wj, Sj, Ej, Pj)
	mags = [prod([norm(f[:, k]) for f in factors]) for k in 1:size(Wj, 2)]
	perm = sortperm(mags, rev=true)

	k0 = k
	# k = perm[k]

	f = Figure(resolution=(800, 200), fontsize=8)
	axes = [Axis(f[1, i], xgridvisible=false, ygridvisible=false) 
		for i in 1:length(factors)]

	for (ax, W, title, ids) in zip(axes, factors, factor_titles, factor_labels)
		
		ax.xticks = [-1000]
		if isnothing(ids)
			order = Colon()
		else
			order = sortperm(ids)
		end
		
		if title == "Mouse"
			# Factor plot
			hidedecorations!(ax, ticks=false, ticklabels=false)
			factor_weights = [mean(W[drugs .== d, k]) for d in drug_ids]
			upper_lim = 2*maximum(factor_weights)
			# First a barplot
			barplot!(ax, drug_ids, factor_weights, 
				color=drug_colors, 
				strokewidth=1,
			)
		
			# Then a scatter plot
			scatter!(ax, 
				drugs .+ 0.2rand(length(drugs)) .- 0.1, 
				min.(W[:, k], upper_lim), 
				markersize=5, color=:black
			)
			
			ax.xticks = 1:10
			ax.xtickformat = xs -> drug_labels
		end

		if title == "Moseq"
			unique_ids = sort(unique(ids))
			splits = [findfirst(==(d), ids[order]) for d in unique_ids]
			splits = [splits; length(ids)]
			
			vlines!(ax, splits, color=(:black, 0.5), linewidth=0.5)
			for (s1, s2) in zip(splits[1:end-1], splits[2:end])
				vspan!(ax, [s1], [s2])
			end

			group_names = ["Rear", "Pause", "Dash", "", "Whisk", "Lurch", "", ""]

			ax.xticks = (splits[1:end-1] .+ splits[2:end]) / 2
			ax.xtickformat = xs -> group_names
		end

		if title != "Mouse"
			barplot!(ax, W[order, k], color=:black)
			xlims!(ax, 0.5, size(W, 1)+0.5)
		end
		
		ax.title = title
	end

	supertitle = Label(f[0, :], "Component $k, ($k0), $(mags[k])")
	
	return f
end

# ╔═╡ 3e7a4e8a-81e7-4269-b64e-4e45fcc35445
# the matrices are transposed because of how they are stored in the factorizations
function first_to_second(f, s)
	pinv(transpose(f)) * transpose(s)
end

# ╔═╡ 23b7e87b-79d6-434a-b746-8235760f9d94
CairoMakie.heatmap(make_3d((transpose(c) * first_to_second(Sj, Hj))[1, :])[:, 50, :], colormap=:bluesreds)

# ╔═╡ d26df1f7-7d00-4693-a865-87a407d86733
md"Component (joint): $(@bind kj PlutoUI.Slider(1:K; show_value=true))"

# ╔═╡ 77587b20-55bb-403f-b5de-cacfa2d1ca95
md"Slice: $(@bind z PlutoUI.Slider(1:maximum(dims[2]); show_value=true))"

# ╔═╡ 529a6d96-0b7d-491a-b1f5-2abf2a3e2f93
let 
	f = Figure()
	ax1 = Axis(f[1,1])
	ax2 = Axis(f[1,2])
	CairoMakie.heatmap!(ax1, 10 * make_3d(joint_factorization[:Xf][4, :])[:, z, :] / maximum(abs.(joint_factorization[:Xf][4, :])), colormap=:bluesreds, colorrange=(-1,1))
	ax1.yreversed=true
	CairoMakie.heatmap!(ax2, reshape(fos_raw[1,:], dims)[:, z, :] / maximum(abs.(fos_raw[1,:])), colormap=:bluesreds, colorrange=(-1,1))
	ax2.yreversed=true
	f
end

# ╔═╡ 2bee4806-c25a-47af-a666-14b35dd58088
# Joint
make_fos_fig(z, kj, Wj, Hj, magsj)

# ╔═╡ 7576d0c1-fe84-409c-94ea-9b53817e3c5a
make_component_plot(kj)

# ╔═╡ 231f574c-b00c-4841-b763-a8499bafbec9
md"""
### Visualize all the factors at once
"""

# ╔═╡ bae8ab7a-486c-4a26-a163-a41a8ceb3874
function _get_largest_divisor(K)
	start = Int(floor(sqrt(K)))
	while mod(K, start) != 0
		start = start - 1
	end
	return(start)
end

# ╔═╡ 21f8d7b1-5142-4b74-800e-d069bcf41dd4
function show_all_heatmaps(K, H, SLICE, order, tit, f=Figure())
	H = H ./ maximum(H)
	ld = _get_largest_divisor(K)
	for i in 0:(K-1)
		k = i + 1
		k = order[k]
		id1 = mod(i, ld) + 1
		id2 = Int(floor(i/ld)) + 1
		if i==6
			ax = Axis(f[id1, id2], width=(89 / 1.6), height=(80 / 1.6), title=tit)
		else
			ax = Axis(f[id1, id2], width=(89 / 1.6), height=(80 / 1.6))
		end
		CairoMakie.heatmap!(ax, make_3d(H[:,k])[:, SLICE, :], colorrange=(-1, 1), colormap=:bluesreds)
		ax.yreversed=true
		ax.xticksvisible=false
		ax.yticksvisible=false
		hidedecorations!(ax)
	end
	f
end

# ╔═╡ d3af2ba3-b947-4f9d-92c9-d94a34050474
md"Slice: $(@bind z2 PlutoUI.Slider(1:maximum(dims[2]); show_value=true))"

# ╔═╡ d6ae6ae3-0ccc-4434-9a1b-efb2794b6b15
function show_all_moseq_factors(K, S, feat_impt, f=Figure())
	ld = _get_largest_divisor(K)
	for i in 0:(K-1)
		k = i + 1
		k = feat_impt[k]
		id1 = mod(i, ld) + 1
		id2 = Int(floor(i/ld)) + 1
		ax = Axis(f[id1, id2])
		order = sortperm(moseq_groups)
		unique_ids = sort(unique(moseq_groups))
		splits = [findfirst(==(d), moseq_groups[order]) for d in unique_ids]
		splits = [splits; length(moseq_groups)]
		
		vlines!(ax, splits, color=(:black, 0.5), linewidth=0.5)
		for (s1, s2) in zip(splits[1:end-1], splits[2:end])
			vspan!(ax, [s1], [s2])
		end

		group_names = ["R", "P", "D", "", "W", "L", "", ""]
		ax.xticks = (splits[1:end-1] .+ splits[2:end]) / 2
		ax.xtickformat = xs -> group_names
		barplot!(ax, S[order, k], color=:black)
		xlims!(ax, 0.5, size(S, 1)+0.5)
		ax.xticksvisible=false
		ax.yticksvisible=false
	end
	f
end

# ╔═╡ 6464c384-2bf2-4482-a275-0c0c17017cca
function show_all_loadings(K, W, feat_impt, f=Figure())
	ld = _get_largest_divisor(K)
	for i in 0:(K-1)
		k = i + 1
		k = feat_impt[k]
		id1 = mod(i, ld) + 1
		id2 = Int(floor(i/ld)) + 1
		# Factor plot
		ax = Axis(f[id1, id2])
		hidedecorations!(ax, ticks=false, ticklabels=false)
		factor_weights = [StatsBase.mean(W[drugs .== d,k]) for d in drug_ids]
	
		# First a barplot
		barplot!(ax, drug_ids, factor_weights, 
			color=drug_colors, 
			strokewidth=1,
		)
	
		hlines!(ax, [0], color=:black, lw=2)
		
		# Then a scatter plot
		scatter!(ax, 
			drugs .+ 0.2rand(length(drugs)) .- 0.1, 
			W[:, k], 
			markersize=5, 
			color=:black,
		)
		
		ax.xticks = 1:10
		ax.xtickformat = xs -> drug_labels
		ax.xticklabelrotation = 45
		resize!(f, (1000,1000))
		end
	f
end

# ╔═╡ 09d38d7c-76ca-4be4-9553-fb74e8814edd
md"""
## Feature Importance

For the purpose of comparing the roles of different factors in different decompositions (eg in brain vs joint), it may be helpful to have a measure of feature importance for each factor.
"""

# ╔═╡ e20f0b05-2a70-46cb-a057-9f18bd3d5d78
# ╠═╡ disabled = true
#=╠═╡
begin
	feature_importance = Dict()
	
	#for k in keys(features)
	for k in [:joint, :big_k]
		X = features[k]
		θ = get_best_model(results[k])

		num_examples, num_features = size(X)
		
		#groups = get_feature_groups(X)
		groups = 1:num_features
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
		inds = sortperm(vec(stats.mean(w, dims=1)), rev=true)
		feature_importance[k] = (w=w, groups=groups, inds=inds)
	end

	"Feature importance computed"
end
  ╠═╡ =#

# ╔═╡ a45183a8-b1de-435c-aefa-8cd8bcf14004
#=╠═╡
let
	f = Figure()
	show_all_heatmaps(15, Hj, z2, feature_importance[:joint][:inds], "joint",f[1,1])
	show_all_heatmaps(15, Hf, z2, feature_importance[:joint][:inds], "fos only", f[1,3])
	f
end
  ╠═╡ =#

# ╔═╡ 74b2af62-048a-4f9f-8962-91c8d6674975
#=╠═╡
let
	f = Figure()
	show_all_heatmaps(15, Hj, z2, feature_importance[:joint][:inds], "joint",f[1,1])
	show_all_moseq_factors(15, Sj, feature_importance[:joint][:inds], f[1,2])
	f
end
  ╠═╡ =#

# ╔═╡ c7575c78-d291-4bbf-99ad-db9c3a0a8961
#=╠═╡
let
	f = Figure()
	show_all_heatmaps(15, Hj, z2, feature_importance[:joint][:inds], "joint",f)
	f
end
  ╠═╡ =#

# ╔═╡ 1c90234a-bec1-4dcd-8a8a-e605e1a21fe9
#=╠═╡
let
	f = Figure()
	show_all_heatmaps(15, Hf, z2, feature_importance[:fos_only][:inds], "fos only", f)
	f
end
  ╠═╡ =#

# ╔═╡ 8f821e31-bd3b-4fab-a2d4-4c7e3e80a79b
#=╠═╡
let
	f = Figure()
	show_all_loadings(15, fos_only_factorization[1], feature_importance[:fos_only][:inds], f)
	f
end
  ╠═╡ =#

# ╔═╡ a2133906-a155-4b19-a226-7ef91963e5d9
#=╠═╡
let
	f = Figure()
	show_all_loadings(15, Wj, feature_importance[:joint][:inds], f)
	f
end
  ╠═╡ =#

# ╔═╡ 8184c02c-cd4b-4803-88aa-c9bf42da6601
#=╠═╡
let
	f = Figure()
	show_all_moseq_factors(15, Sj, feature_importance[:joint][:inds], f)
	f
end
  ╠═╡ =#

# ╔═╡ 6ccd7150-ebb7-432c-a150-125922cfca7c
#=╠═╡
let
	f = Figure()
	show_all_moseq_factors(30, Sb, feature_importance[:behav_only][:inds], f)
	f
end
  ╠═╡ =#

# ╔═╡ 10053f5d-9b17-4d26-a6ac-72c2d4a3b95c
#=╠═╡
let
	f = Figure()
	show_all_loadings(30, behav_only_factorization[1], feature_importance[:behav_only][:inds], f)
	f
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
	k = "joint"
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
feature_correlation_dataset = :moseq_epoch
  ╠═╡ =#

# ╔═╡ 22f0db08-d154-45e7-8019-424e3ca7383d
# ╠═╡ disabled = true
#=╠═╡
function get_feature_groups(X; h=1.0)
	Σ = stats.cor(X)
	dendro = hclust(1 .- Σ, linkage=:complete)
	groups = cutree(dendro; h=h)

	return groups
end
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

# ╔═╡ 30420db2-60e7-4287-b96e-6c7097cc2c61
md"""
## Writing the factors to .mat files

The code blocks writing to .mat files are currently commented out to prevent overwriting when the pluto.nb runs automatically

.mat files are useful because that is the preferred format for neuroscientists

Note that we have been ordering the features using some notion of feature importance
"""

# ╔═╡ f4f67e1e-d9f8-4904-ba28-a194e8298952
#=╠═╡
function make_dict(factorization, flag)
	Dict(
			"params" => factorization[:θ],
			"Xf" => factorization[:Xf],
			"Xb" => factorization[:Xb],
			"alive_voxels" => data[:alive_voxels],
			"feature_order" => feature_importance[flag][:inds], 
			"fos_to_behavior" => first_to_second(factorization[:θ][2], factorization[:θ][3]),
			"behavior_to_fos" => first_to_second(factorization[:θ][3], factorization[:θ][2]),
			"fos_to_position" => first_to_second(factorization[:θ][2], factorization[:θ][4]),
			"fos_to_epoch" => first_to_second(factorization[:θ][2], factorization[:θ][5]),
		)
end
  ╠═╡ =#

# ╔═╡ b63ab85a-956d-4e45-91ba-928b3a394878
# ╠═╡ disabled = true
#=╠═╡
let
	MAT.matwrite(joinpath(DATAPATH, "joint_k_15_pe.mat"),
		make_dict(joint_factorization, :joint); compress=true)
end
  ╠═╡ =#

# ╔═╡ f8511f8c-1654-4456-8554-00ad9249239f
# ╠═╡ disabled = true
#=╠═╡
let
	MAT.matwrite(joinpath(DATAPATH, "fos_only_k_15.mat"),
		make_dict(fos_only_factorization, :fos_only) ; compress=true)
end
  ╠═╡ =#

# ╔═╡ b54f6c74-4ddf-4fd8-b122-8ffaa60cb8b0
# ╠═╡ disabled = true
#=╠═╡
let
	MAT.matwrite(joinpath(DATAPATH, "behav_only_k_30.mat"),
		make_dict(behav_only_factorization, :behav_only); compress=true)
end
  ╠═╡ =#

# ╔═╡ e1cc3bfb-69b8-48f1-8b7a-9db79c26d0f8
# ╠═╡ disabled = true
#=╠═╡
let
	MAT.matwrite(joinpath(DATAPATH, "joint_k_50.mat"),
		make_dict(large_K_factorization, :big_k); compress=true)
end
  ╠═╡ =#

# ╔═╡ Cell order:
# ╟─446aca7a-8669-4675-b48c-8771ec3f1a7b
# ╠═6a6e0124-cbf7-11ec-11e5-d1e8d2381360
# ╠═e5f85fff-47f6-405b-9d4a-edd3200c2d5a
# ╠═488787ff-4f7f-42b5-8462-11e36a473ce6
# ╠═9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
# ╠═38cc281c-124a-44b6-b2da-007f050e60c2
# ╠═385f5b84-cd21-435b-af9c-33676d4b5f70
# ╠═7ae1f8e7-7ddd-4fcd-bf9c-acae1d7488f2
# ╠═a69f987f-eaaa-4d6d-a1fe-5810d7e32817
# ╠═13ff6a6f-4a4c-4bb6-b1d0-49ecc6a04e5a
# ╠═1d5f6399-15a4-42ef-9207-1f8cab07290b
# ╠═713c4727-64bb-4ee4-b94c-6d718aec6f46
# ╠═52b81962-5d33-425d-b09b-0295da9aa978
# ╠═452bee39-5365-4458-b056-f2d3ec35860f
# ╠═716014c9-a818-40db-9614-32570559737e
# ╠═eb5cb040-2875-484a-8671-e90b61b591e7
# ╠═fafb50ec-e7c2-47a3-a1e9-86beb86d0412
# ╟─49ef187c-3f4e-4da8-9975-794bd6c39298
# ╟─af97c50a-ab52-4038-815b-56601f819c11
# ╠═930012d1-6946-48dd-8245-d763158c3bb4
# ╠═5bce00b8-9f2c-43e3-a8fe-65c31f30679c
# ╠═512efaab-bbf0-4cfa-a005-0503cdf92775
# ╠═850b3a01-438f-4537-9dc9-1e8596d63efb
# ╠═8388e2cd-2cb0-4ae2-a562-bd654b80eb5a
# ╠═db80e787-fa6c-4c63-875a-376070991197
# ╠═e608a157-7774-4219-acc8-4c6f4f5e1f18
# ╠═fa59dbc6-3cbc-4d9a-aee7-9ecc8a82796e
# ╠═721087a9-ccfa-449a-bad2-3a3b1a2692e3
# ╠═33343975-b829-440a-976b-a0d7b05e9a79
# ╠═27f2471a-2717-425d-aa15-78fb85ae2ea2
# ╟─0e6a7766-44d6-48bf-aa2d-5d70835fb7f3
# ╠═7e6660ab-a63c-40b2-9c1e-8562dcbf8c4e
# ╟─f4c3d8da-8fd6-4058-b05a-c259922c19ce
# ╠═b373cf57-da34-494f-a74d-7e08cc22b7a0
# ╠═8545c3d9-a9d1-4ddf-902a-24d16773133b
# ╠═e3fffe66-192c-438c-84dd-d8f6166572f0
# ╠═ea011f78-3676-418e-ae3a-915587213aa6
# ╠═ceaa577f-3d2d-4665-b26d-ca2ed3a87c83
# ╠═418e553a-f029-4d9e-b1e6-1241766e45df
# ╠═dace17cb-2de5-4722-b07d-0b6e6db58af0
# ╟─1e07e775-9f09-4c37-9844-55be46e471a7
# ╠═c0a4e375-eb03-496f-bbe9-e72558a30645
# ╟─6c3235a7-b0cc-46b6-94c4-7be523dcfb37
# ╠═6e87e71f-8f86-4d61-8f5b-902ac51a7e95
# ╠═540ef434-c330-43fc-92ad-22f38218f419
# ╠═3c82c97c-789c-4814-a6f6-4a2247f7cb2a
# ╠═06109bc8-df14-434b-8bd8-41340da887ba
# ╠═15f9d643-841d-4aca-9ba1-e52757189754
# ╟─f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
# ╠═a667f215-a073-4874-886d-ae04447ae749
# ╠═e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╠═88bb0010-1d00-41e7-9e68-9c3f51ec5c75
# ╠═d313ec98-88c2-4f95-89ef-3e7ceed2b5c4
# ╠═d0a3c0ce-55b9-4206-9037-1285845fc7e2
# ╠═39722f9f-ccbe-46d6-85af-513463ebc9fa
# ╟─13351414-5f1b-4c0a-8e57-696227a67a7f
# ╠═f91b8212-bc00-4413-9a7d-407b95a0780a
# ╠═14f311d3-b79f-4d7f-8286-5db8e4e4cb3b
# ╠═fb40f084-63de-4847-b7a8-184f600d319f
# ╠═4b5a1953-e054-4859-aebd-6f111133ecb2
# ╟─c4e83a03-f175-403c-9106-8a0f6c561c70
# ╠═b13627cf-e27b-486b-a01e-310c96cd918c
# ╠═7e36cc7c-d680-4be7-9a09-cc15aab65513
# ╠═6e033b0c-ea83-496a-b13c-2d08c2f49954
# ╠═404554d9-a6c6-489a-aa6b-5f329aa2ebc6
# ╠═ea25d742-dc06-4890-a62e-9da67882b2e4
# ╠═6cc9a5a7-537a-4ea9-a8a7-2bbb57af8dc9
# ╠═3e7a4e8a-81e7-4269-b64e-4e45fcc35445
# ╠═23b7e87b-79d6-434a-b746-8235760f9d94
# ╟─529a6d96-0b7d-491a-b1f5-2abf2a3e2f93
# ╟─d26df1f7-7d00-4693-a865-87a407d86733
# ╟─77587b20-55bb-403f-b5de-cacfa2d1ca95
# ╠═2bee4806-c25a-47af-a666-14b35dd58088
# ╟─7576d0c1-fe84-409c-94ea-9b53817e3c5a
# ╟─231f574c-b00c-4841-b763-a8499bafbec9
# ╟─bae8ab7a-486c-4a26-a163-a41a8ceb3874
# ╠═21f8d7b1-5142-4b74-800e-d069bcf41dd4
# ╟─a45183a8-b1de-435c-aefa-8cd8bcf14004
# ╟─d3af2ba3-b947-4f9d-92c9-d94a34050474
# ╠═74b2af62-048a-4f9f-8962-91c8d6674975
# ╠═c7575c78-d291-4bbf-99ad-db9c3a0a8961
# ╠═1c90234a-bec1-4dcd-8a8a-e605e1a21fe9
# ╠═8f821e31-bd3b-4fab-a2d4-4c7e3e80a79b
# ╠═d6ae6ae3-0ccc-4434-9a1b-efb2794b6b15
# ╠═6464c384-2bf2-4482-a275-0c0c17017cca
# ╠═a2133906-a155-4b19-a226-7ef91963e5d9
# ╠═8184c02c-cd4b-4803-88aa-c9bf42da6601
# ╠═6ccd7150-ebb7-432c-a150-125922cfca7c
# ╠═10053f5d-9b17-4d26-a6ac-72c2d4a3b95c
# ╟─09d38d7c-76ca-4be4-9553-fb74e8814edd
# ╠═e20f0b05-2a70-46cb-a057-9f18bd3d5d78
# ╠═a7119b44-707c-4f40-bf99-fb9d6e325013
# ╠═b2d70afa-105f-48c9-9b98-efd2cac9c627
# ╟─ceb96c7c-3690-4eba-9022-cc215a593313
# ╠═f53f27f6-eba1-4635-8a43-57e1ff7df98c
# ╠═e549eea4-c6dc-4c73-bdbb-8a2731ef9905
# ╠═22f0db08-d154-45e7-8019-424e3ca7383d
# ╟─30420db2-60e7-4287-b96e-6c7097cc2c61
# ╠═5f5c9f78-347f-4c89-b91d-00b8ac0ce70d
# ╠═f4f67e1e-d9f8-4904-ba28-a194e8298952
# ╠═b63ab85a-956d-4e45-91ba-928b3a394878
# ╠═f8511f8c-1654-4456-8554-00ad9249239f
# ╠═b54f6c74-4ddf-4fd8-b122-8ffaa60cb8b0
# ╠═e1cc3bfb-69b8-48f1-8b7a-9db79c26d0f8
