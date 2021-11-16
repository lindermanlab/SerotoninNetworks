### A Pluto.jl notebook ###
# v0.16.1

using Markdown
using InteractiveUtils

# ╔═╡ ed5d6df8-088f-11ec-1700-2dd0ceac6c0f
begin
	# Activate the local (project specific environment)
	using Pkg; 
	Pkg.instantiate()
	Pkg.activate("..")
	
	using LowRankModels
	using LinearAlgebra
	using Random
	using StatsPlots
	
	using DataFrames
	using StatsBase, Statistics
	
	using StatsBase: fit
end

# ╔═╡ c64f3de3-8974-4e93-b0b6-0fdd9df2507d
function ingredients(path::String)
	# this is from the Julia source code (evalfile in base/loading.jl)
	# but with the modification that it returns the module instead of the last object
	name = Symbol(basename(path))
	m = Module(name)
	Core.eval(m,
        Expr(:toplevel,
             :(eval(x) = $(Expr(:core, :eval))($name, x)),
             :(include(x) = $(Expr(:top, :include))($name, x)),
             :(include(mapexpr::Function, x) = $(Expr(:top, :include))(mapexpr, $name, x)),
             :(include($path))))
	return m
end

# ╔═╡ 8b0c1bbd-7254-422a-ac8c-2ec163b180c4
sn = ingredients("../src/SerotoninNetworks.jl")

# ╔═╡ bfa2045d-6f87-45c9-8b40-b6df62d0c896
theme(:default, label=nothing, palette=:Paired_12)

# ╔═╡ ddaebf76-d087-4eb3-9591-ef24318b0c28
SALINE = 10

# ╔═╡ 05c29811-4c31-46dc-8b8d-385df6eaf627
md"""
## Load data
"""

# ╔═╡ 6b1d102b-2ba5-4666-81b8-68cf7a147515
drug_labels = sn.get_drug_condition.(sn.MICE_IDS)

# ╔═╡ 430c72f6-9deb-48b2-900c-051c1e9d2f9c
moseq_df, syllable_df = sn.load_moseq_data();

# ╔═╡ 723eeff2-ed49-4c22-a2ae-f480a8665e31
syllable_df

# ╔═╡ b1733b4e-0aec-421f-b9ee-a86f7d899113
syllable_summary = sn.get_syllable_summary(syllable_df);

# ╔═╡ 292c46eb-4224-4bc1-8e7e-57207c52a0f3
num_moseq_states = length(syllable_summary["1"])

# ╔═╡ cd156e48-b2a5-469c-9ef4-d6b05145e3d4
md"""
## (1) Low rank decomposition of syllable usage

1. We will begin by constructing various feature matrices, $X\in\mathbb{R}^{B\times M}$, encoding behavioural information
2. We will factor these matrices using NMF to arrive at the decomposition $X = WH$, where $W \in\mathbb{R}^{B\times K}$ and $H\in\mathbb{R}^{K\times M}$

Interpretation: 
* The maximum entry in the $m$th column of $H$ might be the cluster label for mouse $m$.
* The cluster centroids are given by the columns of $W$
* We might find that the observations are naturally sorted by drug condition
* By looking at the features matrix, $W$, we will be able to identify which original features contribute the most to each cluster centroid (for each row of $W$, identify the index of the highest loading)

Note: we can also do this for voxelized c-fos data
"""

# ╔═╡ 35587187-0646-4d83-a90c-f803cef24bd7
md"""
### Low-rank model choice

Each column of $X$ sums to 1, i.e. is a distribution across MoSeq states.

- We use an L1-penalty on the error---therefore, the error is the total variation distance between the true distribution on states and the predicted distribution.
- We put a simplex constraint (or a nonnegativty constraint, TBD) on $W$---each column must be nonnegative and sum to one. In other words, each column of $W$ must also be a distribution on MoSeq states.
- We put a sparsity penalty on $H$ (alongside the nonnegativity constraint)---not only must $H$ be nonnegative, but it must be sparse. This will encourage the model to approximate each mouse's behavior with fewer components.
"""

# ╔═╡ 1368b97f-08a4-4216-be05-ce8bce58b9f7
function NMF_decomposition(X, K, λ)
	Random.seed!(300821)
	
	# Fit the GLM many times
	glrm_results = []
	for trials in 1:100
		_glrm = GLRM(X, L1Loss(), NonNegConstraint(), NonNegOneReg(λ), K)
		_W, _H, _model_history = fit!(_glrm)
		
		push!(glrm_results, (_glrm, _W, _H, _model_history))
	end
	
	# Extract best fit
	glrm, W, H, model_history = first(sort(glrm_results, by=r->r[4].objective[end]))
	W = W'
	cluster_labels = vec([c_idx[1] for c_idx in argmax(H,dims=1)])
	
	return W,H,cluster_labels
end;

# ╔═╡ b6c67b13-e49a-4402-9488-25342bfe5cab
function fit_NMF(X,K=2)
	B, M = size(X)
	λ = 0.001 * (B*M) / (K*M)
	
	#fit
	W,H,cluster_labels = NMF_decomposition(X, K, λ)
end

# ╔═╡ f111effc-f53e-42cd-8deb-62deaed11051
begin
	#make design matrix
	X = zeros(maximum(syllable_df.syllable) + 1, length(sn.MICE_IDS))
	for (m, ID) in enumerate(sn.MICE_IDS)
		X[:, m] = syllable_summary[lstrip(ID,'0')];
	end
		
	#fit
	K=2
	W,H,cluster_labels = fit_NMF(X,K)
end;

# ╔═╡ 3f3dcb5c-e621-4618-9bd1-06410cf622f3
function scatter_plot_NMF(H, labels, title)
	scatter(H[1, :], H[2, :], c=labels, 
		group=labels, legend=unique(labels)')
	plot!(xticks=nothing, yticks=nothing, size=(300, 300))
	title!(title)
end

# ╔═╡ 829d859f-61d2-41a8-84e4-57154507be64
scatter_plot_NMF(H, drug_labels, "Mice labelled by drug condition")

# ╔═╡ 506de164-2043-46cb-8ec6-6b974b132b4e
"Relative Error: $(norm(W*H - X) / norm(X))"

# ╔═╡ 6b666483-7e33-46f2-a4c9-e0e1eefd2d8b
scatter_plot_NMF(H, cluster_labels, "Mice labelled by inferred cluster")

# ╔═╡ 6c21e7eb-fa90-4a01-beab-c0b76e6d8b64
function violin_plot(H,K,drug_labels)
	Random.seed!(1)
	
	perm = sortperm(drug_labels)
	
	_subplts = []
	for k in 1:K	
		_x = drug_labels
		_y = H[k, :]
		
		pk = violin(_x, _y)
		boxplot!(_x, _y, alpha=0.75)
		dotplot!(_x, _y, c=:Black)	
		plot!(xlabel="drug group", title="factor $k")
		
		push!(_subplts, pk)
	end
		
	plot(_subplts..., layout=(1, K))
end

# ╔═╡ bd2fc957-4fe7-4c7c-b13b-fbd2bcdadf02
violin_plot(H,K,drug_labels)

# ╔═╡ c64eee1b-f639-43fc-809e-13bc7c980821
reverse(sortperm(W[:,1])) #factor 1 uses mostly states 1,2, and 19

# ╔═╡ 2557d534-f710-4106-b2e4-a13f1efd1fbf
reverse(sortperm(W[:,2])) #factor 2 uses mostly states 1,2, and 4

# ╔═╡ 089b9b03-6a85-4313-ad6f-1dfd8a345684
md"""
## Repeating the analysis with a different behavioural feature matrix: 

putative transition matrices
"""

# ╔═╡ 708b9577-ecd1-4fc8-97b4-df75faa80393
function make_transition_matrices(mouse_IDS,num_moseq_states)
	num_moseq_states = 59
	transition_matrices = zeros((length(mouse_IDS)),num_moseq_states,num_moseq_states)
	
	for (i,m) in enumerate(mouse_IDS)
		name = lstrip(m, '0')
		syllable_list = moseq_df[moseq_df.name .== name,"labels (usage sort)"]
		first_idx = findfirst(x -> x>0, syllable_list)
		println(name)
		preceding_syll = syllable_list[first_idx]

		for syll in syllable_list[first_idx:end]
			#global preceding_syll
			if syll > 0
				transition_matrices[i, preceding_syll,syll] += 1
				preceding_syll = syll
			end
		end
	end
	return transition_matrices
end

# ╔═╡ 441cc9c0-bddc-4e5d-afea-334c3d3b2392
transition_matrices = make_transition_matrices(sn.MICE_IDS,num_moseq_states);

# ╔═╡ af9ffb1f-9df5-4205-83ef-a9e678bff83a
heatmap(transition_matrices[3,:,:])

# ╔═╡ 42701150-85f2-4aa0-9c46-4306f7d1cf81
begin
	#make design matrix
	X_tm = reshape(transition_matrices,(length(sn.MICE_IDS),num_moseq_states*num_moseq_states))'

	#fit
	W_tm,H_tm,cluster_labels_tm = fit_NMF(X_tm)
end;

# ╔═╡ f385d3ed-2ef4-4e95-ad9d-39dfedede1b1
size(X_tm)

# ╔═╡ 29d48aad-755b-4a6c-8992-e12061afd797
scatter_plot_NMF(H_tm, drug_labels, "Mice labelled by drug condition")

# ╔═╡ 4645525e-9c81-4aa1-aa0c-72e545971e5b
scatter_plot_NMF(H_tm, cluster_labels_tm, "Mice labelled by inferred cluster")

# ╔═╡ 1fce03b6-5436-49b9-b44e-a5584c86f7cf
violin_plot(H_tm,K_tm,drug_labels)

# ╔═╡ 31f91ba6-3f68-4d79-aba6-d0ed00dbf2ef
reverse(sortperm(W_tm[:,1])) #factor 1 uses mostly states 1,2, and 19

# ╔═╡ 53b762ad-bd46-4c25-b1f9-d3a93b0a444a
reverse(sortperm(W_tm[:,2])) #factor 1 uses mostly states 1,2, and 19

# ╔═╡ e5bc2eec-62b9-4c92-848b-535b5411ce51
md"""
## (2) Behavioral statistics by drug group
"""

# ╔═╡ 80f2e025-f204-403c-a52f-afa1f471598a
md"""
### MoSeq syllable usage
"""

# ╔═╡ 058a80eb-cfa8-4d98-b450-6b14f566259c
B, M = size(X)

# ╔═╡ a464b032-0877-4561-94f5-12baa470f985
M

# ╔═╡ 09b733c5-59c9-4970-a2e5-1421d347aefe
let
	mice_saline = (drug_labels .== SALINE)
	normalization = mean(X[:, mice_saline], dims=2)[:, 1] .+ (1/B)
	normalization = normalization / sum(normalization)
	#normalization = ones(B)
	
	
	plot()
	for m in 1:M
		plot!(1:B, X[:, m] ./ normalization, color=drug_labels[m], lw=1.5, alpha=0.25)
	end
	
	for d in unique(drug_labels)
		mice_d = (drug_labels .== d)
		syll_usage = mean(X[:, mice_d], dims=2)
		plot!(1:B, syll_usage ./ normalization, lw=3, color=d, label="drug  $d")
	end
	
	for k in 1:K
		comp_usage = W[:, k] / sum(W[:, k])
		plot!(comp_usage ./ normalization, lw=3, ls=:dot, label="component $k")
	end
	
	plot!(xlabel="moseq syllable", ylabel="% time (normalized)")
	plot!(bottom_margin=10Plots.pt, size=(600, 250))
end

# ╔═╡ a87095a8-cef3-4be7-83f4-9c36478b339b
features = [
	"area_mm", "height_ave_mm", "length_mm", 
	"velocity_2d_mm", "velocity_3d_mm", "velocity_theta", 
	"width_mm", "dist_to_center_px"
]

# ╔═╡ 7a9320d4-a6a4-4c59-a34f-198d69c2c181
function make_mouse_map()
	brain_map = sn.read_translator()
	mouse_names = unique(moseq_df.SubjectName)
	session_names = unique(moseq_df.SessionName)
	
	mouse_map = Dict()
	
	for mouse_name in 1:length(mouse_names)
        name = "mouse"*string(mouse_name)
        for session in session_names
            # Extract info for this mouse
            mouse_ID,_ = sn.translate_brains(brain_map, session, name)
            mouse_ID = lstrip(mouse_ID, '0')
			
			mouse_map[mouse_ID] = (name, session)
		end
	end
	
	return mouse_map
end

# ╔═╡ 2af7c8c9-4883-4e58-bf29-9c33a4025d09
mouse_map = make_mouse_map()

# ╔═╡ e3d000d9-0774-47f4-a545-7d6f656ef3c8
is_mouse(m, name, session) = (mouse_map[lstrip(m, '0')] == (name, session))

# ╔═╡ 0aee0e3e-93f2-4c70-8c47-dcf97f4b0c3a
sum(is_mouse.(sn.MICE_IDS[4], moseq_df.SubjectName, moseq_df.SessionName))

# ╔═╡ 750c3268-07f3-4899-bd58-f410977c9907
begin
	mouse_dfs = []
	for m in 1:M
		
		is_mouse_m = r -> is_mouse(sn.MICE_IDS[m], r.SubjectName, r.SessionName)
		m_df = dropmissing(filter(is_mouse_m, moseq_df))

		push!(mouse_dfs, m_df)
	end
end

# ╔═╡ a2915ee4-e9a5-4cc5-8cd7-8ef0551a9e89
# Note: there is problem a one line way to do all this using groupby + reduce
begin
	Random.seed!(130)
	
	nbins = 50
	nsamples = 1000
	ϵ = 0.05
	
	#behavior_samples = []
	behavior_hists = []
	behavior_means = []
	behavior_stds = []
	
	for ft in features
		
		ft_min = quantile(dropmissing(moseq_df)[:, ft], ϵ)
		ft_max = quantile(dropmissing(moseq_df)[:, ft], 1-ϵ)
		ft_bins = range(ft_min, ft_max; length=nbins)
		
		ft_data = zeros(nbins-1, M)
		ft_samples = zeros(nsamples, M)
		ft_means = zeros(M)
		ft_stds = zeros(M)

		for m in 1:M
			hist = fit(Histogram, mouse_dfs[m][!, ft], ft_bins).weights
			
			ft_data[:, m] .= hist / sum(hist)
			#ft_samples[:, m] = sample(mouse_dfs[m][!, ft], nsamples)
			ft_means[m] = mean(mouse_dfs[m][!, ft])
			ft_stds[m] = std(mouse_dfs[m][!, ft])
		end
		
		push!(behavior_hists, ft_data)
		push!(behavior_means, ft_means)
		push!(behavior_stds, ft_stds)
		#push!(behavior_samples, ft_samples)
	end
end

# ╔═╡ 356ed059-96b7-4ce9-a841-919bb4309565
minimum(mouse_dfs[1][:, features[1]])

# ╔═╡ 78bb6302-fc52-4087-aa28-62f4be1b93e9
let
	subplts = []
	
	for (ft, ft_name) in enumerate(features)
		pft = plot(behavior_hists[ft], c=drug_labels', title=ft_name, alpha=0.25)
		
		for d in unique(drug_labels)
			drug_sum = mean(behavior_hists[ft][:, drug_labels .== d], dims=2)[:, 1]
			plot!(drug_sum, c=d, lw=3, label=d)
		end
		
		(ft == 1) && plot!(legend=true)
		
		push!(subplts, pft)
	end
	
	plot(subplts...)
end

# ╔═╡ d3cc8c98-34ab-455d-a411-3a7483d8ac5b
let
	Random.seed!(1)
		
	_subplts = []
	for (ft, ft_name) in enumerate(features)
		for stat in [behavior_means, behavior_stds]
			_x = drug_labels
			_y = stat[ft]

			pk = violin(_x, _y)
			boxplot!(_x, _y, alpha=0.75)
			dotplot!(_x, _y, c=:Black)	
			plot!(title="$ft_name")
			plot!(left_margin=40Plots.pt)

			push!(_subplts, pk)
		end
	end
		
	plot(_subplts..., layout=(length(features), 2), size=(600, 2000))
end

# ╔═╡ 575b27f1-ae50-499b-8ece-ee80408747a5
size.(behavior_means)

# ╔═╡ 7d299025-9338-45cd-acec-642f21bf1d9b
md"""
## (3) Effect of light
"""

# ╔═╡ 996a75c2-3cca-435d-9e32-c19a934d6145
function state_distribution(syllable_list, num_states)
	counts = zeros(num_states)
	for i in 1:num_states
		counts[i] = count(x->(x==i), syllable_list)
	end
	counts/sum(counts)
end

# ╔═╡ 1c385945-f9f1-48eb-b93a-96aa536bab99
begin
	
	#for each mouse, get the syllable summary
	syllable_summary_dark0 = zeros(length(sn.MICE_IDS),num_moseq_states+1)
	syllable_summary_light = zeros(length(sn.MICE_IDS),num_moseq_states+1)
	syllable_summary_dark1 = zeros(length(sn.MICE_IDS),num_moseq_states+1)
	
	for (i,m_df) in enumerate(mouse_dfs)
		
		sylls = copy(m_df["labels (usage sort)"])
		
		T1 = 1
		T4 = Integer(floor(length(sylls)/2))
		T2 = Integer(floor(T4/2))
		T3 = Integer(floor(T4*3/4))
		
		replace!(sylls, -5=>num_moseq_states+1)
		syllable_summary_dark0[i,:] = state_distribution(sylls[T1:T2], num_moseq_states+1)
		syllable_summary_light[i,:] = state_distribution(sylls[T2:T3], num_moseq_states+1)
		syllable_summary_dark1[i,:] = state_distribution(sylls[T3:T4], num_moseq_states+1)
	end
end;

# ╔═╡ ce27b194-b608-49a9-abe8-846e01229d3f
begin
	X_dark1 = copy(syllable_summary_dark0[:,1:end-1])'
	X_light = copy(syllable_summary_light[:,1:end-1])'
	X_dark2 = copy(syllable_summary_dark1[:,1:end-1])'
end;

# ╔═╡ 9784e496-65a2-4b77-9a52-d89a3139d492
# do all the fits
begin
	#fit
	W_dark1,H_dark1,cluster_labels_dark1 = fit_NMF(X_dark1)
	W_light,H_light,cluster_labels_light = fit_NMF(X_light)
	W_dark2,H_dark2,cluster_labels_dark2 = fit_NMF(X_dark2)
end;

# ╔═╡ 09cceb0c-dc26-4a7f-9a9a-f39dd7d06123
scatter_plot_NMF(H_dark2, drug_labels, "Mice labelled by drug condition")

# ╔═╡ 51e49f41-bff4-4c9c-9baa-a678cf025108
md"""
## Features

Behaviour features
* Behaviour state usage
* Flattened putative transition matrix for each mouse

C-fos features
* Voxelized c-fos intensities
"""

# ╔═╡ 91e6edc7-3ccf-4e6d-8e2e-dc5ea4dced8c
md"""
## Code
"""

# ╔═╡ 3100a011-d864-4cae-8dce-d4092ae011bc
# begin
# 	xyz = []
# 	for m in sn.MICE_IDS
# 		push!(xyz, sn.load_cfos_data(m))
# 	end
	
# 	M = length(xyz)
	
# 	"Loaded expression data from M = $M mice."
# end

# ╔═╡ bf3c5416-28dd-46f2-8090-562a59a83983
# begin
# 	voxel_size = 100;
# 	counts = []
# 	for coords_m in xyz
# 		push!(counts, sn.voxelize(coords_m, voxel_size))
# 	end
# 	dims = size(first(counts))
# 	V = prod(dims)
# 	N_obs = zeros(M, V)
# 	for m in 1:M
# 		N_obs[m, :] .= reshape(counts[m], :)
# 	end
	
# 	"Binned data"
# end

# ╔═╡ Cell order:
# ╠═c64f3de3-8974-4e93-b0b6-0fdd9df2507d
# ╠═ed5d6df8-088f-11ec-1700-2dd0ceac6c0f
# ╠═8b0c1bbd-7254-422a-ac8c-2ec163b180c4
# ╠═bfa2045d-6f87-45c9-8b40-b6df62d0c896
# ╠═ddaebf76-d087-4eb3-9591-ef24318b0c28
# ╟─05c29811-4c31-46dc-8b8d-385df6eaf627
# ╠═6b1d102b-2ba5-4666-81b8-68cf7a147515
# ╠═430c72f6-9deb-48b2-900c-051c1e9d2f9c
# ╠═723eeff2-ed49-4c22-a2ae-f480a8665e31
# ╠═b1733b4e-0aec-421f-b9ee-a86f7d899113
# ╠═292c46eb-4224-4bc1-8e7e-57207c52a0f3
# ╟─cd156e48-b2a5-469c-9ef4-d6b05145e3d4
# ╟─35587187-0646-4d83-a90c-f803cef24bd7
# ╠═1368b97f-08a4-4216-be05-ce8bce58b9f7
# ╠═b6c67b13-e49a-4402-9488-25342bfe5cab
# ╠═f111effc-f53e-42cd-8deb-62deaed11051
# ╠═3f3dcb5c-e621-4618-9bd1-06410cf622f3
# ╠═829d859f-61d2-41a8-84e4-57154507be64
# ╟─506de164-2043-46cb-8ec6-6b974b132b4e
# ╠═6b666483-7e33-46f2-a4c9-e0e1eefd2d8b
# ╠═6c21e7eb-fa90-4a01-beab-c0b76e6d8b64
# ╠═bd2fc957-4fe7-4c7c-b13b-fbd2bcdadf02
# ╠═c64eee1b-f639-43fc-809e-13bc7c980821
# ╠═2557d534-f710-4106-b2e4-a13f1efd1fbf
# ╟─089b9b03-6a85-4313-ad6f-1dfd8a345684
# ╠═708b9577-ecd1-4fc8-97b4-df75faa80393
# ╠═441cc9c0-bddc-4e5d-afea-334c3d3b2392
# ╠═af9ffb1f-9df5-4205-83ef-a9e678bff83a
# ╠═f385d3ed-2ef4-4e95-ad9d-39dfedede1b1
# ╠═42701150-85f2-4aa0-9c46-4306f7d1cf81
# ╠═29d48aad-755b-4a6c-8992-e12061afd797
# ╠═4645525e-9c81-4aa1-aa0c-72e545971e5b
# ╠═1fce03b6-5436-49b9-b44e-a5584c86f7cf
# ╠═31f91ba6-3f68-4d79-aba6-d0ed00dbf2ef
# ╠═53b762ad-bd46-4c25-b1f9-d3a93b0a444a
# ╟─6b666483-7e33-46f2-a4c9-e0e1eefd2d8b
# ╟─277b4f19-3928-4ec2-8b28-8d481f6e2bcc
# ╠═e5bc2eec-62b9-4c92-848b-535b5411ce51
# ╟─80f2e025-f204-403c-a52f-afa1f471598a
# ╠═058a80eb-cfa8-4d98-b450-6b14f566259c
# ╠═a464b032-0877-4561-94f5-12baa470f985
# ╠═09b733c5-59c9-4970-a2e5-1421d347aefe
# ╠═a87095a8-cef3-4be7-83f4-9c36478b339b
# ╠═7a9320d4-a6a4-4c59-a34f-198d69c2c181
# ╠═2af7c8c9-4883-4e58-bf29-9c33a4025d09
# ╠═e3d000d9-0774-47f4-a545-7d6f656ef3c8
# ╠═0aee0e3e-93f2-4c70-8c47-dcf97f4b0c3a
# ╠═750c3268-07f3-4899-bd58-f410977c9907
# ╠═a2915ee4-e9a5-4cc5-8cd7-8ef0551a9e89
# ╠═356ed059-96b7-4ce9-a841-919bb4309565
# ╠═78bb6302-fc52-4087-aa28-62f4be1b93e9
# ╠═d3cc8c98-34ab-455d-a411-3a7483d8ac5b
# ╠═575b27f1-ae50-499b-8ece-ee80408747a5
# ╟─7d299025-9338-45cd-acec-642f21bf1d9b
# ╠═996a75c2-3cca-435d-9e32-c19a934d6145
# ╠═1c385945-f9f1-48eb-b93a-96aa536bab99
# ╠═ce27b194-b608-49a9-abe8-846e01229d3f
# ╠═9784e496-65a2-4b77-9a52-d89a3139d492
# ╠═09cceb0c-dc26-4a7f-9a9a-f39dd7d06123
# ╟─51e49f41-bff4-4c9c-9baa-a678cf025108
# ╟─91e6edc7-3ccf-4e6d-8e2e-dc5ea4dced8c
# ╠═3100a011-d864-4cae-8dce-d4092ae011bc
# ╠═bf3c5416-28dd-46f2-8090-562a59a83983
