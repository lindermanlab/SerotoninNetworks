### A Pluto.jl notebook ###
# v0.16.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    quote
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : missing
        el
    end
end

# ╔═╡ df6c8435-f7b6-4b1c-b745-2188c3aa2654
using DataFrames, CSV, Parquet

# ╔═╡ 69abc932-c7b3-4149-8e1b-d377c118e9ac
using NPZ

# ╔═╡ 225454de-b8ee-456e-b6bb-10825ebe26a7
using LinearAlgebra

# ╔═╡ 0d3695b3-750b-42e5-9300-00b19bea3680
begin
	using Clustering
	using Random
	using Plots
	using Distributions
	using NRRD, FileIO
	using PlutoUI
	
	using LinearAlgebra: I
	
	RNG = k -> MersenneTwister(k)
end

# ╔═╡ d6aba287-2a37-4d41-94c4-2f7dfe9e8582
md"""
## Load data
"""

# ╔═╡ 5cec70c4-e412-45ae-9f5f-c79a11aee8b0
md"""
### c-Fos expression data
"""

# ╔═╡ 3ee26424-778a-422d-8fd2-ecd7b1f05e90
md"""
### Drug condition data
"""

# ╔═╡ 5d335b70-c076-4ddb-a8fc-697e836e2005
md"""
### Behavioral syllable data
"""

# ╔═╡ cc38698c-f164-4594-8248-eedaabe1711f
modelpath = "../data/behaviour/model.npz"

# ╔═╡ 5f5f7887-3433-4794-908b-25493cce476e
moseq_model = NPZ.npzread(modelpath);

# ╔═╡ 8000a2de-6dca-44e2-8786-76ba4a0f7d24
function make_behavioral_data(T_full, K, features, num_trials=100)
	kmeans_result = kmeans(features, K)
	for _ in 1:num_trials
		r = kmeans(features, K)
		if r.totalcost < kmeans_result.totalcost
			kmeans_result = r
		end
	end
	
	ω = kmeans_result.assignments	
	
	M = size(T_full, 2)
	T_reduced = zeros(K, M)
	for (k, m) in Iterators.product(1:K, 1:M)
		T_reduced[k, m] = sum(T_full[ω .== k, m])
	end
	
	return T_reduced, kmeans_result
end

# ╔═╡ 8f0bc060-ca31-42ee-adfb-879290c5e17b
K = 6

# ╔═╡ fc16c6bc-14da-449b-913e-2dff6cc366d1
md"""
### Bin data into voxels
"""

# ╔═╡ 7a5a4a75-d6f6-4cf3-87bd-c6eed32bde4c
voxel_size = 100;

# ╔═╡ fc96e3f0-32f3-4fcc-8dde-badec319ec85
md"""
## Voxel Model 1

**Data.** In this model, we observe the behavior, drug condition, and associated c-Fos expression of $M$ mice. 
Specifically, mouse $m$ is observed under drug condition $d_m \in \{1, \ldots, D\}$. 
During the experiment, the mice exhibit $K$ different behavioral syllables, and we observe the total time $T_{mk}$ mouse $m$ spends in syllable $k$.
Finally, we observe $N_{mv} \in \mathbb{N}$ 'c-Fos expression events' in voxel $v \in \{1, \ldots, V\}$ of mouse $m$.

**Model.**
We posit that the number of observations $N_{mv}$ is a function of the mouse's drug condition and the cumulative time it spends in each behavioral syllable.

- Each syllable $k$ is associated with regulation pattern $a_k \sim \mathcal{N}(0, Q)$, where $Q \in \mathbb{R}^{V \times V}$ is a spatial regularizer on voxels.

- Similarly, each drug $d$ is associated with regulation pattern $w_k \sim \mathcal{N}(0, Q)$.

- Given the regulation patterns, we expect mouse $m$ to exhibit $\lambda_{mv} = \exp\left( w_{d_m, v} + \sum_{k} T_{mk} a_{kv} \right)$ c-Fos expression events in voxel $v$.

- Finally, we observe $N_{mv} \sim \mathbf{Poisson}(\alpha_v \lambda_{mv})$ c-Fos expression events in voxel $v$ of mouse $m$, where $\alpha_v$ is a scaling factor.

"""

# ╔═╡ d5ad458e-d887-4d0c-a35a-afd1942dd957
md"""
### Construct spatially smooth prior
"""

# ╔═╡ 7528c6c2-0e74-43b9-80a8-65202853e687
ℓ = 1

# ╔═╡ cd457d3d-b39f-4098-a3c8-ca9e7ceb466d
σ2 = 1e6

# ╔═╡ 2d8c6f27-074d-4b4e-8659-eadf2fd871a0
kernel(δ) = σ2 * exp(-δ^2 / (2*ℓ^2))

# ╔═╡ c112ac6e-9a59-4179-8740-d901368e28ff
function fast_eigmax(A; num_iter=100)
	v = randn(size(A, 1))
	v ./= norm(v)
	
	v_new = copy(v)  # For minimal memory footprint
	
	for iter in 1:num_iter
		# v = A * v
		# v ./= norm(v)
		mul!(v_new, A, v)
		v .= v_new
		v ./= norm(v)
	end
	
	return norm(A*v)
end

# ╔═╡ a6abe542-892a-4cfd-8524-86027be9698c
function covariance_matrix(V, dims, ℓ, σ2, kernel)
	Q = zeros(V, V)
	inds = CartesianIndices(dims)
	
	@inbounds for (i1, i2) in Iterators.product(1:V, 1:V)
		dist = norm(Tuple(inds[i1] - inds[i2]))
		Q[i1, i2] = kernel(dist)
	end
	
	return Q
end

# ╔═╡ ae8342ba-22d3-4497-a57e-7690dc25c105
md"""
### Inference
"""

# ╔═╡ 6278bd04-7961-4c55-bfbd-2a0ed6ca0ead
num_train = 8

# ╔═╡ 5ba23aaf-67ea-4245-a804-754384c80751
K_model = 6

# ╔═╡ baf91f83-9ecf-4804-ae18-d64da672d299
K_sweep = 1:10

# ╔═╡ db42113d-3a57-4a6a-88dd-8a6bae6ba3bf
seeds = 1:1

# ╔═╡ 21d3ea3c-1b42-459a-a36d-0fa930a82438
@bind K_analyze Slider(K_sweep)

# ╔═╡ 94674e8e-935b-49c4-a1fb-774ccc575d24
K_analyze

# ╔═╡ bd7717d5-4d86-47c7-b9d2-d62bfb8daa01
md"""
## Analyze results
"""

# ╔═╡ 02532269-0bf3-4abf-9802-013329137a26
n_layout = 2

# ╔═╡ 1b5be090-af08-4fea-ac08-4c63b321fb25
@bind k_start Slider(1:K-n_layout+1)

# ╔═╡ f38c7447-3ef6-4b1f-b07b-19b08f2837eb
theme(:default, titlefont=(:Times, 8), guidefont=(:Times, 8), tickfont=(:Times, 8))

# ╔═╡ 88536d53-d6ec-4777-aa86-3caf15b4dcf6
md"""
## Load atlas and compare
"""

# ╔═╡ 898c14c7-1986-4ba2-9f1a-e1392d4c35bc
atlas_scale = voxel_size / 10;

# ╔═╡ b32825ac-6e3d-4308-8914-4a6ea8669ad1
md"""
## Appendix
"""

# ╔═╡ da5b6f22-6aa1-4f80-8071-2ed38d542ff8
md"""
### Models
"""

# ╔═╡ f6b3c7e3-8ee0-4c93-9260-e19ca5a41a83
md"""
### Inference

We'll fit the model using MAP estimation, i.e. we'll solve the optimization problem,

$\max_{a, w}\quad \log p(a, w \mid N) \propto \log p(N \mid a, w) + \log p(a, w).$

The first term is given by,

$\log p(N \mid a, w) = \sum_{m, v} N_{mv} \log( \alpha_v \lambda_{mv}) - \alpha_v \lambda_{mv} - \log(N_{mv}!).$

The first occurence of $\alpha_m$ and third term ($\log N_{mv}!$) are constant and can be dropped from the optimization problem. This then simplifies to,

$\log p(N \mid a, w) = \sum_{m, v} \left[ N_{mv} (w_{d_m, v} + T_m^\top a_v ) - \alpha_v \exp(w_{d_m, v} + T_m^\top a_v) \right].$

Note that this problem is separable across all $V$ voxels. The second term is,

$\log p(a, w) \propto -\frac{1}{2} \sum_k a_k^\top Q^{-1} a_k - \frac{1}{2} \sum_d w_d^\top Q^{-1} w_d.$

This problem is concave, and can be solved efficiently using convex optimization.
"""

# ╔═╡ 41a2a856-ca4d-474c-82bb-f731f52bda09
md"""
### Imports and utilities
"""

# ╔═╡ 5a6a1ff6-b73a-4c3a-95e9-fc3eef3750b4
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
end;

# ╔═╡ 22083ca4-e7ed-11eb-1011-dd7e7368840e
begin
	sn = ingredients("../src/SerotoninNetworks.jl")
end;

# ╔═╡ 56d1f714-770b-427d-b1fc-ed2ef317d038
begin
	xyz = []
	for m in sn.MICE_IDS
		push!(xyz, sn.load_cfos_data(m))
	end
	
	M = length(xyz)
	
	"Loaded expression data from M = $M mice."
end

# ╔═╡ 6f82603d-4cec-4f6a-a3c7-076a3b03afba
"Example coordindate: $(first(zip(xyz[1]...)))"

# ╔═╡ 5f5940a2-f327-4989-9169-b23e8ec3a8d7
@bind test_brain Slider(1:M)

# ╔═╡ 5852233f-58b3-469b-8f94-8c17edf030a0
"test_brain = $test_brain"

# ╔═╡ 4d7fac78-0288-4616-94e6-7237ff3b00e3
drugs = sn.get_drug_condition.(sn.MICE_IDS)

# ╔═╡ 4c7ca773-3b76-4f91-a563-9923f62697ca
D = maximum(drugs)

# ╔═╡ da0ce1a5-090c-40d6-8f93-b8947de8e5fd
begin
	moseq_df, syllable_df = sn.load_moseq_data()
	syllable_summary = sn.process_moseq_data(syllable_df)
	
	K_full = maximum(syllable_df.syllable) + 1
	
	T_full = zeros(K_full, length(sn.MICE_IDS))
	for (m,ID) in enumerate(sn.MICE_IDS)
		T_full[:, m] = syllable_summary[lstrip(ID,'0')];
	end
end

# ╔═╡ 44dae5a4-4da2-46bd-88ff-ae2ca00a96d0
begin
	syllable_map = []
	for syl in 0:(K_full-1)
		ind = findfirst(x -> x == syl, moseq_df[:, "labels (usage sort)"])
		push!(syllable_map, moseq_df[ind, "labels (original)"])
	end
end

# ╔═╡ 7e72c8c4-6b96-41b3-a1ba-320d8444f625
ar_matrices = moseq_model["Q"][syllable_map .+ 1, :, :];

# ╔═╡ 6dc6d85d-e176-4133-9c5e-2664c1b03f03
syllable_features = Matrix(hcat([reshape(ar_matrices[k, :, :], :) for k in 1:K_full]...));

# ╔═╡ 7cf5342d-ad82-46ab-acba-fcf7e399c042
let
	Random.seed!(1)
	A = syllable_features
	d, n = size(A)
	_K = K
	
	# De-mean
	col_means = mean(A, dims=2)[:, 1]
	Ā = A .- col_means 
	
	# Compute PCs
	u, s, v = svd(Ā)
	
	# Run k-means
	kmeans_result = kmeans(A, _K, init=:kmpp)
	for _ in 1:100
		r = kmeans(A, _K, init=:kmpp)
		if r.totalcost < kmeans_result.totalcost
			kmeans_result = r
		end
	end
	
	centroids = (kmeans_result.centers .- col_means)' * u[:, 1:2] * diagm(1 ./ s[1:2])
	labels = kmeans_result.assignments
	
	plt_data = scatter(
		v[:, 1], v[:, 2], 
		label=false, c=labels,
		title="cost=$(kmeans_result.totalcost)"
	)
	scatter!(centroids[:, 1], centroids[:, 2], 
		c=1:K, ms=10, shape=:star5, label=false,
		#xlim=(-0.1, 0.1), ylim=(-0.1, 0.1),
	)
	plt_spectra = plot([0; cumsum(s)] / sum(s), label=false, lw=4, marker=:Circle, 
		xlabel="num principal components", ylabel="variance explained",
	)
	plt_weights = bar(1:_K, sort([sum(labels .== k) for k in 1:_K]), label=false,
		title="cluster weights")
	
	l = @layout [
		a{0.5h};
		[b{0.5w} c]
	]
	plot(plt_data, plt_spectra, plt_weights, layout=l)
	
	#sort(kmeans_result.wcounts)
	#plot!(plt_data, size=(400, 400))
end

# ╔═╡ 17bb3a7b-ace8-49ee-af2e-b66ed5c904fe
let
	K_max = 10
	costs = [make_behavioral_data(T_full, k, syllable_features)[2].totalcost for k in 1:K_max]
	
	plot(1:K_max, costs, label=nothing, lw=4)
	plot!(size=(600, 200), ylabel="clustering error", xlabel="number of clusters")
	plot!(bottom_margin=10Plots.pt)
end

# ╔═╡ 1b886a75-4a9b-452c-a9bc-a9f6e1e0d875
let
	#Random.seed!(1)
	_T, kmr = make_behavioral_data(T_full, K, syllable_features)
	ordering = sort(1:K, by=k -> sum(_T[k, :]), rev=true)
	
	group = m -> findfirst(x -> x==drugs[m], unique(drugs))
	groups = group.(1:M)

	plot()
	for m in 1:M
		plot!(_T[ordering, m], lw=2, alpha=0.5, 
			c=groups[m], label=nothing
		)
	end
	
	for gr in unique(groups)
		plot!(
			sum(_T[ordering, groups .== gr], dims=2)[:, 1] / sum(groups .== gr),
			label=nothing,
			lw=4, color=gr,
		)
	end
	
	plot!(title="loss = $(kmr.totalcost)", size=(600, 300))
end

# ╔═╡ adefe3ea-955f-4518-8925-2a6e223f530a
begin
	counts = []
	for coords_m in xyz
		push!(counts, sn.voxelize(coords_m, voxel_size))
	end
end

# ╔═╡ a43b75d7-d3af-48c5-9250-ee3dd41cd12d
dims = size(first(counts))

# ╔═╡ 6a8d91b7-2ff0-4b51-bbad-49d2b15c3cb3
V = prod(dims)

# ╔═╡ 1a9da938-90a4-43e8-b00b-4672fa1c57c2
Q = covariance_matrix(V, dims, ℓ, σ2, kernel);

# ╔═╡ a9852f8e-004a-4b31-82a4-fd30922f7f40
invQ = inv(Q);

# ╔═╡ 1adce155-91b3-49e3-930f-3d061a4dc450
λmin_Σ = 1/fast_eigmax(invQ)

# ╔═╡ ad5a9ebb-aa23-4915-a289-13187a89eeb9
λmax_Σ = fast_eigmax(Q)

# ╔═╡ b3921883-16db-43d1-bf16-0813fdec4e0c
ρ_Σ = λmax_Σ / λmin_Σ

# ╔═╡ 0f051b14-aca7-4095-be2d-7e4869fd7e89
@bind zmin Slider(1:dims[3])

# ╔═╡ 0b7be81d-ed5e-4867-a3ec-d0e58164371f
zslice = zmin:zmin;

# ╔═╡ 51bf727d-6876-4b63-8d43-fb7c25d9895f
heatmap(
	sum(reshape(Q[:, 100], dims...)[:, :, zslice], dims=3)[:, :, 1]', 
	yflip=true, size=(300, 300), aspect_ratio=1, frame=:none, colorbar=false
)

# ╔═╡ ee432e1e-427e-47f7-b399-577d12afd1bc
"z = $zmin"

# ╔═╡ 8efbc23a-f6eb-4653-b5e2-e800c44c6dcb
begin
	N_obs = zeros(M, V)
	for m in 1:M
		N_obs[m, :] .= reshape(counts[m], :)
	end
end;

# ╔═╡ d78f2bc8-6625-403b-b94a-ac57e2d7ab7d
mean(N_obs[1, :])

# ╔═╡ 931f455e-8bac-4261-b5df-ada1c0e22f63
sn.CFOS_DIMS

# ╔═╡ d4a826e0-4e53-4474-bf28-5a2504b1c9cb
plt1 = heatmap(
	sum(counts[test_brain][:, :, zslice], dims=3)[:, :, 1]', 
	title="brain $(sn.MICE_IDS[test_brain]), z = $zmin"
)

# ╔═╡ 14172616-28b8-4be6-83e7-e193104ec91b
function fit_model(
	N_obs, drugs, T_full, syllable_features, K, num_train; 
	seed=1, η=5.0, num_iter=30,
)
	seed !== nothing && Random.seed!(seed)
	
	# Make behavioral data
	T, kmr = make_behavioral_data(T_full, K, syllable_features)
	
	# Split into train and test sets
	data_inds = 1:M  #shuffle(1:M)
	train_set = data_inds[1:num_train]
	test_set = data_inds[(num_train+1):M]
	
	N_train, d_train, T_train = N_obs[train_set, :], drugs[train_set], T[:, train_set]
	N_test, d_test, T_test = N_obs[test_set, :], drugs[test_set], T[:, test_set]
	
	α = [sum(N_train[d_train .== 10, v]) + 1 for v in 1:V] / sum(d_train .== 10)
	
	# Set up training loop
	train_obj = (a, w) -> 
		sn.logprob(a, w, N_train, d_train, T_train, invQ, α)
	test_obj = (a, w) -> 
		sn.loglike(a, w, N_test, d_test, T_test, α)
	grad = (da, dw, a, w) -> 
		sn.∇logprob!(da, dw, a, w, N_train, d_train, T_train, invQ, α)
	
	# Initialize model
	model = sn.VoxelModel(Q, K, D);
	model.a .= 0
	model.w .= 0
	
	# Train
	train_hist, test_hist = sn.train!(
		model, train_obj, test_obj, grad, 
		η=η, num_iter=num_iter
	)
	
	data=(
		N_train=N_train, d_train=d_train, T_train=T_train,
		N_test=N_test, d_test=d_test, T_test=T_test, α=α, T=T,
		kmr=kmr,
	)
	
	return (model=model, train_hist=train_hist, test_hist=test_hist, data=data)
end

# ╔═╡ 35ab93f7-e79a-4092-b139-fa1088351ef2
model, train_hist, test_hist, data = 
	fit_model(N_obs, drugs, T_full, syllable_features, K_model, num_train, η=2.0, seed=1);

# ╔═╡ a528bdbb-cce2-4293-a018-2906688f6f1e
[findall(i -> data.kmr.assignments[i] == k, 1:K_full) for k in 1:K_model]

# ╔═╡ 36c57ed0-41e6-438a-8650-0fea071393f5
begin
	plt_ll1 = plot(train_hist, lw=4, ylabel="train", label=nothing)
	plt_ll2 = plot(test_hist, lw=4, ylabel="test", label=nothing)
	plot(plt_ll1, plt_ll2, layout=(2, 1), size=(600, 200), leftmargin=8Plots.pt)
end

# ╔═╡ 47752068-fb32-4371-997f-a1b0293bca89
begin
	results = Matrix{Any}(undef, length(seeds), length(K_sweep))
	for (sd, num_syll) in Iterators.product(seeds, K_sweep)
		println("Fitting model with K=$num_syll")
		
		@time r = fit_model(N_obs, drugs, T_full, syllable_features, num_syll, num_train, η=1.0, seed=sd)
		
		results[sd, num_syll] = r
	end
end

# ╔═╡ 06df7075-0646-41a2-9e64-4b892abbb01f
plot([r.test_hist for r in results[:, K_analyze]], size=(600, 200), label=nothing, lw=3)

# ╔═╡ 6eb672d3-24c3-4475-9555-6739adc2377e
[r[3][end] for r in results]

# ╔═╡ e04f49a7-3224-4098-9414-6ec923d7f6bf
plot(
	K_sweep, [r[3][end] for r in results]', 
	size=(600, 200), label=nothing, lw=3, c=:Blue,
	xlabel="number of cluster", ylabel="predictive log-like",
	bottom_margin=10Plots.pt
)

# ╔═╡ c5975c6f-96a4-4d72-8c2d-47ac8277cebc
N_sample = sn.sample(model, drugs, data.T, data.α);

# ╔═╡ 352e6f3c-59d4-412d-b0bf-97fc220413c4
begin
	plt1a = plot(plt1, xticks=nothing, yticks=nothing, colorbar=false, aspect_ratio=1, frame=:none)
	plt2 = heatmap(
		sum(reshape(N_sample[test_brain, :], dims...)[:, :, zslice], dims=3)[:, :, 1]', 
		title="sample from posterior", colorbar=false, xticks=nothing, yticks=nothing,
		aspect_ratio=1, frame=:none
	)
	plot(plt1a, plt2, layout=(1, 2), size=(650, 350))
end

# ╔═╡ 2afcd1a3-a297-456e-b08d-85c11f6f78ef
atlas = sn.get_atlas(10);

# ╔═╡ d79914c5-6616-4845-9032-8893303bb435
atlas_ids = unique(atlas)

# ╔═╡ c97a59ed-b756-4aff-804d-1536945a84c9
atlas_labels = Dict(i => ind for (ind, i) in enumerate(atlas_ids))

# ╔═╡ 222be3ad-98d6-4a8c-a24a-fdc0f52f644c
labeled_atlas = map(x -> atlas_labels[x], atlas);

# ╔═╡ b5496828-387f-46d3-b3fb-b75ccaf12646
plt_atlas = heatmap(
	sum(labeled_atlas[:, :, Int.(atlas_scale*zslice)], dims=3)[:, :, 1]', 
	colorbar=false, aspect_ratio=1, frame=:none, title="atlas");

# ╔═╡ fa8753a6-0b74-4597-986d-44785a0f84ad
# Plot behavior intensities
begin
	cmax_a = maximum(model.a)
	subplts_a = []
	for selected_syllable in 1:K_model
		push!(subplts_a, heatmap(
			sum(reshape(model.a[selected_syllable, :], dims...)[:, :, zslice], dims=3)[:, :, 1]', 
			title="k = $selected_syllable", clim=(-cmax_a, cmax_a),
			frame=:none, #aspect_ratio=,
			c=:bluesreds
		))
	end
	
	subplts_a = subplts_a[k_start:k_start+n_layout-1]
	push!(subplts_a, plt_atlas)
	
	plot(subplts_a..., layout=(1, n_layout+1), size=(900, 300), colorbar=false)
end

# ╔═╡ fe1e19d7-7481-44eb-b37e-60a2e20dfc70
# Plot behavior intensities
begin
	cmax_w = maximum(model.w)
	subplts = []
	for di in sort(unique(drugs))
		push!(subplts, heatmap(
			sum(reshape(model.w[di, :], dims...)[:, :, zslice], dims=3)[:, :, 1]', 
			title="d = $di", clim=(-cmax_w, cmax_w),
			frame=:none, aspect_ratio=1,
			titlefont=(:Times, 16),
			c=:bluesreds,
			colorbar=false
		))
	end
		
	push!(subplts, plt_atlas)
	
	plot(subplts..., layout=(1, 3), size=(900, 300))#, colorbar=true)
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CSV = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
Clustering = "aaaa29a8-35af-508c-8bc3-b662a17a0fe5"
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
NPZ = "15e1cf62-19b3-5cfa-8e77-841668bca605"
NRRD = "9bb6cfbd-7763-5393-b1b5-1c8e09872146"
Parquet = "626c502c-15b0-58ad-a749-f091afb673ae"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[compat]
CSV = "~0.8.5"
Clustering = "~0.14.2"
DataFrames = "~1.2.2"
Distributions = "~0.25.11"
FileIO = "~1.10.1"
NPZ = "~0.4.1"
NRRD = "~0.6.2"
Parquet = "~0.8.3"
Plots = "~1.19.4"
PlutoUI = "~0.7.9"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

[[AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "485ee0867925449198280d4af84bdb46a2a404d0"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.0.1"

[[Adapt]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "84918055d15b3114ede17ac6a7182f68870c16f7"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "3.3.1"

[[ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"

[[ArrayInterface]]
deps = ["IfElse", "LinearAlgebra", "Requires", "SparseArrays", "Static"]
git-tree-sha1 = "655d9e28a75f88eea3fb81a12f62da9bade89fb5"
uuid = "4fba245c-0d91-5ea0-9b3e-6abc04ee57a9"
version = "3.1.19"

[[Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"

[[AxisArrays]]
deps = ["Dates", "IntervalSets", "IterTools", "RangeArrays"]
git-tree-sha1 = "d127d5e4d86c7680b20c35d40b503c74b9a39b5e"
uuid = "39de3d68-74b9-583c-8d2d-e117c070f3a9"
version = "0.4.4"

[[Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"

[[BinaryProvider]]
deps = ["Libdl", "Logging", "SHA"]
git-tree-sha1 = "ecdec412a9abc8db54c0efc5548c64dfce072058"
uuid = "b99e7846-7c00-51b0-8f62-c81ae34c0232"
version = "0.5.10"

[[Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "c3598e525718abcc440f69cc6d5f60dda0a1b61e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.6+5"

[[CSV]]
deps = ["Dates", "Mmap", "Parsers", "PooledArrays", "SentinelArrays", "Tables", "Unicode"]
git-tree-sha1 = "b83aa3f513be680454437a0eee21001607e5d983"
uuid = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
version = "0.8.5"

[[Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "LZO_jll", "Libdl", "Pixman_jll", "Pkg", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "e2f47f6d8337369411569fd45ae5753ca10394c6"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.16.0+6"

[[Calculus]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "f641eb0a4f00c343bbc32346e1217b86f3ce9dad"
uuid = "49dc2e85-a5d0-5ad3-a950-438e2897f1b9"
version = "0.5.1"

[[CategoricalArrays]]
deps = ["DataAPI", "Future", "JSON", "Missings", "Printf", "RecipesBase", "Statistics", "StructTypes", "Unicode"]
git-tree-sha1 = "1562002780515d2573a4fb0c3715e4e57481075e"
uuid = "324d7699-5711-5eae-9e2f-1d82baa6b597"
version = "0.10.0"

[[ChainRulesCore]]
deps = ["Compat", "LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "f53ca8d41e4753c41cdafa6ec5f7ce914b34be54"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "0.10.13"

[[Clustering]]
deps = ["Distances", "LinearAlgebra", "NearestNeighbors", "Printf", "SparseArrays", "Statistics", "StatsBase"]
git-tree-sha1 = "75479b7df4167267d75294d14b58244695beb2ac"
uuid = "aaaa29a8-35af-508c-8bc3-b662a17a0fe5"
version = "0.14.2"

[[CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "ded953804d019afa9a3f98981d99b33e3db7b6da"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.0"

[[CodecZstd]]
deps = ["TranscodingStreams", "Zstd_jll"]
git-tree-sha1 = "d19cd9ae79ef31774151637492291d75194fc5fa"
uuid = "6b39b394-51ab-5f42-8807-6242bab2b4c2"
version = "0.7.0"

[[ColorSchemes]]
deps = ["ColorTypes", "Colors", "FixedPointNumbers", "Random", "StaticArrays"]
git-tree-sha1 = "ed268efe58512df8c7e224d2e170afd76dd6a417"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.13.0"

[[ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "32a2b8af383f11cbb65803883837a149d10dfe8a"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.10.12"

[[ColorVectorSpace]]
deps = ["ColorTypes", "Colors", "FixedPointNumbers", "LinearAlgebra", "SpecialFunctions", "Statistics", "StatsBase"]
git-tree-sha1 = "4d17724e99f357bfd32afa0a9e2dda2af31a9aea"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.8.7"

[[Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "417b0ed7b8b838aa6ca0a87aadf1bb9eb111ce40"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.12.8"

[[Compat]]
deps = ["Base64", "Dates", "DelimitedFiles", "Distributed", "InteractiveUtils", "LibGit2", "Libdl", "LinearAlgebra", "Markdown", "Mmap", "Pkg", "Printf", "REPL", "Random", "SHA", "Serialization", "SharedArrays", "Sockets", "SparseArrays", "Statistics", "Test", "UUIDs", "Unicode"]
git-tree-sha1 = "344f143fa0ec67e47917848795ab19c6a455f32c"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "3.32.0"

[[CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"

[[ConstructionBase]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "f74e9d5388b8620b4cee35d4c5a618dd4dc547f4"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.3.0"

[[Contour]]
deps = ["StaticArrays"]
git-tree-sha1 = "9f02045d934dc030edad45944ea80dbd1f0ebea7"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.5.7"

[[Crayons]]
git-tree-sha1 = "3f71217b538d7aaee0b69ab47d9b7724ca8afa0d"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.0.4"

[[DataAPI]]
git-tree-sha1 = "ee400abb2298bd13bfc3df1c412ed228061a2385"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.7.0"

[[DataFrames]]
deps = ["Compat", "DataAPI", "Future", "InvertedIndices", "IteratorInterfaceExtensions", "LinearAlgebra", "Markdown", "Missings", "PooledArrays", "PrettyTables", "Printf", "REPL", "Reexport", "SortingAlgorithms", "Statistics", "TableTraits", "Tables", "Unicode"]
git-tree-sha1 = "d785f42445b63fc86caa08bb9a9351008be9b765"
uuid = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
version = "1.2.2"

[[DataStructures]]
deps = ["Compat", "InteractiveUtils", "OrderedCollections"]
git-tree-sha1 = "4437b64df1e0adccc3e5d1adbc3ac741095e4677"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.18.9"

[[DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"

[[Decimals]]
git-tree-sha1 = "e98abef36d02a0ec385d68cd7dadbce9b28cbd88"
uuid = "abce61dc-4473-55a0-ba07-351d65e31d42"
version = "0.4.1"

[[DelimitedFiles]]
deps = ["Mmap"]
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"

[[Distances]]
deps = ["LinearAlgebra", "Statistics", "StatsAPI"]
git-tree-sha1 = "abe4ad222b26af3337262b8afb28fab8d215e9f8"
uuid = "b4f34e82-e78d-54a5-968a-f98e89d6e8f7"
version = "0.10.3"

[[Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"

[[Distributions]]
deps = ["FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "SparseArrays", "SpecialFunctions", "Statistics", "StatsBase", "StatsFuns"]
git-tree-sha1 = "3889f646423ce91dd1055a76317e9a1d3a23fff1"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.11"

[[DocStringExtensions]]
deps = ["LibGit2"]
git-tree-sha1 = "a32185f5428d3986f47c2ab78b1f216d5e6cc96f"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.8.5"

[[Downloads]]
deps = ["ArgTools", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"

[[DualNumbers]]
deps = ["Calculus", "NaNMath", "SpecialFunctions"]
git-tree-sha1 = "fe385ec95ac5533650fb9b1ba7869e9bc28cdd0a"
uuid = "fa6b7ba4-c1ee-5f82-b5fc-ecf0adba8f74"
version = "0.6.5"

[[EarCut_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "92d8f9f208637e8d2d28c664051a00569c01493d"
uuid = "5ae413db-bbd1-5e63-b57d-d24a61df00f5"
version = "2.1.5+1"

[[EllipsisNotation]]
deps = ["ArrayInterface"]
git-tree-sha1 = "8041575f021cba5a099a456b4163c9a08b566a02"
uuid = "da5c29d0-fa7d-589e-88eb-ea29b0a81949"
version = "1.1.0"

[[Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "b3bfd02e98aedfa5cf885665493c5598c350cd2f"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.2.10+0"

[[FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "b57e3acbe22f8484b4b5ff66a7499717fe1a9cc8"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.1"

[[FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "LibVPX_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "Pkg", "Zlib_jll", "libass_jll", "libfdk_aac_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "3cc57ad0a213808473eafef4845a74766242e05f"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "4.3.1+4"

[[FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "256d8e6188f3f1ebfa1a5d17e072a0efafa8c5bf"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.10.1"

[[FillArrays]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "Statistics"]
git-tree-sha1 = "8c8eac2af06ce35973c3eadb4ab3243076a408e7"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "0.12.1"

[[FixedPointNumbers]]
deps = ["Statistics"]
git-tree-sha1 = "335bfdceacc84c5cdf16aadc768aa5ddfc5383cc"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.4"

[[Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "35895cf184ceaab11fd778b4590144034a167a2f"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.13.1+14"

[[Formatting]]
deps = ["Printf"]
git-tree-sha1 = "8339d61043228fdd3eb658d86c926cb282ae72a8"
uuid = "59287772-0a20-5a39-b81b-1366585eb4c0"
version = "0.4.2"

[[FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "cbd58c9deb1d304f5a245a0b7eb841a2560cfec6"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.10.1+5"

[[FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "aa31987c2ba8704e23c6c8ba8a4f769d5d7e4f91"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.10+0"

[[Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"

[[GLFW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libglvnd_jll", "Pkg", "Xorg_libXcursor_jll", "Xorg_libXi_jll", "Xorg_libXinerama_jll", "Xorg_libXrandr_jll"]
git-tree-sha1 = "0c603255764a1fa0b61752d2bec14cfbd18f7fe8"
uuid = "0656b61e-2033-5cc2-a64a-77c0f6c09b89"
version = "3.3.5+1"

[[GR]]
deps = ["Base64", "DelimitedFiles", "GR_jll", "HTTP", "JSON", "Libdl", "LinearAlgebra", "Pkg", "Printf", "Random", "Serialization", "Sockets", "Test", "UUIDs"]
git-tree-sha1 = "9f473cdf6e2eb360c576f9822e7c765dd9d26dbc"
uuid = "28b8d3ca-fb5f-59d9-8090-bfdbd6d07a71"
version = "0.58.0"

[[GR_jll]]
deps = ["Artifacts", "Bzip2_jll", "Cairo_jll", "FFMPEG_jll", "Fontconfig_jll", "GLFW_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pixman_jll", "Pkg", "Qt5Base_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "eaf96e05a880f3db5ded5a5a8a7817ecba3c7392"
uuid = "d2c73de3-f751-5644-a686-071e5b155ba9"
version = "0.58.0+0"

[[GeometryBasics]]
deps = ["EarCut_jll", "IterTools", "LinearAlgebra", "StaticArrays", "StructArrays", "Tables"]
git-tree-sha1 = "4136b8a5668341e58398bb472754bff4ba0456ff"
uuid = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
version = "0.3.12"

[[Gettext_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll", "Pkg", "XML2_jll"]
git-tree-sha1 = "9b02998aba7bf074d14de89f9d37ca24a1a0b046"
uuid = "78b55507-aeef-58d4-861c-77aaff3498b1"
version = "0.21.0+0"

[[Glib_jll]]
deps = ["Artifacts", "Gettext_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "7bf67e9a481712b3dbe9cb3dac852dc4b1162e02"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.68.3+0"

[[Graphics]]
deps = ["Colors", "LinearAlgebra", "NaNMath"]
git-tree-sha1 = "2c1cf4df419938ece72de17f368a021ee162762e"
uuid = "a2bd30eb-e257-5431-a919-1863eab51364"
version = "1.1.0"

[[Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[HTTP]]
deps = ["Base64", "Dates", "IniFile", "Logging", "MbedTLS", "NetworkOptions", "Sockets", "URIs"]
git-tree-sha1 = "c6a1fff2fd4b1da29d3dccaffb1e1001244d844e"
uuid = "cd3eb016-35fb-5094-929b-558a96fad6f3"
version = "0.9.12"

[[IfElse]]
git-tree-sha1 = "28e837ff3e7a6c3cdb252ce49fb412c8eb3caeef"
uuid = "615f187c-cbe4-4ef1-ba3b-2fcf58d6d173"
version = "0.1.0"

[[ImageAxes]]
deps = ["AxisArrays", "ImageCore", "Reexport", "SimpleTraits"]
git-tree-sha1 = "794ad1d922c432082bc1aaa9fa8ffbd1fe74e621"
uuid = "2803e5a7-5153-5ecf-9a86-9b4c37f5f5ac"
version = "0.6.9"

[[ImageCore]]
deps = ["AbstractFFTs", "Colors", "FixedPointNumbers", "Graphics", "MappedArrays", "MosaicViews", "OffsetArrays", "PaddedViews", "Reexport"]
git-tree-sha1 = "db645f20b59f060d8cfae696bc9538d13fd86416"
uuid = "a09fc81d-aa75-5fe9-8630-4744c3626534"
version = "0.8.22"

[[IniFile]]
deps = ["Test"]
git-tree-sha1 = "098e4d2c533924c921f9f9847274f2ad89e018b8"
uuid = "83e8ac13-25f8-5344-8a64-a9f2b223428f"
version = "0.5.0"

[[InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"

[[IntervalSets]]
deps = ["Dates", "EllipsisNotation", "Statistics"]
git-tree-sha1 = "3cc368af3f110a767ac786560045dceddfc16758"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.5.3"

[[InvertedIndices]]
deps = ["Test"]
git-tree-sha1 = "15732c475062348b0165684ffe28e85ea8396afc"
uuid = "41ab1584-1d38-5bbf-9106-f11c6c58b48f"
version = "1.0.0"

[[IterTools]]
git-tree-sha1 = "05110a2ab1fc5f932622ffea2a003221f4782c18"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.3.0"

[[IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[JLLWrappers]]
deps = ["Preferences"]
git-tree-sha1 = "642a199af8b68253517b80bd3bfd17eb4e84df6e"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.3.0"

[[JSON]]
deps = ["Dates", "Mmap", "Parsers", "Unicode"]
git-tree-sha1 = "81690084b6198a2e1da36fcfda16eeca9f9f24e4"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "0.21.1"

[[JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "d735490ac75c5cb9f1b00d8b5509c11984dc6943"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "2.1.0+0"

[[LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "f6250b16881adf048549549fba48b1161acdac8c"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.1+0"

[[LZO_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e5b909bcf985c5e2605737d2ce278ed791b89be6"
uuid = "dd4b983a-f0e5-5f8d-a1b7-129d4a5fb1ac"
version = "2.10.1+0"

[[LaTeXStrings]]
git-tree-sha1 = "c7f1c695e06c01b95a67f0cd1d34994f3e7db104"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.2.1"

[[Latexify]]
deps = ["Formatting", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "Printf", "Requires"]
git-tree-sha1 = "a4b12a1bd2ebade87891ab7e36fdbce582301a92"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.15.6"

[[LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"

[[LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"

[[LibGit2]]
deps = ["Base64", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"

[[LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "MbedTLS_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"

[[LibVPX_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "12ee7e23fa4d18361e7c2cde8f8337d4c3101bc7"
uuid = "dd192d2f-8180-539f-9fb4-cc70b1dcf69a"
version = "1.10.0+0"

[[Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"

[[Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "0b4a5d71f3e5200a7dff793393e09dfc2d874290"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.2.2+1"

[[Libgcrypt_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libgpg_error_jll", "Pkg"]
git-tree-sha1 = "64613c82a59c120435c067c2b809fc61cf5166ae"
uuid = "d4300ac3-e22c-5743-9152-c294e39db1e4"
version = "1.8.7+0"

[[Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "7739f837d6447403596a75d19ed01fd08d6f56bf"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.3.0+3"

[[Libgpg_error_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "c333716e46366857753e273ce6a69ee0945a6db9"
uuid = "7add5ba3-2f88-524e-9cd5-f83b8a55f7b8"
version = "1.42.0+0"

[[Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "42b62845d70a619f063a7da093d995ec8e15e778"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.16.1+1"

[[Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "9c30530bf0effd46e15e0fdcf2b8636e78cbbd73"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.35.0+0"

[[Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Pkg", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "340e257aada13f95f98ee352d316c3bed37c8ab9"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.3.0+0"

[[Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "7f3efec06033682db852f8b3bc3c1d2b0a0ab066"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.36.0+0"

[[LinearAlgebra]]
deps = ["Libdl"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"

[[LittleEndianBase128]]
deps = ["Test"]
git-tree-sha1 = "2cad132b52c86e0ccfc75116362ab57f0047893a"
uuid = "1724a1d5-ab78-548d-94b3-135c294f96cf"
version = "0.3.0"

[[LogExpFunctions]]
deps = ["DocStringExtensions", "LinearAlgebra"]
git-tree-sha1 = "7bd5f6565d80b6bf753738d2bc40a5dfea072070"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.2.5"

[[Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"

[[MacroTools]]
deps = ["Markdown", "Random"]
git-tree-sha1 = "6a8a2a625ab0dea913aba95c11370589e0239ff0"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.6"

[[MappedArrays]]
git-tree-sha1 = "e2a02fe7ee86a10c707ff1756ab1650b40b140bb"
uuid = "dbb5928d-eab1-5f90-85c2-b9b0edb7c900"
version = "0.2.2"

[[Markdown]]
deps = ["Base64"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"

[[MbedTLS]]
deps = ["Dates", "MbedTLS_jll", "Random", "Sockets"]
git-tree-sha1 = "1c38e51c3d08ef2278062ebceade0e46cefc96fe"
uuid = "739be429-bea8-5141-9913-cc70e7f3736d"
version = "1.0.3"

[[MbedTLS_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"

[[Measures]]
git-tree-sha1 = "e498ddeee6f9fdb4551ce855a46f54dbd900245f"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.1"

[[Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "4ea90bd5d3985ae1f9a908bd4500ae88921c5ce7"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.0.0"

[[Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"

[[MosaicViews]]
deps = ["MappedArrays", "OffsetArrays", "PaddedViews", "StackViews"]
git-tree-sha1 = "b34e3bc3ca7c94914418637cb10cc4d1d80d877d"
uuid = "e94cdb99-869f-56ef-bcf0-1ae2bcbe0389"
version = "0.3.3"

[[MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"

[[NPZ]]
deps = ["Compat", "ZipFile"]
git-tree-sha1 = "fbfb3c151b0308236d854c555b43cdd84c1e5ebf"
uuid = "15e1cf62-19b3-5cfa-8e77-841668bca605"
version = "0.4.1"

[[NRRD]]
deps = ["AxisArrays", "CodecZlib", "ColorVectorSpace", "FileIO", "ImageAxes", "ImageCore", "MappedArrays", "Mmap", "Printf", "Quaternions", "StaticArrays", "Unitful"]
git-tree-sha1 = "2c2ce002799f4dad61c1b5596cd12e912bee0747"
uuid = "9bb6cfbd-7763-5393-b1b5-1c8e09872146"
version = "0.6.2"

[[NaNMath]]
git-tree-sha1 = "bfe47e760d60b82b66b61d2d44128b62e3a369fb"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "0.3.5"

[[NearestNeighbors]]
deps = ["Distances", "StaticArrays"]
git-tree-sha1 = "16baacfdc8758bc374882566c9187e785e85c2f0"
uuid = "b8a86587-4115-5ab1-83bc-aa920d37bbce"
version = "0.4.9"

[[NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"

[[OffsetArrays]]
deps = ["Adapt"]
git-tree-sha1 = "4f825c6da64aebaa22cc058ecfceed1ab9af1c7e"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.10.3"

[[Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "7937eda4681660b4d6aeeecc2f7e1c81c8ee4e2f"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.5+0"

[[OpenSSL_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "15003dcb7d8db3c6c857fda14891a539a8f2705a"
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "1.1.10+0"

[[OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "13652491f6856acfd2db29360e1bbcd4565d04f1"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.5+0"

[[Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "51a08fb14ec28da2ec7a927c4337e4332c2a4720"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.3.2+0"

[[OrderedCollections]]
git-tree-sha1 = "85f8e6578bf1f9ee0d11e7bb1b1456435479d47c"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.4.1"

[[PCRE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "b2a7af664e098055a7529ad1a900ded962bca488"
uuid = "2f80f16e-611a-54ab-bc61-aa92de5b98fc"
version = "8.44.0+0"

[[PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "4dd403333bcf0909341cfe57ec115152f937d7d8"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.1"

[[PaddedViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "0fa5e78929aebc3f6b56e1a88cf505bb00a354c4"
uuid = "5432bcbf-9aad-5242-b902-cca2824c8663"
version = "0.5.8"

[[Parquet]]
deps = ["CategoricalArrays", "CodecZlib", "CodecZstd", "DataAPI", "Dates", "Decimals", "LittleEndianBase128", "Missings", "Mmap", "SentinelArrays", "Snappy", "Tables", "Thrift"]
git-tree-sha1 = "7e811ac653d0363ebf50cae76adc8f2e290eb2b6"
uuid = "626c502c-15b0-58ad-a749-f091afb673ae"
version = "0.8.3"

[[Parsers]]
deps = ["Dates"]
git-tree-sha1 = "94bf17e83a0e4b20c8d77f6af8ffe8cc3b386c0a"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "1.1.1"

[[Pixman_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "b4f5d02549a10e20780a24fce72bea96b6329e29"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.40.1+0"

[[Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "REPL", "Random", "SHA", "Serialization", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"

[[PlotThemes]]
deps = ["PlotUtils", "Requires", "Statistics"]
git-tree-sha1 = "a3a964ce9dc7898193536002a6dd892b1b5a6f1d"
uuid = "ccf2f8ad-2431-5c83-bf29-c5338b663b6a"
version = "2.0.1"

[[PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "Printf", "Random", "Reexport", "Statistics"]
git-tree-sha1 = "501c20a63a34ac1d015d5304da0e645f42d91c9f"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.0.11"

[[Plots]]
deps = ["Base64", "Contour", "Dates", "FFMPEG", "FixedPointNumbers", "GR", "GeometryBasics", "JSON", "Latexify", "LinearAlgebra", "Measures", "NaNMath", "PlotThemes", "PlotUtils", "Printf", "REPL", "Random", "RecipesBase", "RecipesPipeline", "Reexport", "Requires", "Scratch", "Showoff", "SparseArrays", "Statistics", "StatsBase", "UUIDs"]
git-tree-sha1 = "1e72752052a3893d0f7103fbac728b60b934f5a5"
uuid = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
version = "1.19.4"

[[PlutoUI]]
deps = ["Base64", "Dates", "InteractiveUtils", "JSON", "Logging", "Markdown", "Random", "Reexport", "Suppressor"]
git-tree-sha1 = "44e225d5837e2a2345e69a1d1e01ac2443ff9fcb"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.9"

[[PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "cde4ce9d6f33219465b55162811d8de8139c0414"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.2.1"

[[Preferences]]
deps = ["TOML"]
git-tree-sha1 = "00cfd92944ca9c760982747e9a1d0d5d86ab1e5a"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.2.2"

[[PrettyTables]]
deps = ["Crayons", "Formatting", "Markdown", "Reexport", "Tables"]
git-tree-sha1 = "0d1245a357cc61c8cd61934c07447aa569ff22e6"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "1.1.0"

[[Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[Qt5Base_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Fontconfig_jll", "Glib_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "OpenSSL_jll", "Pkg", "Xorg_libXext_jll", "Xorg_libxcb_jll", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_keysyms_jll", "Xorg_xcb_util_renderutil_jll", "Xorg_xcb_util_wm_jll", "Zlib_jll", "xkbcommon_jll"]
git-tree-sha1 = "ad368663a5e20dbb8d6dc2fddeefe4dae0781ae8"
uuid = "ea2cea3b-5b76-57ae-a6ef-0a8af62496e1"
version = "5.15.3+0"

[[QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "12fbe86da16df6679be7521dfb39fbc861e1dc7b"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.4.1"

[[Quaternions]]
deps = ["DualNumbers", "LinearAlgebra"]
git-tree-sha1 = "adf644ef95a5e26c8774890a509a55b7791a139f"
uuid = "94ee1d12-ae83-5a48-8b1c-48b8ff168ae0"
version = "0.4.2"

[[REPL]]
deps = ["InteractiveUtils", "Markdown", "Sockets", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"

[[Random]]
deps = ["Serialization"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[[RangeArrays]]
git-tree-sha1 = "b9039e93773ddcfc828f12aadf7115b4b4d225f5"
uuid = "b3c3ace0-ae52-54e7-9d0b-2c1406fd6b9d"
version = "0.3.2"

[[RecipesBase]]
git-tree-sha1 = "b3fb709f3c97bfc6e948be68beeecb55a0b340ae"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.1.1"

[[RecipesPipeline]]
deps = ["Dates", "NaNMath", "PlotUtils", "RecipesBase"]
git-tree-sha1 = "2a7a2469ed5d94a98dea0e85c46fa653d76be0cd"
uuid = "01d81517-befc-4cb6-b9ec-a95719d0359c"
version = "0.3.4"

[[Reexport]]
git-tree-sha1 = "5f6c21241f0f655da3952fd60aa18477cf96c220"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.1.0"

[[Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "4036a3bd08ac7e968e27c203d45f5fff15020621"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.1.3"

[[Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "bf3188feca147ce108c76ad82c2792c57abe7b1f"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.7.0"

[[Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "68db32dff12bb6127bac73c209881191bf0efbb7"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.3.0+0"

[[SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"

[[Scratch]]
deps = ["Dates"]
git-tree-sha1 = "0b4b7f1393cff97c33891da2a0bf69c6ed241fda"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.1.0"

[[SentinelArrays]]
deps = ["Dates", "Random"]
git-tree-sha1 = "a3a337914a035b2d59c9cbe7f1a38aaba1265b02"
uuid = "91c51154-3ec4-41a3-a24f-3f23e20d615c"
version = "1.3.6"

[[Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"

[[SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"

[[Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "5d7e3f4e11935503d3ecaf7186eac40602e7d231"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.4"

[[Snappy]]
deps = ["BinaryProvider", "Libdl", "Random", "Test"]
git-tree-sha1 = "25620a91907972a05863941d6028791c2613888e"
uuid = "59d4ed8c-697a-5b28-a4c7-fe95c22820f9"
version = "0.3.0"

[[Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"

[[SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "b3363d7460f7d098ca0912c69b082f75625d7508"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.0.1"

[[SparseArrays]]
deps = ["LinearAlgebra", "Random"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[SpecialFunctions]]
deps = ["ChainRulesCore", "LogExpFunctions", "OpenSpecFun_jll"]
git-tree-sha1 = "508822dca004bf62e210609148511ad03ce8f1d8"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "1.6.0"

[[StackViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "46e589465204cd0c08b4bd97385e4fa79a0c770c"
uuid = "cae243ae-269e-4f55-b966-ac2d0dc13c15"
version = "0.1.1"

[[Static]]
deps = ["IfElse"]
git-tree-sha1 = "62701892d172a2fa41a1f829f66d2b0db94a9a63"
uuid = "aedffcd0-7271-4cad-89d0-dc628f76c6d3"
version = "0.3.0"

[[StaticArrays]]
deps = ["LinearAlgebra", "Random", "Statistics"]
git-tree-sha1 = "da4cf579416c81994afd6322365d00916c79b8ae"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "0.12.5"

[[Statistics]]
deps = ["LinearAlgebra", "SparseArrays"]
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[StatsAPI]]
git-tree-sha1 = "1958272568dc176a1d881acb797beb909c785510"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.0.0"

[[StatsBase]]
deps = ["DataAPI", "DataStructures", "LinearAlgebra", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "fed1ec1e65749c4d96fc20dd13bea72b55457e62"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.33.9"

[[StatsFuns]]
deps = ["LogExpFunctions", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "30cd8c360c54081f806b1ee14d2eecbef3c04c49"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "0.9.8"

[[StructArrays]]
deps = ["Adapt", "DataAPI", "Tables"]
git-tree-sha1 = "44b3afd37b17422a62aea25f04c1f7e09ce6b07f"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.5.1"

[[StructTypes]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "e36adc471280e8b346ea24c5c87ba0571204be7a"
uuid = "856f2bd8-1eba-4b0a-8007-ebc267875bd4"
version = "1.7.2"

[[SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[Suppressor]]
git-tree-sha1 = "a819d77f31f83e5792a76081eee1ea6342ab8787"
uuid = "fd094767-a336-5f1f-9728-57cf17d0bbfb"
version = "0.2.0"

[[TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"

[[TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "LinearAlgebra", "TableTraits", "Test"]
git-tree-sha1 = "8ed4a3ea724dac32670b062be3ef1c1de6773ae8"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.4.4"

[[Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"

[[Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[Thrift]]
deps = ["Distributed", "Sockets", "ThriftJuliaCompiler_jll"]
git-tree-sha1 = "1741bd68c3d4b4b397391d6d3d16bc100b267003"
uuid = "8d9c9c80-f77e-5080-9541-c6f69d204e22"
version = "0.8.0"

[[ThriftJuliaCompiler_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "7ecfd6e1d52c8ad58443a1facf2a2ab691cc7355"
uuid = "815b9798-8dd0-5549-95cc-3cf7d01bce66"
version = "0.12.0+0"

[[TranscodingStreams]]
deps = ["Random", "Test"]
git-tree-sha1 = "7c53c35547de1c5b9d46a4797cf6d8253807108c"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.9.5"

[[URIs]]
git-tree-sha1 = "97bbe755a53fe859669cd907f2d96aee8d2c1355"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.3.0"

[[UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"

[[Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"

[[Unitful]]
deps = ["ConstructionBase", "Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "a981a8ef8714cba2fd9780b22fd7a469e7aaf56d"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.9.0"

[[Wayland_jll]]
deps = ["Artifacts", "Expat_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Pkg", "XML2_jll"]
git-tree-sha1 = "3e61f0b86f90dacb0bc0e73a0c5a83f6a8636e23"
uuid = "a2964d1f-97da-50d4-b82a-358c7fce9d89"
version = "1.19.0+0"

[[Wayland_protocols_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Wayland_jll"]
git-tree-sha1 = "2839f1c1296940218e35df0bbb220f2a79686670"
uuid = "2381bf8a-dfd0-557d-9999-79630e7b1b91"
version = "1.18.0+4"

[[XML2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libiconv_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "1acf5bdf07aa0907e0a37d3718bb88d4b687b74a"
uuid = "02c8fc9c-b97f-50b9-bbe4-9be30ff0a78a"
version = "2.9.12+0"

[[XSLT_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libgcrypt_jll", "Libgpg_error_jll", "Libiconv_jll", "Pkg", "XML2_jll", "Zlib_jll"]
git-tree-sha1 = "91844873c4085240b95e795f692c4cec4d805f8a"
uuid = "aed1982a-8fda-507f-9586-7b0439959a61"
version = "1.1.34+0"

[[Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "5be649d550f3f4b95308bf0183b82e2582876527"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.6.9+4"

[[Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "4e490d5c960c314f33885790ed410ff3a94ce67e"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.9+4"

[[Xorg_libXcursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libXfixes_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "12e0eb3bc634fa2080c1c37fccf56f7c22989afd"
uuid = "935fb764-8cf2-53bf-bb30-45bb1f8bf724"
version = "1.2.0+4"

[[Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "4fe47bd2247248125c428978740e18a681372dd4"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.3+4"

[[Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll"]
git-tree-sha1 = "b7c0aa8c376b31e4852b360222848637f481f8c3"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.4+4"

[[Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll"]
git-tree-sha1 = "0e0dc7431e7a0587559f9294aeec269471c991a4"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "5.0.3+4"

[[Xorg_libXi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libXext_jll", "Xorg_libXfixes_jll"]
git-tree-sha1 = "89b52bc2160aadc84d707093930ef0bffa641246"
uuid = "a51aa0fd-4e3c-5386-b890-e753decda492"
version = "1.7.10+4"

[[Xorg_libXinerama_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libXext_jll"]
git-tree-sha1 = "26be8b1c342929259317d8b9f7b53bf2bb73b123"
uuid = "d1454406-59df-5ea1-beac-c340f2130bc3"
version = "1.1.4+4"

[[Xorg_libXrandr_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libXext_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "34cea83cb726fb58f325887bf0612c6b3fb17631"
uuid = "ec84b674-ba8e-5d96-8ba1-2a689ba10484"
version = "1.5.2+4"

[[Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll"]
git-tree-sha1 = "19560f30fd49f4d4efbe7002a1037f8c43d43b96"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.10+4"

[[Xorg_libpthread_stubs_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "6783737e45d3c59a4a4c4091f5f88cdcf0908cbb"
uuid = "14d82f49-176c-5ed1-bb49-ad3f5cbd8c74"
version = "0.1.0+3"

[[Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "XSLT_jll", "Xorg_libXau_jll", "Xorg_libXdmcp_jll", "Xorg_libpthread_stubs_jll"]
git-tree-sha1 = "daf17f441228e7a3833846cd048892861cff16d6"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.13.0+3"

[[Xorg_libxkbfile_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll"]
git-tree-sha1 = "926af861744212db0eb001d9e40b5d16292080b2"
uuid = "cc61e674-0454-545c-8b26-ed2c68acab7a"
version = "1.1.0+4"

[[Xorg_xcb_util_image_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "0fab0a40349ba1cba2c1da699243396ff8e94b97"
uuid = "12413925-8142-5f55-bb0e-6d7ca50bb09b"
version = "0.4.0+1"

[[Xorg_xcb_util_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libxcb_jll"]
git-tree-sha1 = "e7fd7b2881fa2eaa72717420894d3938177862d1"
uuid = "2def613f-5ad1-5310-b15b-b15d46f528f5"
version = "0.4.0+1"

[[Xorg_xcb_util_keysyms_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "d1151e2c45a544f32441a567d1690e701ec89b00"
uuid = "975044d2-76e6-5fbe-bf08-97ce7c6574c7"
version = "0.4.0+1"

[[Xorg_xcb_util_renderutil_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "dfd7a8f38d4613b6a575253b3174dd991ca6183e"
uuid = "0d47668e-0667-5a69-a72c-f761630bfb7e"
version = "0.3.9+1"

[[Xorg_xcb_util_wm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "e78d10aab01a4a154142c5006ed44fd9e8e31b67"
uuid = "c22f9ab0-d5fe-5066-847c-f4bb1cd4e361"
version = "0.4.1+1"

[[Xorg_xkbcomp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libxkbfile_jll"]
git-tree-sha1 = "4bcbf660f6c2e714f87e960a171b119d06ee163b"
uuid = "35661453-b289-5fab-8a00-3d9160c6a3a4"
version = "1.4.2+4"

[[Xorg_xkeyboard_config_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xkbcomp_jll"]
git-tree-sha1 = "5c8424f8a67c3f2209646d4425f3d415fee5931d"
uuid = "33bec58e-1273-512f-9401-5d533626f822"
version = "2.27.0+4"

[[Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "79c31e7844f6ecf779705fbc12146eb190b7d845"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.4.0+3"

[[ZipFile]]
deps = ["Libdl", "Printf", "Zlib_jll"]
git-tree-sha1 = "c3a5637e27e914a7a445b8d0ad063d701931e9f7"
uuid = "a5390f91-8eb1-5f08-bee0-b1d1ffed6cea"
version = "0.9.3"

[[Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"

[[Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "cc4bf3fdde8b7e3e9fa0351bdeedba1cf3b7f6e6"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.0+0"

[[libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "acc685bcf777b2202a904cdcb49ad34c2fa1880c"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.14.0+4"

[[libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "7a5780a0d9c6864184b3a2eeeb833a0c871f00ab"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "0.1.6+4"

[[libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "94d180a6d2b5e55e447e2d27a29ed04fe79eb30c"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.38+0"

[[libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll", "Pkg"]
git-tree-sha1 = "c45f4e40e7aafe9d086379e5578947ec8b95a8fb"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.7+0"

[[nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"

[[p7zip_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"

[[x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "d713c1ce4deac133e3334ee12f4adff07f81778f"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "2020.7.14+2"

[[x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "487da2f8f2f0c8ee0e83f39d13037d6bbf0a45ab"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "3.0.0+3"

[[xkbcommon_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Wayland_jll", "Wayland_protocols_jll", "Xorg_libxcb_jll", "Xorg_xkeyboard_config_jll"]
git-tree-sha1 = "ece2350174195bb31de1a63bea3a41ae1aa593b6"
uuid = "d8fb68d0-12a3-5cfd-a85a-d49703b185fd"
version = "0.9.1+5"
"""

# ╔═╡ Cell order:
# ╠═df6c8435-f7b6-4b1c-b745-2188c3aa2654
# ╠═22083ca4-e7ed-11eb-1011-dd7e7368840e
# ╟─d6aba287-2a37-4d41-94c4-2f7dfe9e8582
# ╟─5cec70c4-e412-45ae-9f5f-c79a11aee8b0
# ╠═56d1f714-770b-427d-b1fc-ed2ef317d038
# ╠═6f82603d-4cec-4f6a-a3c7-076a3b03afba
# ╟─3ee26424-778a-422d-8fd2-ecd7b1f05e90
# ╠═4d7fac78-0288-4616-94e6-7237ff3b00e3
# ╠═4c7ca773-3b76-4f91-a563-9923f62697ca
# ╟─5d335b70-c076-4ddb-a8fc-697e836e2005
# ╠═69abc932-c7b3-4149-8e1b-d377c118e9ac
# ╠═cc38698c-f164-4594-8248-eedaabe1711f
# ╠═5f5f7887-3433-4794-908b-25493cce476e
# ╠═44dae5a4-4da2-46bd-88ff-ae2ca00a96d0
# ╠═7e72c8c4-6b96-41b3-a1ba-320d8444f625
# ╠═6dc6d85d-e176-4133-9c5e-2664c1b03f03
# ╠═da0ce1a5-090c-40d6-8f93-b8947de8e5fd
# ╠═8000a2de-6dca-44e2-8786-76ba4a0f7d24
# ╠═17bb3a7b-ace8-49ee-af2e-b66ed5c904fe
# ╠═8f0bc060-ca31-42ee-adfb-879290c5e17b
# ╟─1b886a75-4a9b-452c-a9bc-a9f6e1e0d875
# ╟─7cf5342d-ad82-46ab-acba-fcf7e399c042
# ╟─fc16c6bc-14da-449b-913e-2dff6cc366d1
# ╠═7a5a4a75-d6f6-4cf3-87bd-c6eed32bde4c
# ╠═adefe3ea-955f-4518-8925-2a6e223f530a
# ╠═931f455e-8bac-4261-b5df-ada1c0e22f63
# ╠═a43b75d7-d3af-48c5-9250-ee3dd41cd12d
# ╟─6a8d91b7-2ff0-4b51-bbad-49d2b15c3cb3
# ╠═8efbc23a-f6eb-4653-b5e2-e800c44c6dcb
# ╠═d78f2bc8-6625-403b-b94a-ac57e2d7ab7d
# ╠═d4a826e0-4e53-4474-bf28-5a2504b1c9cb
# ╟─fc96e3f0-32f3-4fcc-8dde-badec319ec85
# ╟─d5ad458e-d887-4d0c-a35a-afd1942dd957
# ╠═225454de-b8ee-456e-b6bb-10825ebe26a7
# ╠═7528c6c2-0e74-43b9-80a8-65202853e687
# ╠═cd457d3d-b39f-4098-a3c8-ca9e7ceb466d
# ╠═2d8c6f27-074d-4b4e-8659-eadf2fd871a0
# ╠═c112ac6e-9a59-4179-8740-d901368e28ff
# ╠═a6abe542-892a-4cfd-8524-86027be9698c
# ╠═1a9da938-90a4-43e8-b00b-4672fa1c57c2
# ╠═a9852f8e-004a-4b31-82a4-fd30922f7f40
# ╠═ad5a9ebb-aa23-4915-a289-13187a89eeb9
# ╠═1adce155-91b3-49e3-930f-3d061a4dc450
# ╠═b3921883-16db-43d1-bf16-0813fdec4e0c
# ╠═51bf727d-6876-4b63-8d43-fb7c25d9895f
# ╟─ae8342ba-22d3-4497-a57e-7690dc25c105
# ╠═6278bd04-7961-4c55-bfbd-2a0ed6ca0ead
# ╟─14172616-28b8-4be6-83e7-e193104ec91b
# ╠═5ba23aaf-67ea-4245-a804-754384c80751
# ╠═a528bdbb-cce2-4293-a018-2906688f6f1e
# ╠═35ab93f7-e79a-4092-b139-fa1088351ef2
# ╠═36c57ed0-41e6-438a-8650-0fea071393f5
# ╠═c5975c6f-96a4-4d72-8c2d-47ac8277cebc
# ╠═baf91f83-9ecf-4804-ae18-d64da672d299
# ╠═db42113d-3a57-4a6a-88dd-8a6bae6ba3bf
# ╠═47752068-fb32-4371-997f-a1b0293bca89
# ╠═06df7075-0646-41a2-9e64-4b892abbb01f
# ╠═21d3ea3c-1b42-459a-a36d-0fa930a82438
# ╟─94674e8e-935b-49c4-a1fb-774ccc575d24
# ╠═6eb672d3-24c3-4475-9555-6739adc2377e
# ╠═e04f49a7-3224-4098-9414-6ec923d7f6bf
# ╟─bd7717d5-4d86-47c7-b9d2-d62bfb8daa01
# ╟─0b7be81d-ed5e-4867-a3ec-d0e58164371f
# ╠═02532269-0bf3-4abf-9802-013329137a26
# ╠═1b5be090-af08-4fea-ac08-4c63b321fb25
# ╟─fa8753a6-0b74-4597-986d-44785a0f84ad
# ╠═fe1e19d7-7481-44eb-b37e-60a2e20dfc70
# ╟─f38c7447-3ef6-4b1f-b07b-19b08f2837eb
# ╟─0f051b14-aca7-4095-be2d-7e4869fd7e89
# ╟─ee432e1e-427e-47f7-b399-577d12afd1bc
# ╠═5f5940a2-f327-4989-9169-b23e8ec3a8d7
# ╟─5852233f-58b3-469b-8f94-8c17edf030a0
# ╟─352e6f3c-59d4-412d-b0bf-97fc220413c4
# ╟─88536d53-d6ec-4777-aa86-3caf15b4dcf6
# ╠═2afcd1a3-a297-456e-b08d-85c11f6f78ef
# ╠═898c14c7-1986-4ba2-9f1a-e1392d4c35bc
# ╠═d79914c5-6616-4845-9032-8893303bb435
# ╠═c97a59ed-b756-4aff-804d-1536945a84c9
# ╠═222be3ad-98d6-4a8c-a24a-fdc0f52f644c
# ╠═b5496828-387f-46d3-b3fb-b75ccaf12646
# ╟─b32825ac-6e3d-4308-8914-4a6ea8669ad1
# ╟─da5b6f22-6aa1-4f80-8071-2ed38d542ff8
# ╟─f6b3c7e3-8ee0-4c93-9260-e19ca5a41a83
# ╟─41a2a856-ca4d-474c-82bb-f731f52bda09
# ╠═0d3695b3-750b-42e5-9300-00b19bea3680
# ╠═5a6a1ff6-b73a-4c3a-95e9-fc3eef3750b4
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
