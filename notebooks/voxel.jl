### A Pluto.jl notebook ###
# v0.14.7

using Markdown
using InteractiveUtils

# ╔═╡ 225454de-b8ee-456e-b6bb-10825ebe26a7
using LinearAlgebra

# ╔═╡ 0d3695b3-750b-42e5-9300-00b19bea3680
begin
	using Random
	using Plots
	using Distributions
	using Zygote
	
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

# ╔═╡ 95168ece-295d-4715-947e-bc4e07323316
D = 2

# ╔═╡ 5d335b70-c076-4ddb-a8fc-697e836e2005
md"""
### Behavioral syllable data
"""

# ╔═╡ 981f2fa7-51dc-4cb1-b307-b620807e069a
K = 10

# ╔═╡ c68d16e8-fef3-422e-bdf8-e814e0d43047
total_time = 1.0

# ╔═╡ fc16c6bc-14da-449b-913e-2dff6cc366d1
md"""
### Bin data into voxels
"""

# ╔═╡ 7a5a4a75-d6f6-4cf3-87bd-c6eed32bde4c
voxel_size = 200;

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
ℓ = 1.0

# ╔═╡ cd457d3d-b39f-4098-a3c8-ca9e7ceb466d
σ2 = 10.0

# ╔═╡ 2d8c6f27-074d-4b4e-8659-eadf2fd871a0
kernel(δ) = σ2 * exp(-δ^2 / (2*ℓ^2))

# ╔═╡ ae8342ba-22d3-4497-a57e-7690dc25c105
md"""
### Inference
"""

# ╔═╡ 5f5940a2-f327-4989-9169-b23e8ec3a8d7
test_mouse = 1

# ╔═╡ b32825ac-6e3d-4308-8914-4a6ea8669ad1
md"""
## Appendix
"""

# ╔═╡ da5b6f22-6aa1-4f80-8071-2ed38d542ff8
md"""
### Models
"""

# ╔═╡ edd8eac7-4dc3-4300-8d8b-ee6c69b899ab
begin
	mutable struct VoxelModel
		Q::Matrix
		a::Matrix
		w::Matrix
	end
	
	function VoxelModel(Q, K::Int, D::Int) 
		V = size(Q, 1)
		
		D_Q = MvNormal(zeros(V), Q)
		
		a = Matrix(rand(D_Q, K)')
		w = Matrix(rand(D_Q, D)')
		
		return VoxelModel(Q, a, w)
	end
end

# ╔═╡ c87e6c62-8f34-406a-9845-69bc2267d4a5
function sample(model::VoxelModel, drugs, T, α)
	# Unpack model
	Q, a, w = model.Q, model.a, model.w

	# Load dimensions
	M = length(drugs)
	V = size(Q, 1)

	N = zeros(M, V)
	for (m, v) in Iterators.product(1:M, 1:V)
		@views λ_mv = w[drugs[m], v] + T[:, m]' * a[:, v]
		N[m, v] = rand(Poisson(α[v] * exp(λ_mv)))
	end

	return N
end

# ╔═╡ e39c9d5c-1201-41d3-b96e-74dd92c9edc7
function logprob(a, w, N, drugs, T, invQ, α)
	# Unpack dimensions
	K, V = size(a)
	D, V = size(w)
	M, V = size(N)
	
	scale = V*M  #sum(N)	
	
	lp = 0.0
	# Compute likelihood term
	@inbounds for (m, v) in Iterators.product(1:M, 1:V)
		dm = drugs[m]
		@views log_λmv = w[dm, v] + T[:, m]'a[:, v]
		lp += (N[m, v] * log_λmv - α[v] * exp(log_λmv)) / scale
	end
	
	# Compute prior
	for k in 1:K
		lp -= (1/2) * a[k, :]' * invQ * a[k, :] / scale
	end
	for d in 1:D
		lp -= (1/2) * w[d, :]' * invQ * w[d, :] / scale
	end
	
	return lp
end

# ╔═╡ db89866b-dde0-4ae8-a27b-e95f316743c6
function ∇logprob!(da, dw, a, w, N, drugs, T, invQ, α)
	# Unpack dimensions
	K, V = size(a)
	D, V = size(w)
	M, V = size(N)
	
	scale = V*M
	
	da .= 0
	dw .= 0
	
	# Likelihood term
	@inbounds for (m, v) in Iterators.product(1:M, 1:V)
		dm = drugs[m]
		@views log_λmv = w[dm, v] + T[:, m]'a[:, v]
			
		dw[dm, v] += (N[m, v] - α[v] * exp(log_λmv)) / scale
		@views @. da[:, v] += T[:, m] * (N[m, v] - α[v] * exp(log_λmv)) / scale
	end
	
	# Prior term
	da -= a * invQ / scale
	dw -= w * invQ / scale
	
	return da, dw
end

# ╔═╡ d166bf60-5863-4671-8031-776c56f5d62e
function ∇logprob(a, w, N, drugs, T, invQ, α)
	da = zeros(size(A))
	dw = zeros(size(W))
	
	return ∇logprob!(da, dw, a, w, N, drugs, T, invQ, α)
end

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

# ╔═╡ 356062c8-98d6-4669-a4d4-eeac27d333dd
function descent!(model, obj, grad!, η, num_iter; δ=1e-4)
	obj_hist = [obj(model.a, model.w)]
	
	da, dw = zeros(size(model.a)), zeros(size(model.w))
	for _ in 1:num_iter
		grad!(da, dw, model.a, model.w)
	
		@. model.a += η*da
		@. model.w += η*dw
		
		push!(obj_hist, obj(model.a, model.w))
	end
	
	return obj_hist
end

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
	utils = ingredients("../src/utils.jl")
	
	load_cfos_data, voxelize = utils.load_cfos_data, utils.voxelize
	CFOS_DIMS, MICE_IDS = utils.CFOS_DIMS, utils.MICE_IDS
end;

# ╔═╡ 56d1f714-770b-427d-b1fc-ed2ef317d038
begin
	xyz = []
	for m in MICE_IDS
		push!(xyz, load_cfos_data(m))
	end
	
	M = length(xyz)
	
	"Loaded expression data from M = $M mice."
end

# ╔═╡ 6f82603d-4cec-4f6a-a3c7-076a3b03afba
"Example coordindate: $(first(zip(xyz[1]...)))"

# ╔═╡ 4bf96a86-b032-4a1f-8f9f-d757ebfa5b56
drugs = rand(RNG(1), 1:D, M)

# ╔═╡ e97cc873-143b-4fef-8836-02276f665203
begin
	T = rand(K, M)
	T ./= sum(T, dims=1)
	T .*= total_time
end;

# ╔═╡ adefe3ea-955f-4518-8925-2a6e223f530a
begin
	counts = []
	for coords_m in xyz
		push!(counts, voxelize(coords_m, voxel_size))
	end
end

# ╔═╡ a43b75d7-d3af-48c5-9250-ee3dd41cd12d
dims = size(first(counts))

# ╔═╡ 6a8d91b7-2ff0-4b51-bbad-49d2b15c3cb3
V = prod(dims)

# ╔═╡ 1a9da938-90a4-43e8-b00b-4672fa1c57c2
begin
	Q = zeros(V, V)
	inds = CartesianIndices(dims)
	
	for (i1, i2) in Iterators.product(1:V, 1:V)
		dist = norm(Tuple(inds[i1] - inds[i2]))
		Q[i1, i2] = kernel(dist)
	end
	
	invQ = inv(Q)
	
	eigmax(Q), eigmax(invQ)
end

# ╔═╡ 8efbc23a-f6eb-4653-b5e2-e800c44c6dcb
begin
	N_obs = zeros(M, V)
	for m in 1:M
		N_obs[m, :] .= reshape(counts[m], :)
	end
end;

# ╔═╡ d78f2bc8-6625-403b-b94a-ac57e2d7ab7d
mean(N_obs[1, :])

# ╔═╡ e3f21e00-6600-4fc4-923e-65e838cd0474
begin
	α = [sum(N_obs[:, v]) + 1 for v in 1:V] / M
	
	obj = (a, w) -> logprob(a, w, N_obs, drugs, T, invQ, α)
	grad = (da, dw, a, w) -> ∇logprob!(da, dw, a, w, N_obs, drugs, T, invQ, α)

	
	η = 0.1
	num_iter = 100
end;

# ╔═╡ 35ab93f7-e79a-4092-b139-fa1088351ef2
begin	
	# Initialize model
	model = VoxelModel(Q, K, D);
	model.a .= 0
	model.w .= 0
	
	obj_hist = descent!(model, obj, grad, η, num_iter)
end;

# ╔═╡ 36c57ed0-41e6-438a-8650-0fea071393f5
plot(obj_hist, lw=4, label=nothing, size=(600, 100))

# ╔═╡ c5975c6f-96a4-4d72-8c2d-47ac8277cebc
N_sample = sample(model, drugs, T, α);

# ╔═╡ d4a826e0-4e53-4474-bf28-5a2504b1c9cb
plt1 = heatmap(
	sum(counts[test_mouse][:, :, 1:5], dims=3)[:, :, 1]', 
	title="mouse $(first(MICE_IDS)), top brain"
)

# ╔═╡ 352e6f3c-59d4-412d-b0bf-97fc220413c4
begin
	plt2 = heatmap(
		sum(reshape(N_sample[test_mouse, :], dims...)[:, :, 1:5], dims=3)[:, :, 1]', 
		title="sample from posterior", clim=(0, Inf)
	)
	plot(plt1, plt2, layout=(1, 2), size=(650, 200))
end

# ╔═╡ Cell order:
# ╟─d6aba287-2a37-4d41-94c4-2f7dfe9e8582
# ╟─5cec70c4-e412-45ae-9f5f-c79a11aee8b0
# ╠═56d1f714-770b-427d-b1fc-ed2ef317d038
# ╠═6f82603d-4cec-4f6a-a3c7-076a3b03afba
# ╟─3ee26424-778a-422d-8fd2-ecd7b1f05e90
# ╠═95168ece-295d-4715-947e-bc4e07323316
# ╠═4bf96a86-b032-4a1f-8f9f-d757ebfa5b56
# ╟─5d335b70-c076-4ddb-a8fc-697e836e2005
# ╠═981f2fa7-51dc-4cb1-b307-b620807e069a
# ╠═c68d16e8-fef3-422e-bdf8-e814e0d43047
# ╠═e97cc873-143b-4fef-8836-02276f665203
# ╟─fc16c6bc-14da-449b-913e-2dff6cc366d1
# ╠═7a5a4a75-d6f6-4cf3-87bd-c6eed32bde4c
# ╠═adefe3ea-955f-4518-8925-2a6e223f530a
# ╟─a43b75d7-d3af-48c5-9250-ee3dd41cd12d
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
# ╠═1a9da938-90a4-43e8-b00b-4672fa1c57c2
# ╟─ae8342ba-22d3-4497-a57e-7690dc25c105
# ╠═e3f21e00-6600-4fc4-923e-65e838cd0474
# ╠═35ab93f7-e79a-4092-b139-fa1088351ef2
# ╠═36c57ed0-41e6-438a-8650-0fea071393f5
# ╠═c5975c6f-96a4-4d72-8c2d-47ac8277cebc
# ╠═5f5940a2-f327-4989-9169-b23e8ec3a8d7
# ╠═352e6f3c-59d4-412d-b0bf-97fc220413c4
# ╟─b32825ac-6e3d-4308-8914-4a6ea8669ad1
# ╟─da5b6f22-6aa1-4f80-8071-2ed38d542ff8
# ╠═edd8eac7-4dc3-4300-8d8b-ee6c69b899ab
# ╠═c87e6c62-8f34-406a-9845-69bc2267d4a5
# ╠═e39c9d5c-1201-41d3-b96e-74dd92c9edc7
# ╠═db89866b-dde0-4ae8-a27b-e95f316743c6
# ╠═d166bf60-5863-4671-8031-776c56f5d62e
# ╟─f6b3c7e3-8ee0-4c93-9260-e19ca5a41a83
# ╠═356062c8-98d6-4669-a4d4-eeac27d333dd
# ╟─41a2a856-ca4d-474c-82bb-f731f52bda09
# ╠═0d3695b3-750b-42e5-9300-00b19bea3680
# ╠═22083ca4-e7ed-11eb-1011-dd7e7368840e
# ╠═5a6a1ff6-b73a-4c3a-95e9-fc3eef3750b4
