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

# ╔═╡ ab4bc97c-04e9-11ec-2d4c-ed0004bd628e
begin
	import Pkg; Pkg.activate("..")
end

# ╔═╡ 9029a3a9-0b87-49b4-af42-088f9d27d44f
using PlutoUI

# ╔═╡ af7baa3d-8df7-4bd2-b43e-6245e71b7874
using Plots

# ╔═╡ 59693d10-0a3e-4a9b-9c8f-0ea93e76f7dc
using Random

# ╔═╡ 1a298e17-2acc-47eb-a5a2-e79c1af2636e
using LinearAlgebra: norm

# ╔═╡ 60707e35-709e-4970-b9d6-c8d01fa6f286
using LowRankModels

# ╔═╡ 82fbb951-6972-4b78-8874-2095888f05e9
using Zygote

# ╔═╡ 2c3881cd-6b08-427b-b0ae-944b008fedfa
theme(:default, label=nothing, palette=:Paired_12)

# ╔═╡ 25f6a978-797f-4b24-9211-951f83b51322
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

# ╔═╡ e87d75e2-f51e-471b-ab1b-9570832629eb
sn = ingredients("../src/SerotoninNetworks.jl")

# ╔═╡ 568726fe-822e-4ce2-bb03-df231ad87b65
md"""
#### C-fos expression data
"""

# ╔═╡ 7b668925-72c6-41f2-a847-4a6eb0d5d852
begin
	_xyz = []
	for m in sn.MICE_IDS
		push!(_xyz, sn.load_cfos_data(m))
	end
	
	M = length(_xyz)
	
	"Loaded expression data from M = $M mice."
end

# ╔═╡ 443b7058-938f-457a-82aa-b9a76ff92da2
voxel_size = 100

# ╔═╡ 8b4ef428-48fa-4c20-a32a-a6206aab642b
begin
	_voxel_counts = []
	for coords_m in _xyz
		push!(_voxel_counts, sn.voxelize(coords_m, voxel_size))
	end
end

# ╔═╡ f9ef2cf4-993a-4243-9705-48f627216b9e
voxel_dims = size(first(_voxel_counts))

# ╔═╡ 8da004f1-cc5c-434e-a3c4-a3ed4ecbe9c5
C = hcat(reshape.(_voxel_counts, :)...);

# ╔═╡ 977475e1-b574-4320-961f-c083ab63ebdb
V = size(C, 1)

# ╔═╡ 0de7affc-9d68-41e6-86f7-9fe66610108c
md"""
#### Drug data
"""

# ╔═╡ a8331c31-1e84-4a35-91f1-7aa0dfb860d4
drugs = sn.get_drug_condition.(sn.MICE_IDS)

# ╔═╡ 8c4f650d-9737-470f-b8f1-99e928ad7fcf
D = maximum(drugs)

# ╔═╡ 5233575f-cd23-4427-98f4-5f94d1e15556
begin
	_, _syllable_df = sn.load_moseq_data()
	_syllable_summaries = sn.process_moseq_data(_syllable_df)
	
	B = maximum(_syllable_df.syllable) + 1
	
	X = zeros(B, M)
	for (m, ID) in enumerate(sn.MICE_IDS)
		X[:, m] .= _syllable_summaries[lstrip(ID,'0')];
	end
	
	"B = $B"
end

# ╔═╡ db376e65-997c-4d1a-a4bb-68e387cf66fc
md"""
## Part 1: Low-rank model of c-fos expression
"""

# ╔═╡ 25cd3128-3f81-4aec-979d-fe5981b5ffe1
λ = 1e-2

# ╔═╡ eb60e7c4-c9f2-4ce2-870e-85f5b990fa63
@bind z Slider(1:voxel_dims[3])

# ╔═╡ 75af6692-baa5-43b0-87d3-cdefffe7460f
"z = $z"

# ╔═╡ aaadcbdd-c8d2-4a5b-9963-8596a0c4ca30
md"""
## Model Specification

**Data.** Let $C \in\mathbb{R}^{V \times M}$ represent the c-fos expression data across $V$ voxels for each of $M$ mice, and let $X \in\mathbb{R}^{B \times M}$ represent the behavioural covariates.

**Model.** We posit that the c-fos expression pattern in each of the $V$ voxels is iid Poisson distributed conditioned on a reduced-rank representation of its behavioural covariates:

$$C \sim \mathbf{Poisson}(\exp\left( WHB\right))$$

-Let $H \in \mathbb{R}^{K \times B}$ be a matrix representing the correspondence between each of the behavioural covariates and reduced-rank factors. (Think of $H$ as an _embedding_.)

-Let $W \in \mathbb{R}^{V \times K}$ be a matrix mapping each of the reduced-rank factors back to voxel space. (Think of $W$ as a _basis_.)

We place a mean zero Laplace prior on both $H$ and $W$, hypothesizing that both the relationship between behavior and latent state and voxel and latent state are sparse:

$$W, H \sim \mathbf{Laplace}(1/\alpha)$$
"""

# ╔═╡ b44a0622-58aa-4335-a737-4565a817d765
md"""
## Inference

We will fit this model using MAP estimation.
The log probability of the data conditioned on $W, H$ is

$$\ell(W, H) = \log p(C \mid W, H) = \sum_{m, v} c_{mv} \log( \lambda_{mv} )  -\lambda_{mv} - \log(c_{mv}!),$$

where $\lambda_{mv} = \exp(\mu_{mv})$ and $\mu_{mv} = (WHB)_{mv}$. Removing constant terms, we have

$$\propto \sum_{m, v} c_{mv} \log( \lambda_{mv} ) - \lambda_{mv} = \sum_{m, v} c_{mv} \mu_{mv} - \exp(\mu_{mv})$$

(Working in log-space let's us directly consider the loss applied to the estimate $\mu = WHB$)

Similarly, the log-probability of the prior is

$$R(W, H) = \log p(W, H) \propto -\alpha \sum_{v, k} |w_{vk}| - \alpha \sum_{k, b} |h_{kb}|$$
"""

# ╔═╡ 81089bee-3ab5-46de-bcbd-23738f49978b
get_reg(α, W, H) = α * (sum(abs, W) + sum(abs, H))

# ╔═╡ 1b93af8e-689e-46d2-9992-888120b65abb
get_error(C, μ) = -(sum(C .* μ) - sum(exp, μ)) / length(C)

# ╔═╡ 511ba445-264e-4538-b37f-e5427c169269
get_loss(C, X, α, W, H) = get_error(C, W*H*X) + get_reg(α, W, H)

# ╔═╡ 7c30f9d4-a1ea-429f-b488-857bc84b6447
K = 5

# ╔═╡ 6978217d-94cd-417d-84d4-b14c5b375fc9
λH = λ * (M*V / (K*M))

# ╔═╡ 114def39-a711-49b1-a3b8-7c55ba9e4645
λW = λ * (M*V / (K*V))

# ╔═╡ ec681cbd-08bd-42da-b8f4-1c1849261979
begin
	Random.seed!(5)
	
	glrm = GLRM(C, L1Loss(), NonNegOneReg(λW), NonNegOneReg(λH), K)
	W_lr, H_lr, glrm_history = fit!(glrm)
end;

# ╔═╡ 0f4c12a4-ec90-4335-9eac-67ca3a7e51e4
"Relative abs deviation: $(norm(C - W_lr'H_lr, 1) / norm(C, 1))"

# ╔═╡ f3e06bc4-853d-4195-97bf-5aa9480fdd18
let
	subplts = []
	for k in 1:K
		push!(subplts, plot(H_lr[k, :], c=drugs, title="component $k", legend=false, lw=4))
	end
	plot!(subplts[end], xlabel="mouse")
	plot(subplts..., layout=(K, 1), size=(600, 600))
end

# ╔═╡ 99158a6d-e472-47be-b09f-1dcca6afcd2b
let
	subplts = []
	for k in 1:K
		plt = heatmap(reshape(W_lr[k, :], voxel_dims...)[:, :, z]', colorbar=false, yticks=nothing, xticks=nothing, title="k = $k")
		push!(subplts, plt)
	end
	
	plot(subplts...,)
end

# ╔═╡ e4f9bf6c-2a8d-4b49-b300-bd46fff49c51
α = 1e-4 * ((V*M) / (V*K + K*B))

# ╔═╡ babe23ec-51b5-484c-84c2-6b90db605a87
η = 0.1

# ╔═╡ fec3eb25-66f7-4297-b7de-bfa5a1b5b6be
begin
	println("\n\n\n\n")
	W = rand(V, K) / sqrt(V*K)
	H = randn(K, B) / sqrt(B*K)
	
	loss_hist = []
	grad_hist = []
	
	for iter in 1:300
		# Compute loss and gradient
		loss, back = Zygote.pullback((W, H) -> get_loss(C, X, α, W, H), W, H)
		dW, dH = back(1)
		
		# Update W, H
		@. W -= η*dW
		@. H -= η*dH
		
		# Record
		@show loss
		push!(loss_hist, loss)
		push!(grad_hist, sqrt(norm(dW)^2+norm(dH)^2))
	end
end

# ╔═╡ da3bb49f-0d01-48cb-82d0-cf6dda5c70fa
let
	subplts = []
	for k in 1:K
		plt = heatmap(reshape(W[:, k], voxel_dims...)[:, :, z]', colorbar=false, yticks=nothing, xticks=nothing, title="k = $k")
		push!(subplts, plt)
	end
	
	plot(subplts...,)
end

# ╔═╡ 2b0c42aa-5d12-4f09-bd26-d98fa1d068bd
"Relative abs deviation: $(norm(C - exp.(W*H*X), 1) / norm(C, 1))"

# ╔═╡ 5e18c63d-18c3-4633-a1c0-cf7962f6b31b
plot(loss_hist, lw=4, size=(600, 200))

# ╔═╡ e3a7efcb-a117-4cef-a6c5-0d0bb8cef4de
#plot(grad_hist, lw=4, yscale=:log10, size=(600, 200))

# ╔═╡ 2fa3d4ed-0c2d-4a29-a164-1f78b85f0d65
let
	subplts = []
	for k in 1:K
		push!(subplts, plot((H*X)[k, :], c=drugs, title="component $k", legend=false, yticks=nothing, lw=4))
	end
	plot!(subplts[end], xlabel="mouse")
	plot(subplts..., layout=(K, 1), size=(600, 600))
end

# ╔═╡ 130bf3b4-2ccd-42dc-8209-1dddf64cc2bd
md"""
#### TODO

- [ ] Data explained vs K
- [ ] C-fos heatmaps of components themselves
"""

# ╔═╡ dce88331-eb04-42cc-b57f-31999423ef7b
md"""
## Variance explained
"""

# ╔═╡ 379e5406-1d65-4764-94d5-8c72e1032f0b
function get_glrm_loss(k)
	loss = 0
	for seed in 1:5
		Random.seed!(seed)
		glrm = GLRM(C, L1Loss(), NonNegOneReg(λW), NonNegOneReg(λH), k)
		w, h, hist = fit!(glrm)
		loss += norm(w'h - C, 1) / norm(C, 1)
	end
	
	return loss / 5
end

# ╔═╡ d6b06291-df79-43e0-9d83-e4de33b1e78e
K_range = 1:10

# ╔═╡ 7c731804-cd36-4d12-8708-e6aeb4a41e56
glrm_losses = get_glrm_loss.(K_range)

# ╔═╡ ab28e7fe-7f60-4e4a-9b7a-42f1ee146912
plot(glrm_losses, lw=4, xlabel="number of components", ylabel="relative error")

# ╔═╡ Cell order:
# ╠═ab4bc97c-04e9-11ec-2d4c-ed0004bd628e
# ╠═9029a3a9-0b87-49b4-af42-088f9d27d44f
# ╠═af7baa3d-8df7-4bd2-b43e-6245e71b7874
# ╠═59693d10-0a3e-4a9b-9c8f-0ea93e76f7dc
# ╠═2c3881cd-6b08-427b-b0ae-944b008fedfa
# ╟─25f6a978-797f-4b24-9211-951f83b51322
# ╠═e87d75e2-f51e-471b-ab1b-9570832629eb
# ╟─568726fe-822e-4ce2-bb03-df231ad87b65
# ╠═7b668925-72c6-41f2-a847-4a6eb0d5d852
# ╠═443b7058-938f-457a-82aa-b9a76ff92da2
# ╟─f9ef2cf4-993a-4243-9705-48f627216b9e
# ╠═8b4ef428-48fa-4c20-a32a-a6206aab642b
# ╠═8da004f1-cc5c-434e-a3c4-a3ed4ecbe9c5
# ╠═977475e1-b574-4320-961f-c083ab63ebdb
# ╠═0de7affc-9d68-41e6-86f7-9fe66610108c
# ╠═a8331c31-1e84-4a35-91f1-7aa0dfb860d4
# ╠═8c4f650d-9737-470f-b8f1-99e928ad7fcf
# ╠═5233575f-cd23-4427-98f4-5f94d1e15556
# ╠═db376e65-997c-4d1a-a4bb-68e387cf66fc
# ╠═1a298e17-2acc-47eb-a5a2-e79c1af2636e
# ╠═60707e35-709e-4970-b9d6-c8d01fa6f286
# ╠═25cd3128-3f81-4aec-979d-fe5981b5ffe1
# ╠═6978217d-94cd-417d-84d4-b14c5b375fc9
# ╠═114def39-a711-49b1-a3b8-7c55ba9e4645
# ╠═ec681cbd-08bd-42da-b8f4-1c1849261979
# ╠═0f4c12a4-ec90-4335-9eac-67ca3a7e51e4
# ╠═f3e06bc4-853d-4195-97bf-5aa9480fdd18
# ╟─99158a6d-e472-47be-b09f-1dcca6afcd2b
# ╟─eb60e7c4-c9f2-4ce2-870e-85f5b990fa63
# ╟─75af6692-baa5-43b0-87d3-cdefffe7460f
# ╠═da3bb49f-0d01-48cb-82d0-cf6dda5c70fa
# ╟─aaadcbdd-c8d2-4a5b-9963-8596a0c4ca30
# ╟─b44a0622-58aa-4335-a737-4565a817d765
# ╠═82fbb951-6972-4b78-8874-2095888f05e9
# ╠═81089bee-3ab5-46de-bcbd-23738f49978b
# ╠═1b93af8e-689e-46d2-9992-888120b65abb
# ╠═511ba445-264e-4538-b37f-e5427c169269
# ╠═7c30f9d4-a1ea-429f-b488-857bc84b6447
# ╠═e4f9bf6c-2a8d-4b49-b300-bd46fff49c51
# ╠═babe23ec-51b5-484c-84c2-6b90db605a87
# ╠═fec3eb25-66f7-4297-b7de-bfa5a1b5b6be
# ╠═2b0c42aa-5d12-4f09-bd26-d98fa1d068bd
# ╠═5e18c63d-18c3-4633-a1c0-cf7962f6b31b
# ╠═e3a7efcb-a117-4cef-a6c5-0d0bb8cef4de
# ╠═2fa3d4ed-0c2d-4a29-a164-1f78b85f0d65
# ╠═130bf3b4-2ccd-42dc-8209-1dddf64cc2bd
# ╟─dce88331-eb04-42cc-b57f-31999423ef7b
# ╟─379e5406-1d65-4764-94d5-8c72e1032f0b
# ╠═d6b06291-df79-43e0-9d83-e4de33b1e78e
# ╠═7c731804-cd36-4d12-8708-e6aeb4a41e56
# ╠═ab28e7fe-7f60-4e4a-9b7a-42f1ee146912
