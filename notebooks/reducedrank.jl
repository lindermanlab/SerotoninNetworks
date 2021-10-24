### A Pluto.jl notebook ###
# v0.16.1

using Markdown
using InteractiveUtils

# ╔═╡ ab4bc97c-04e9-11ec-2d4c-ed0004bd628e
begin
	import Pkg; Pkg.activate("..")
	using SpecialFunctions
	using Flux
	using LinearAlgebra
	using Distributions
	using PlutoUI
	using Plots
end

# ╔═╡ 27335401-a1e1-4a30-9414-34778d4e0cde
using Distributions: Bernoulli

# ╔═╡ 8c389453-47f6-419e-b566-17b53d6ac371
using SpecialFunctions: gamma

# ╔═╡ aaadcbdd-c8d2-4a5b-9963-8596a0c4ca30
md"""
## Model Specification

**Data** In this model, we aim to connect the c-fos expression data to the behavioural data for our population of mice. Specifically, let $Y\in\mathbb{R}^{M \times V}$ represent the c-fos expression data across $V$ voxels for each of $M$ mice, and let $X\in\mathbb{R}^{M \times N}$ represent the behavioural covariates.

**Model** We posit that the c-fos expression pattern in each of the $V$ voxels is iid Poisson distributed conditioned on a reduced-rank representation of its behavioural covariates:

$$Y \sim \text{Pois}(\exp[{XBC}])$$

* Let $B \in \mathbb{R}^{N\times K}$ be a sparse matrix representing the correspondence between each of the behavioural covariates and reduced-rank factors. We draw $B$ from a spike-and-slab prior that is essentially a mixture of a Gamma (the "slab") and a delta-dirac ("spike") centered at zero: $B_{ij}^B\sim \theta_{ij} \cdot \text{Gamma}(\alpha,\beta) + (1-\theta_{ij}^B) \cdot \delta(b_{ij})$. Here, $\theta_{ij}^B$ represents the parameterization of the Bernouilli prior on the spike-and-slab formulation for $B$

* Let $C \in \mathbb{R}^{K\times V}$ be a sparse matrix mapping each of the reduced-rank factors back to voxel space. $C$ is also drawn from a spike-and-slab prior: $C_{ij}\sim \theta_{ij}^C \cdot \text{Gamma}(\mu,\nu) + (1-\theta_{ij}^C) \cdot \delta(c_{ij})$. Here, as above, $\theta_{ij}^C$ represents the parameterization of the Bernouilli prior on the spike-and-slab formulation for $C$

"""

# ╔═╡ b44a0622-58aa-4335-a737-4565a817d765
md"""
## Inference

We will fit this model by alternating between MAP estimation (for updating the parameters $θ_B, θ_C, α, \beta, \mu,$ and $\nu$), and Gibbs sampling (for updating $B$ and $C$). The steps are described in more detail below:


1. **MAP Estimation**: We begin by deriving the log posterior distribution over the set of parameters, denoted by $\Theta$. We can then maximize for $θ_B, θ_C, α, \beta, \mu,$ and $\nu$ using gradient descent. 

```math
\begin{align}
\log p(\Theta|Y) &= \log p(Y|\Theta) + \log(\Theta)\\
&= \sum_i \log p(y_i | B,C) + \sum_{i,j}\log p(B_{i,j}|\theta_{i,j}^B, \alpha, \beta)+
\sum_{i,j}\log p(C_{i,j}|\theta_{i,j}^C, \mu, \nu)\\
&= \sum_i \log\left[\text{Pois} (y_i | [\exp\{X^T BC\}]_i)\right] \\
&\quad\quad\quad+\sum_{i,j}\log\left[\theta_{ij}^B \cdot \text{Gamma}(b_{ij}|\alpha,\beta) + (1-\theta_{ij}^B) \cdot \delta(b_{ij})\right] \\
&\quad\quad\quad\quad\quad\quad+\sum_{i,j}\log\left[\theta_{ij}^C \cdot \text{Gamma}(c_{ij}|\mu,\nu) + (1-\theta_{ij}^C) \cdot \delta(c_{ij})\right]
\end{align}
```

2. **Gibbs Sampling**: Next, we sample $B$ and $C$ conditioned on the data, $Y$, and the parameters, $\Theta$. We note that each element of $B$ and $C$ can be sampled independently of the rest. Without loss of generality, consider the Gibbs update for $B_{ij}$. We have:

```math
\begin{align}
\log p(B_{ij}=b_{ij}|\Theta, Y) &= \frac{p(B_{ij}=b_{ij},\Theta, Y)}{p(\Theta, Y)}\\
&\propto p(B_{ij}=b_{ij},\Theta, Y)\\
&= p(Y|B_{ij}=b_{ij},\Theta)\cdot p(B_{ij}=b_{ij}|\Theta)\cdot p(\Theta)\\
&\propto p(Y|B_{ij}=b_{ij},\Theta)\cdot p(B_{ij}=b_{ij}|\Theta)
\end{align}
```


"""

# ╔═╡ b2747557-b4e7-4294-885e-499ca1637257
Distributions.Bernoulli

# ╔═╡ 9df30205-9c3c-4a6f-ab15-e3c0c1361390
function sample_spike_and_slab(θ, α, β)
	dim1, dim2 = size(θ)
	D_θ = Bernoulli.(θ)
	D_Γ = reshape([Gamma(α,1/β) for i in 1:dim1*dim2],(dim1,dim2))	
	rand.(D_θ) .* rand.(D_Γ)
end

# ╔═╡ 1bf47231-196e-451c-b0d5-7ca5a2718790
function gamma_pdf(k,θ,x)
	if x<0
		return 0
	else
		return 1/(gamma(k)*θ^k)*x^(k-1)*exp(-x/θ)
	end
end

# ╔═╡ c86fd6b0-952a-4190-9a6c-3e78398b4f9e
function poisson_pdf(k,λ)
	λ^k*exp(-λ)/factorial(k)
end

# ╔═╡ 20d02669-03ca-4274-87a4-c552d686cac5
function spike_and_slab_prob(x,θ,α,β)
	if x == 0
	 	return 1-θ
	end
	return θ*gamma_pdf(α,1/β,x)
end;

# ╔═╡ 63687f09-f4f8-4431-8a0b-752fe2f07080
function logprob(X,Y,B,C,Θ,θ_B,θ_C)
	α,β,μ,ν = Θ
  	λ = exp.((X'*B)*C)
  	logprob_pois = log.(poisson_pdf.(Y,λ))
  	logprob_B = log.(spike_and_slab_prob.(B,θ_B,α,β))
  	logprob_C = log.(spike_and_slab_prob.(C,θ_C,μ,ν))
  	logprob = sum(logprob_pois) + sum(logprob_B) + sum(logprob_C)
	logprob = -logprob
end

# ╔═╡ 1fd6281e-7b74-436a-88e1-31723b360adf
begin
	#specify the dimensions
	M = 20                              # Number of mice
	V = 50                              # Voxel dimension
	N = 10                              # Dimension of behavioural covariates
	K = 3 								# Reduced rank dimension
	
	#parameters
	α_true = 1
	β_true = 10
	μ_true = 1
	ν_true = 10
	Θ_true = [α_true,β_true,μ_true,ν_true]
	θ_B_true = rand(N,K)
	θ_C_true = rand(K,V)
	
	#sample 
	B_true = sample_spike_and_slab(θ_B_true, α_true, β_true)
	C_true = sample_spike_and_slab(θ_C_true, μ_true, ν_true)
	
	#random data
	X = rand(N,M)
	
	#generate synthetic data
	λ_true = exp.((X'*B_true)*C_true)
	Y = rand.(Poisson.(λ_true))
	
	logprob(X,Y,B_true,C_true,Θ_true,θ_B_true,θ_C_true)
end

# ╔═╡ 5ab0669d-e9dc-441c-86ab-7e57002d4063
function loglike(X,Y,B,C)
	λ = exp.((X'*B)*C)
	likes = poisson_pdf.(Y,λ)
	sum(log.(likes))
end

# ╔═╡ ff88c14c-8dba-4452-a47b-95b84336cf12
function make_indices(M)
	dim1, dim2 = size(M)
	indx = []
	for i in 1:dim1
		for j in 1:dim2
			push!(indx,(i,j))
		end
	end
	return indx
end

# ╔═╡ 21b85ae2-4509-47df-93c7-ba83186a211b
function update_regressors(X,Y,B,C,Θ,θ_B,θ_C)
	
	function sample_categorical(probs, i, j)
		probs .+= -minimum(probs) #to avoid underflow
		probs = exp.(probs)
		sample = rand(Categorical(probs./sum(probs)))
	end
	
	#perform Gibbs sampling on each index in parallel
	function gibbs_sample_B((i,j))
		
		function compute_probs_B(b_ij)
			B_mod = copy(B)
			B_mod[i,j] = b_ij
			ll_prob = loglike(X,Y,B_mod,C)
			ss_prob = log(spike_and_slab_prob(b_ij,θ_B[i,j],Θ[1],Θ[2])+eps())
			return ll_prob+ss_prob
		end
		
		probs = compute_probs_B.(candidate_ijs)
		sample = sample_categorical(probs, i, j)
		
		return candidate_ijs[sample]
	end
	
	function gibbs_sample_C((i,j))
		
		function compute_probs_C(c_ij)
			C_mod = copy(C)
			C_mod[i,j] = c_ij
			ll_prob = loglike(X,Y,B,C_mod)
			ss_prob = log(spike_and_slab_prob(c_ij,θ_C[i,j],Θ[3],Θ[4])+eps())
			return ll_prob+ss_prob
		end
		
		probs = compute_probs_C.(candidate_ijs)
		sample = sample_categorical(probs, i, j)
		
		return candidate_ijs[sample]
	end
	
	#to vectorize, make a list of all indices in B and C
	B_indices = make_indices(B)
	C_indices = make_indices(C)
	candidate_ijs = range(0, stop=1, length=10)
	B_new = gibbs_sample_B.(B_indices)
	C_new = gibbs_sample_C.(C_indices)
	
	return reshape(B_new,size(B)), reshape(C_new,size(C))
end	

# ╔═╡ 7e16a5ff-bae5-4004-be12-61acdbaa38ce
begin
	α = α_true
	β = β_true
	μ = μ_true
	ν = ν_true
	Θ = [1, 15, 1, 15]#[α,β,μ,ν]
	θ_B = θ_B_true#0.5.*ones(N,K)
	θ_C = θ_C_true#0.5.*ones(K,V)
	B = sample_spike_and_slab(θ_B, α, β)
	C = sample_spike_and_slab(θ_C, μ, ν)
	
 	#descent params
	n_iter = 100
 	η = 0.001
	ll = []
	Θ_loss = []
	B_loss = []
	C_loss = []
	
	println(" ")
	println("Training")
	
   	for i in 1:n_iter
		#declare global variables
		global Θ
		global θ_B
		global θ_C
		global B
		global C
 		
		#calculate loss
		push!(ll, logprob(X,Y,B,C,Θ,θ_B,θ_C))
		push!(Θ_loss, norm(Θ-Θ_true))
		push!(B_loss, norm(B_true - B))
		push!(C_loss, norm(C_true - C))
		
		println("Iter ", i, " logprob: ", ll[end])
		
		#compute gradients
  		gs = gradient(() -> logprob(X,Y,B,C,Θ,θ_B,θ_C), Flux.params(Θ,θ_B,θ_C))
		
  		#update parameters 
		println("gs ", gs[Θ])
		Θ = Θ - (η .* gs[Θ])	
		θ_B = θ_B - η .* gs[θ_B]
		θ_C = θ_C - η .* gs[θ_C]
		
		#clip θ_B and θ_C
		clamp!(θ_B,0,1)
		clamp!(θ_C,0,1)
		
		#draw new samples
		B, C = update_regressors(X,Y,B,C,Θ,θ_B,θ_C)
	
  	end
end

# ╔═╡ c1c57525-82bf-4be9-8ca8-6447439c1cb2
plot(1:length(ll), ll)

# ╔═╡ dc0723e8-10ce-4990-9c44-533c95a47bba
plot(1:length(Θ_loss),Θ_loss)

# ╔═╡ da51b398-f273-48fb-8850-67991d667654
plot(1:length(B_loss), B_loss)

# ╔═╡ 2a7cc2ee-fb56-4bfc-b9cc-a34292ef5ed3
plot(1:length(C_loss), C_loss)

# ╔═╡ Cell order:
# ╠═ab4bc97c-04e9-11ec-2d4c-ed0004bd628e
# ╟─aaadcbdd-c8d2-4a5b-9963-8596a0c4ca30
# ╟─b44a0622-58aa-4335-a737-4565a817d765
# ╠═b2747557-b4e7-4294-885e-499ca1637257
# ╠═27335401-a1e1-4a30-9414-34778d4e0cde
# ╠═8c389453-47f6-419e-b566-17b53d6ac371
# ╠═1fd6281e-7b74-436a-88e1-31723b360adf
# ╠═9df30205-9c3c-4a6f-ab15-e3c0c1361390
# ╠═1bf47231-196e-451c-b0d5-7ca5a2718790
# ╠═c86fd6b0-952a-4190-9a6c-3e78398b4f9e
# ╠═20d02669-03ca-4274-87a4-c552d686cac5
# ╠═63687f09-f4f8-4431-8a0b-752fe2f07080
# ╠═5ab0669d-e9dc-441c-86ab-7e57002d4063
# ╠═ff88c14c-8dba-4452-a47b-95b84336cf12
# ╠═21b85ae2-4509-47df-93c7-ba83186a211b
# ╠═7e16a5ff-bae5-4004-be12-61acdbaa38ce
# ╠═c1c57525-82bf-4be9-8ca8-6447439c1cb2
# ╠═dc0723e8-10ce-4990-9c44-533c95a47bba
# ╠═da51b398-f273-48fb-8850-67991d667654
# ╠═2a7cc2ee-fb56-4bfc-b9cc-a34292ef5ed3
