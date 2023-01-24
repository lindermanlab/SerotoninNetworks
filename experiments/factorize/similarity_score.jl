### A Pluto.jl notebook ###
# v0.19.12

using Markdown
using InteractiveUtils

# ╔═╡ c2feaa73-a97f-46bb-96cf-dcddc7715567
using Pkg; Pkg.activate("../../dev")

# ╔═╡ 39986490-8e99-42af-a75d-7e3d563dcbee
using BSON

# ╔═╡ 98818cdf-cf30-4365-8663-fcc812e43bd4
using LinearAlgebra

# ╔═╡ e3f41fc3-1b37-4451-a8f5-a52402aa8ef4
using StatsBase: mean, median

# ╔═╡ 6555b292-0421-4a6b-b690-71a0cd399f69
using CairoMakie

# ╔═╡ 3c09e998-691e-11ed-0f89-491f5a4bca92
md"""
# Similarity scores

This notebook loads 5 runs of the fos decomp, the behav decomp, and the joint decomp, and computes their similarity scores following https://pyramidal.stanford.edu/publications/Williams2018_Neuron.pdf
"""

# ╔═╡ 56388544-97b8-4e7d-b2eb-75d4c56887e7
md"""
## Fos similarity
"""

# ╔═╡ ec4f9364-9751-47fa-afc5-aefa4a92a415
begin
	fos_dict = Dict()
	fos_dict[0] = BSON.load("../../data/factor_results_only_fos_k_15.bson"); nothing
	for i in 1:5
		fos_dict[i] = BSON.load("../../data/factor_results_only_fos_k_15_seed_$(i).bson"); nothing
	end
end

# ╔═╡ 80922483-4492-4df3-9fc9-d26db56128f9
md"""
Step 1 for fos similarity: choose the decomposition with the best drug classification accuracy
"""

# ╔═╡ 55161071-e8f5-48af-9372-3fee9af1f337
begin
	# input: dictionary of decomps
	# output: the decomp with the best drg_clf_acc
	function get_best_decomp(dict)
		n = length(dict)
		keys = (1:n) .- 1
		acc_list = [dict[k][:drg_clf_acc] for k in keys]
		return argmax(acc_list) - 1
	end
end

# ╔═╡ a17620c4-e1ba-45d0-a174-f5a5b11b89b2
# we see that seed 1 gives the best accuracy
get_best_decomp(fos_dict)

# ╔═╡ 81b96286-6826-4d8d-a80d-907e52999963
begin
	# input: a 2d array
	# output: a list with the l2 norms of the columns of the input array
	function get_col_norms(array)
		(h,w) = size(array)
		col_norms = [norm(array[:, c]) for c in 1:w]
		return col_norms
	end
end

# ╔═╡ 351c2292-f5fd-46c5-aa79-9c8f3ee08e54
begin
	# divide every column by the corresponding entry in a list
	function col_divide(array, list)
		(h,w) = size(array)
		b = copy(array)
		for c in 1:w
			b[:, c] = array[:, c] / list[c]
		end
		return b
	end
end

# ╔═╡ 5ae16d9b-8e48-48ea-a607-0a66aebca2f5
begin
	# Input: a fos decomposition
	# Output: the Ws and Hs of the fos decomposition with factors l2 normalized
	# Ls (the normalization constants)
	# ordered in terms of normalization constants (the Ls)
	function prep_fos_sim(decomp)
		W = decomp[1]
		H = decomp[2]
		W_cols = get_col_norms(W)
		H_cols = get_col_norms(H)
		W = col_divide(W, W_cols)
		H = col_divide(H, H_cols)
		L = W_cols .* H_cols
		p = sortperm(L, rev=true)
		return Dict(
			:W => W[:,p],
			:H => H[:, p],
			:L => L[p]
		)
	end
end

# ╔═╡ 62d244a0-dd67-4582-83ad-700230182a68
begin
	# if the two decompositions are already ordered
	# this function computes the similarity score
	function compute_fos_sim_ordered(W0, H0, L0, W, H, L)
		w_prods = diag(transpose(W0) * W)
		h_prods = diag(transpose(H0) * H)
		l_term = 1 .- (abs.(L0 - L) ./ max.(L0, L))
		return(mean(l_term .* w_prods .* h_prods))
	end
end

# ╔═╡ e5e79739-30c9-4c36-a62b-3a142f77850d
begin
	# Inputs:
		# reference factors w0, h0, l0
		# other factors: W, H, L
	# Outputs: 
		# gives the factors in the other factors which has best similarity to ref
	function find_closest_factors(w0, h0, l0, W, H, L)
		w_prods = transpose(w0) * W
		h_prods = transpose(h0) * H
		l_terms = 1 .- (abs.(l0 .- L) ./ max.(l0, L))
		sim_scores = diag(w_prods .* h_prods .* l_terms)
		return sortperm(sim_scores, rev=true)
	end
end

# ╔═╡ 0af6e14e-78f4-4c39-938e-c25275daaaed
begin
	function get_factor_order(W0, H0, L0, W, H, L)
		new_order = []
		for i in 1:15
			closest_factors = find_closest_factors(W0[:, i], H0[:, i], L0[i], W, H, L)
			k = closest_factors[findfirst(x -> x ∉ new_order, closest_factors)]
			push!(new_order,k)
		end
		return(new_order)
	end
end

# ╔═╡ 83b3b4f1-0432-4dd0-b1d4-b684c3c8ff56
begin
	function compute_fos_sim(ref, other)
		W0 = ref[:W]
		H0 = ref[:H]
		L0 = ref[:L]
		W = other[:W]
		H = other[:H]
		L = other[:L]
		p = get_factor_order(W0, H0, L0, W, H, L)
		return compute_fos_sim_ordered(W0, H0, L0, W[:, p], H[:, p], L[p])
	end
end

# ╔═╡ e6c0e045-7251-4b1f-bea5-c33a67e29f51
# probably not good...
begin
	ref = prep_fos_sim(fos_dict[1][:θ])
	other = prep_fos_sim(fos_dict[5][:θ])
	compute_fos_sim(ref, other)
end

# ╔═╡ Cell order:
# ╟─3c09e998-691e-11ed-0f89-491f5a4bca92
# ╠═c2feaa73-a97f-46bb-96cf-dcddc7715567
# ╠═39986490-8e99-42af-a75d-7e3d563dcbee
# ╠═98818cdf-cf30-4365-8663-fcc812e43bd4
# ╠═e3f41fc3-1b37-4451-a8f5-a52402aa8ef4
# ╠═6555b292-0421-4a6b-b690-71a0cd399f69
# ╟─56388544-97b8-4e7d-b2eb-75d4c56887e7
# ╠═ec4f9364-9751-47fa-afc5-aefa4a92a415
# ╟─80922483-4492-4df3-9fc9-d26db56128f9
# ╠═55161071-e8f5-48af-9372-3fee9af1f337
# ╠═a17620c4-e1ba-45d0-a174-f5a5b11b89b2
# ╠═81b96286-6826-4d8d-a80d-907e52999963
# ╠═351c2292-f5fd-46c5-aa79-9c8f3ee08e54
# ╠═5ae16d9b-8e48-48ea-a607-0a66aebca2f5
# ╠═62d244a0-dd67-4582-83ad-700230182a68
# ╠═e5e79739-30c9-4c36-a62b-3a142f77850d
# ╠═0af6e14e-78f4-4c39-938e-c25275daaaed
# ╠═83b3b4f1-0432-4dd0-b1d4-b684c3c8ff56
# ╠═e6c0e045-7251-4b1f-bea5-c33a67e29f51
