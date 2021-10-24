### A Pluto.jl notebook ###
# v0.16.1

using Markdown
using InteractiveUtils

# ╔═╡ 21becf48-26e9-11ec-12b5-8f92b7eb06ad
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
	
	using TensorDecompositions
	using MultivariateStats
	using Einsum
	using Distributions: Normal, Uniform
end

# ╔═╡ 8de28a97-e913-4516-880e-9df6bc481dff
md"""
## Load Data
"""

# ╔═╡ 262eb1b6-16c8-469b-a755-b05aea1fa0ef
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

# ╔═╡ 43e0ac54-541b-4ed1-844b-46bf26af6af0
sn = ingredients("../src/SerotoninNetworks.jl")

# ╔═╡ d0983b87-3508-4b47-a357-120315acb4dd
theme(:default, label=nothing, palette=:Paired_12)

# ╔═╡ 949501e7-4961-4168-8e1b-3dcd5f78ab6e
drug_labels = sn.get_drug_condition.(sn.MICE_IDS)

# ╔═╡ 82c5bb20-ff54-4d02-a780-c87c51cf7b28
moseq_df, syllable_df = sn.load_moseq_data();

# ╔═╡ 9e68b8de-40ea-4db0-b996-fce868760c61
syllable_summary = sn.get_syllable_summary(syllable_df);

# ╔═╡ 00a844c3-1f1e-4c62-a8e4-7662f0b89739
num_moseq_states = length(syllable_summary["1"])

# ╔═╡ a475f230-d058-40cd-9b97-b85d50a83976
md"""
## Make design matrix
"""

# ╔═╡ 5ff13760-bcb0-4d14-a9db-58d358f3cbbd
begin
	# relevant dimensions
	M = length(unique(moseq_df.SubjectName))
	K = 3 #number of epochs
	B = num_moseq_states
end;

# ╔═╡ bd4df36d-fb9c-4a9f-bdfe-ec7c87295cf1
function state_distribution(syllable_list, num_states)
	counts = zeros(num_states)
	for i in 1:num_states
		counts[i] = count(x->(x==i), syllable_list)
	end
	counts/sum(counts)
end

# ╔═╡ 84b3c239-e34a-44db-8c29-206a0af11a18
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

# ╔═╡ e1ccff07-1654-49cf-9a95-7d6652c5f158
mouse_map = make_mouse_map();

# ╔═╡ 6bdc70ba-8c45-4cef-b546-279d05f0a159
is_mouse(m, name, session) = (mouse_map[lstrip(m, '0')] == (name, session))

# ╔═╡ f5f9751a-f607-46ed-b11b-0d6eb297d9e9
(mouse_map[lstrip("001", '0')] == (moseq_df.SubjectName, moseq_df.SessionName))

# ╔═╡ 39331d20-54d0-4ecb-b37e-9cb876651579
begin
	mouse_dfs = []
	for m in 1:M
		
		is_mouse_m = r -> is_mouse(sn.MICE_IDS[m], r.SubjectName, r.SessionName)
		m_df = dropmissing(filter(is_mouse_m, moseq_df))

		push!(mouse_dfs, m_df)
	end
end

# ╔═╡ 75054684-2ec5-4a32-9d80-fd4f8f840b3a
begin
	
	#for each mouse, get the syllable summary
	syllable_summary_dark0 = zeros(M,num_moseq_states+1)
	syllable_summary_light = zeros(M,num_moseq_states+1)
	syllable_summary_dark1 = zeros(M,num_moseq_states+1)
	
	for (i,m_df) in enumerate(mouse_dfs)
		
		sylls = copy(m_df[!,"labels (usage sort)"])
		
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

# ╔═╡ f1b6839b-9ccf-47bd-b1f0-5f9eb8603b80
begin
	# General function for splitting up the dataframes based on indices 
	num_epochs = 3
	X = zeros(M,num_moseq_states+1,num_epochs)
end;

# ╔═╡ e896f6c2-b9c5-4a7f-bd12-b8a791b58538
begin
	X_dark1 = copy(syllable_summary_dark0[:,1:end-1])'
	X_light = copy(syllable_summary_light[:,1:end-1])'
	X_dark2 = copy(syllable_summary_dark1[:,1:end-1])'
end;

# ╔═╡ bf7596ae-4452-4094-98f6-98c0bdf8906d
begin
	X_3D = zeros(M,B,K)
	X_3D[:,:,1] = X_dark1'
	X_3D[:,:,2] = X_light'
	X_3D[:,:,3] = X_dark2'
end;

# ╔═╡ fc0f274c-f4c6-43bf-85ad-3bb47b3e20fa
md"""
# Decompositions
"""

# ╔═╡ b5a56158-102a-4f9d-966e-4ec562e4d152
# set the rank
R = 3

# ╔═╡ ba3df219-a876-4e98-a905-48f80dfdd395
md"""
## Matrix Decomposition
"""

# ╔═╡ 814e11e3-7445-4651-a338-17f967562b3d
function PCA(X::AbstractArray;num_pcs::Int=15)
	SVD = svd(X)
	#take only the first num_pcs
	U = SVD.U[:,1:num_pcs]
	S = SVD.S[1:num_pcs]
	V = SVD.V[:,1:num_pcs]
	return U, diagm(S)*V'
end

# ╔═╡ ffd72fbf-84f5-41d9-838c-1d805e095822
X_2D = vcat(X_dark1',X_light',X_dark2');

# ╔═╡ f4c13c44-ccbc-4e98-9e7f-d01f9db8acd8
begin
	U,VT = PCA(X_2D,num_pcs=R)
end;

# ╔═╡ 0e69fb6d-1b6e-44df-80a2-37bcdc3fdf6b
#do a parameter sweep and figure out if there's an elbow
begin
	error_PCA = []
	for r in 1:M*K
		U,VT = PCA(X_2D,num_pcs=r)
		push!(error_PCA,LinearAlgebra.norm(X_2D - U*VT))
	end
end

# ╔═╡ fa773826-3820-497e-abfc-2e65e220dca6
plot(1:length(error_PCA), error_PCA)

# ╔═╡ b0663e17-0d4c-4ae6-af3d-4c66929c0cf7
md"""
## Tensor Decomposition
"""

# ╔═╡ a944379d-565c-4d4d-a6ce-6780b62a040e
begin
	error_TCA = []
	for r in 1:K
		TD = TensorDecompositions.nncp(X_3D, r; tol=1e-4, maxiter=100, compute_error=false, verbose=true);
		Mr, Br, Kr = TD.factors
		#einsum tensor reconstruction
		@einsum X̂[m,b,k] := Mr[m,r]*Br[b,r]*Kr[k,r]
		#compute reconstruction error
		push!(error_TCA,LinearAlgebra.norm(X_3D-X̂))
	end
end

# ╔═╡ 7e65aef6-fb76-4a0b-bd01-1ad21d13ee22
plot(1:length(error_TCA), error_TCA)

# ╔═╡ 66dd10de-b97d-4518-8a11-1ba7de1ed69a
md"""
## Tensor Decomposition with masking
"""

# ╔═╡ a23ef5e2-72e9-4db8-994a-b79e839e4ee9
#randomly zero out some elements of the matrix 
begin
	mask = trues(size(X_3D))
	for i in rand(1:M,ceil(Int64,M*0.1))
		for j in rand(1:B,ceil(Int64,B*0.1))
			for k in rand(1:K,ceil(Int64,K*0.1))
				mask[i,j,k] = false
			end
		end
	end
end

# ╔═╡ 7e7e0233-8ae5-4f1f-9d3d-79697c71d958
begin
	mutable struct KruskalTensor
		shape
		rank
		factors
	end
	
	function KruskalTensor(shape,rank::Int,init::String="gaussian",
			initialize_factors::Bool=true)
		#Randomly initialize r factors and put them into a list
		nmodes = length(shape)
		factors = []
		
		if initialize_factors
			for r in 1:rank
				factors_r = []
				for mode in shape
					if init=="gaussian"
						push!(factors_r, rand(Normal(), mode))
					elseif init=="uniform"
						push!(factors_r, rand(Uniform(), mode))
					end
				end
				push!(factors,factors_r)
			end
		end
		
		return KruskalTensor(shape,rank,factors)
	end
	
	function initialize_factor_matrices(X::Array{},rank::Int,init::String="gaussian")
		return KruskalTensor(size(X),rank,init)
	end
end

# ╔═╡ 22d346b1-38d5-41b4-9d34-40f172b61337
KT = initialize_factor_matrices(X_3D,3,"gaussian")

# ╔═╡ a66c06b6-4b5d-431f-9a17-4cad89f7f264
#making our own matrix decomposition 
function ncp_hals(X::Array{},rank::Int,init::String="gaussian",n_iter::Int=100,
    mask::Array{}=nothing,skip_modes::Array{Int,1}=[],negative_modes::Array{}=[])
    
	# Apply the mask
	if !isnothing(mask)
        X = copy(X)
		X[~mask] = mean(X[mask])
    end
	
	ndims = length(size(X_3D))
	
	# Apply checks
	@assert ndims >= 3
	@assert rank > minimum(size(X_3D))
	
	# Initialize problem
	KT = initialize_factor_matrices(X,rank,"gaussian")
	
	# Store dimensions
	normX = norm(X)
	
	# TODO: iterate until convergence has been reached
	for iter in n_iter
		# Iterate over all modes
		for n in 1:ndims
			
			# We can skip some modes if we wish
			if n in skip_modes
				continue
			end
			
			# Select all components except U_n
            components = [U[j] for j in 1:ndims if j != n]
			
			# compute the N-1 gram matrices
            
			
		end
		
	end
	
end

# ╔═╡ Cell order:
# ╟─8de28a97-e913-4516-880e-9df6bc481dff
# ╟─262eb1b6-16c8-469b-a755-b05aea1fa0ef
# ╠═21becf48-26e9-11ec-12b5-8f92b7eb06ad
# ╠═43e0ac54-541b-4ed1-844b-46bf26af6af0
# ╠═d0983b87-3508-4b47-a357-120315acb4dd
# ╠═949501e7-4961-4168-8e1b-3dcd5f78ab6e
# ╠═82c5bb20-ff54-4d02-a780-c87c51cf7b28
# ╠═9e68b8de-40ea-4db0-b996-fce868760c61
# ╠═00a844c3-1f1e-4c62-a8e4-7662f0b89739
# ╟─a475f230-d058-40cd-9b97-b85d50a83976
# ╠═5ff13760-bcb0-4d14-a9db-58d358f3cbbd
# ╠═bd4df36d-fb9c-4a9f-bdfe-ec7c87295cf1
# ╠═84b3c239-e34a-44db-8c29-206a0af11a18
# ╠═6bdc70ba-8c45-4cef-b546-279d05f0a159
# ╠═f5f9751a-f607-46ed-b11b-0d6eb297d9e9
# ╠═e1ccff07-1654-49cf-9a95-7d6652c5f158
# ╠═39331d20-54d0-4ecb-b37e-9cb876651579
# ╠═75054684-2ec5-4a32-9d80-fd4f8f840b3a
# ╠═f1b6839b-9ccf-47bd-b1f0-5f9eb8603b80
# ╠═e896f6c2-b9c5-4a7f-bd12-b8a791b58538
# ╠═bf7596ae-4452-4094-98f6-98c0bdf8906d
# ╟─fc0f274c-f4c6-43bf-85ad-3bb47b3e20fa
# ╠═b5a56158-102a-4f9d-966e-4ec562e4d152
# ╟─ba3df219-a876-4e98-a905-48f80dfdd395
# ╟─814e11e3-7445-4651-a338-17f967562b3d
# ╠═ffd72fbf-84f5-41d9-838c-1d805e095822
# ╠═f4c13c44-ccbc-4e98-9e7f-d01f9db8acd8
# ╠═0e69fb6d-1b6e-44df-80a2-37bcdc3fdf6b
# ╠═fa773826-3820-497e-abfc-2e65e220dca6
# ╟─b0663e17-0d4c-4ae6-af3d-4c66929c0cf7
# ╠═a944379d-565c-4d4d-a6ce-6780b62a040e
# ╠═7e65aef6-fb76-4a0b-bd01-1ad21d13ee22
# ╟─66dd10de-b97d-4518-8a11-1ba7de1ed69a
# ╠═a23ef5e2-72e9-4db8-994a-b79e839e4ee9
# ╠═7e7e0233-8ae5-4f1f-9d3d-79697c71d958
# ╠═22d346b1-38d5-41b4-9d34-40f172b61337
# ╠═a66c06b6-4b5d-431f-9a17-4cad89f7f264
