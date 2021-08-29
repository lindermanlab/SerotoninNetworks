### A Pluto.jl notebook ###
# v0.15.1

using Markdown
using InteractiveUtils

# ╔═╡ ed5d6df8-088f-11ec-1700-2dd0ceac6c0f
begin
	import Pkg
	Pkg.add("NRRD")
	Pkg.add("DataFrames")
	using DataFrames, CSV, Parquet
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
end;

# ╔═╡ 8b0c1bbd-7254-422a-ac8c-2ec163b180c4
sn = ingredients("../src/SerotoninNetworks.jl")

# ╔═╡ 9e6cd2fa-3466-4974-b93b-d42d419a14cb
drugs = sn.get_drug_condition.(sn.MICE_IDS)

# ╔═╡ c9279de0-6e53-4821-bf13-cdbd64bdee5f
begin
	moseq_df, syllable_df = sn.load_moseq_data()
	syllable_summary = sn.process_moseq_data(syllable_df)
	
	K_full = maximum(syllable_df.syllable) + 1
	
	T_full = zeros(K_full, length(sn.MICE_IDS))
	for (m,ID) in enumerate(sn.MICE_IDS)
		T_full[:, m] = syllable_summary[lstrip(ID,'0')];
	end
end

# ╔═╡ 7671b68c-2fb2-4b0b-bde5-3ac86d0aa901
syllable_df

# ╔═╡ cd156e48-b2a5-469c-9ef4-d6b05145e3d4
md"""
## NMF

1. We will begin by constructing various feature matrices, $X$, encoding behavioural information
2. We will factor these matrices using NMF to arrive at the decomposition $X = WH$
3. The cluster identity for each observation is given by the index of the maximum loading in each column of $H$
4. The cluster centroids are given by the rows of $W$

Interpretation: 
* We might find that the observations are naturally sorted by drug condition
* By looking at the features matrix, $W$, we will be able to identify which original features contribute the most to each cluster centroid (for each row of $W$, identify the index of the highest loading)

Note: we can also do this for voxelized c-fos data
"""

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
begin
	xyz = []
	for m in sn.MICE_IDS
		push!(xyz, sn.load_cfos_data(m))
	end
	
	M = length(xyz)
	
	"Loaded expression data from M = $M mice."
end

# ╔═╡ bf3c5416-28dd-46f2-8090-562a59a83983
begin
	voxel_size = 100;
	counts = []
	for coords_m in xyz
		push!(counts, sn.voxelize(coords_m, voxel_size))
	end
	dims = size(first(counts))
	V = prod(dims)
	N_obs = zeros(M, V)
	for m in 1:M
		N_obs[m, :] .= reshape(counts[m], :)
	end
	
	"Binned data"
end

# ╔═╡ de9ae64c-ec4c-46a8-b879-b049b4d43066


# ╔═╡ Cell order:
# ╠═ed5d6df8-088f-11ec-1700-2dd0ceac6c0f
# ╠═8b0c1bbd-7254-422a-ac8c-2ec163b180c4
# ╠═c64f3de3-8974-4e93-b0b6-0fdd9df2507d
# ╠═9e6cd2fa-3466-4974-b93b-d42d419a14cb
# ╠═c9279de0-6e53-4821-bf13-cdbd64bdee5f
# ╠═7671b68c-2fb2-4b0b-bde5-3ac86d0aa901
# ╟─cd156e48-b2a5-469c-9ef4-d6b05145e3d4
# ╠═51e49f41-bff4-4c9c-9baa-a678cf025108
# ╟─91e6edc7-3ccf-4e6d-8e2e-dc5ea4dced8c
# ╟─3100a011-d864-4cae-8dce-d4092ae011bc
# ╟─bf3c5416-28dd-46f2-8090-562a59a83983
# ╠═de9ae64c-ec4c-46a8-b879-b049b4d43066
