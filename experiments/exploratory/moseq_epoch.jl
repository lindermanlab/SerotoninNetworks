### A Pluto.jl notebook ###
# v0.17.7

using Markdown
using InteractiveUtils

# ╔═╡ c398c4fe-7f90-11ec-3ebc-711a124ae9af
begin
	using Pkg
	Pkg.activate(joinpath(@__DIR__, "../../dev/"))
	Pkg.instantiate()
end

# ╔═╡ 8cd225df-8898-4015-9887-ba4777e9d8ae
begin
	using Revise
	using SerotoninNetworks
end

# ╔═╡ 46c58f13-e0f4-4629-9701-40829197c9e2
using CairoMakie

# ╔═╡ 94b4bbf9-2bb5-40cc-bc40-ec707938b175
using HDF5

# ╔═╡ 6b813ebe-9f87-4ba5-a3b8-13f8e954d398
using StatsBase: mean

# ╔═╡ bb5e51dc-2113-4215-9c69-a2cff4b608df
SALINE = 10

# ╔═╡ 37dbd238-69a1-47cf-9875-ece3c5ce7788
NUM_EPOCHS = 4

# ╔═╡ 38d07c52-a50c-4939-9aa2-6e4287a4d383
md"""
### Construct mean moseq distributions over time
"""

# ╔═╡ d5d1e973-16ce-4a8f-9efb-430dc56061b0
mice = make_mice(get_all_ids(); use_fos=false);

# ╔═╡ e110b2b8-b22e-407f-addb-f0e836248b01
saline_mice = filter(m -> m.drug == SALINE, mice);

# ╔═╡ 549cef00-36a5-496b-aa63-99085b5e4d2b
seq_by_epoch = mean(get_syllable_distribution.(saline_mice, 4));

# ╔═╡ e54b295e-1e7e-4ffe-817b-6b4c1dcca3a8
groups_raw = h5open("../../data/behaviour/syllable_cluster.h5") do fid
	read(fid["labels"])
end

# ╔═╡ 37c5e268-d9fd-4dba-9d0c-95048a2f67a1
group_ids_raw = sort(unique(groups_raw))

# ╔═╡ a1a85314-e624-48e5-9d3d-9875309edf46
groups = map(g -> Dict(group_ids_raw .=> 1:length(group_ids_raw))[g], groups_raw)

# ╔═╡ 82e6aea8-f449-4290-8b2c-059ee6c6e971
group_ids = sort(unique(groups))

# ╔═╡ 4579e755-91cb-4691-aaed-be1e69fac836
order = sortperm(groups)

# ╔═╡ dc7341d5-06a8-4522-855e-641479d1c59f
md"""
### Plot seq distributions
"""

# ╔═╡ 290c3648-3e14-4d2f-a444-0e158658a0a5
group_names = ["Rear", "Pause", "Dash", "", "Whisk", "Lurch", "", ""]

# ╔═╡ a4a66cc0-5bad-43e0-bf27-993cd2d08136
fig = begin
	
	fig = Figure(fontsize=12, resolution=(500, 800))
	axes = []
	
	for e in 1:NUM_EPOCHS

		bkgd_color = (e == 3) ? :cornsilk : :lightgray
		ax = Axis(fig[e, 1], xgridvisible=false, backgroundcolor=bkgd_color)
		push!(axes, ax)
		
	    barplot!(ax, 
			[sum(seq_by_epoch[groups .== k, e]) for k in group_ids], 
			color=group_ids,
			strokewidth=1)

		ylims!(ax, 0, 0.40)
		ax.ylabel = "Epoch $e"
		ax.yticks = 0 : 0.1 : 0.5
		ax.ytickformat = ys -> string.(100*ys)
		
		ax.xticks = group_ids
		ax.xtickformat = xs -> group_names		
	end

	fig
end

# ╔═╡ 702632c1-b466-406e-bbc2-b66c4d5797c6
sum(seq_by_epoch[:, 4])

# ╔═╡ Cell order:
# ╠═c398c4fe-7f90-11ec-3ebc-711a124ae9af
# ╠═46c58f13-e0f4-4629-9701-40829197c9e2
# ╠═94b4bbf9-2bb5-40cc-bc40-ec707938b175
# ╠═6b813ebe-9f87-4ba5-a3b8-13f8e954d398
# ╠═8cd225df-8898-4015-9887-ba4777e9d8ae
# ╠═bb5e51dc-2113-4215-9c69-a2cff4b608df
# ╠═37dbd238-69a1-47cf-9875-ece3c5ce7788
# ╟─38d07c52-a50c-4939-9aa2-6e4287a4d383
# ╠═d5d1e973-16ce-4a8f-9efb-430dc56061b0
# ╠═e110b2b8-b22e-407f-addb-f0e836248b01
# ╠═549cef00-36a5-496b-aa63-99085b5e4d2b
# ╠═e54b295e-1e7e-4ffe-817b-6b4c1dcca3a8
# ╠═37c5e268-d9fd-4dba-9d0c-95048a2f67a1
# ╠═a1a85314-e624-48e5-9d3d-9875309edf46
# ╠═82e6aea8-f449-4290-8b2c-059ee6c6e971
# ╠═4579e755-91cb-4691-aaed-be1e69fac836
# ╟─dc7341d5-06a8-4522-855e-641479d1c59f
# ╠═a4a66cc0-5bad-43e0-bf27-993cd2d08136
# ╠═290c3648-3e14-4d2f-a444-0e158658a0a5
# ╠═702632c1-b466-406e-bbc2-b66c4d5797c6
