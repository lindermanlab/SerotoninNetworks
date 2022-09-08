### A Pluto.jl notebook ###
# v0.19.4

using Markdown
using InteractiveUtils

# ╔═╡ a1bd85e4-1b61-4eb6-8b6e-78f95ee7032e
using Pkg; Pkg.activate("../../dev")

# ╔═╡ 12c2e62a-d073-4dff-9331-0f9f40e8aa3f
begin
	Pkg.add("Plots")
	using Plots
end

# ╔═╡ 869e2b79-4175-4db9-a9ec-80e9e60ab9f0
begin
	Pkg.add("CairoMakie")
	using CairoMakie
end

# ╔═╡ 950772e1-23a6-4afd-8b8a-e46128ab3fb9
using BSON

# ╔═╡ 493697b2-2e2d-11ed-3f2e-331dabaab6a8
md"""
# Hyperparameter sweeps

Code for visualizing the results of hyperparameter sweeps for cfos data
"""

# ╔═╡ 77362766-d8ae-4f1f-a517-21d23b1c2453
begin
	import StatsBase
	stats = StatsBase
end

# ╔═╡ cef0e85a-f7ba-48c6-958a-5321c39972fa
begin
	DATAPATH = joinpath(@__DIR__, "../../data/");
	FOS_DATA = joinpath(DATAPATH, "cfos_data.bson");
	_bson_file = BSON.load(FOS_DATA);
	Xall = _bson_file[:X];
	y = _bson_file[:drugs]
	LogXall = log.(1 .+ Xall);
	dims = _bson_file[:dims];
	maxX = maximum(LogXall);
	alive_voxels = (sum(Xall, dims=1) .> 25)[1, :];
end

# ╔═╡ 13697aa3-0a90-4ce5-a032-350ecadca671
sweep_results = BSON.load("../../data/cfos_factor_results_history_fos_process.bson")

# ╔═╡ ee762fc3-2276-42a8-9c15-44df6950ddd9
Plots.plot(sweep_results[:Ks], sweep_results[:errors])

# ╔═╡ d75d3214-e3fc-441c-9424-b66b68ad174b
Plots.plot(sweep_results[:Ks], sweep_results[:drg_clf_acc])

# ╔═╡ d653b315-70f0-4253-a815-d3abb56c3af0
begin
	_bson_cfos_factors = BSON.load("../../data/cfos_factor_results_fos_process_k_20_log_false_stand_false.bson");
	cfos_factors_W = _bson_cfos_factors[:θ][1];
	cfos_factors_W = (cfos_factors_W .- stats.mean(cfos_factors_W)) ./ stats.std(cfos_factors_W);
	cfos_factors_H = _bson_cfos_factors[:θ][2];
	cfos_factors_H = cfos_factors_H ./ maximum(abs.(cfos_factors_H), dims=1);
	K = size(cfos_factors_H)[2]; #number of factors
	l = floor(Int,sqrt(K));
end

# ╔═╡ 1bed0399-95b1-4cb2-a834-2eb0da613153
_bson_cfos_factors[:θ][2]

# ╔═╡ 15a3f83c-623b-431f-a818-8d125c4ac6a0
y

# ╔═╡ 6c4e4110-1428-4005-a59c-b30ee3b3fe04
begin
	function make_3d(vals)
		return reshape(vals, dims...)
	end
	function promote_to_full(vals)
		#helper fxn to take vectors with values only for alive voxels
		# and send them to a full vector of voxel values
		brain = zeros(prod(dims))
		brain[alive_voxels] = vals
		return brain
	end
end

# ╔═╡ 88a8d702-3b89-43f6-b6b9-08ae8758e1a4
let
	fig = Figure(resolution=(800, 800), fontsize=14)

	for i in 1:l^2
		idx1 = mod(i, l)
		idx2 = ceil(Int,i / l)
		# Heatmap
		axL = Axis(fig[idx1,idx2], aspect=1)
		axL.yreversed=true
		hm = CairoMakie.heatmap!(axL, make_3d(promote_to_full(cfos_factors_H[:, i]))[:, 50, :], colorrange=(-1,1), colormap=:bluesreds)
	end
	fig
end

# ╔═╡ Cell order:
# ╟─493697b2-2e2d-11ed-3f2e-331dabaab6a8
# ╠═a1bd85e4-1b61-4eb6-8b6e-78f95ee7032e
# ╠═950772e1-23a6-4afd-8b8a-e46128ab3fb9
# ╠═12c2e62a-d073-4dff-9331-0f9f40e8aa3f
# ╠═869e2b79-4175-4db9-a9ec-80e9e60ab9f0
# ╠═77362766-d8ae-4f1f-a517-21d23b1c2453
# ╠═cef0e85a-f7ba-48c6-958a-5321c39972fa
# ╠═13697aa3-0a90-4ce5-a032-350ecadca671
# ╠═ee762fc3-2276-42a8-9c15-44df6950ddd9
# ╠═d75d3214-e3fc-441c-9424-b66b68ad174b
# ╠═d653b315-70f0-4253-a815-d3abb56c3af0
# ╠═1bed0399-95b1-4cb2-a834-2eb0da613153
# ╠═15a3f83c-623b-431f-a818-8d125c4ac6a0
# ╠═6c4e4110-1428-4005-a59c-b30ee3b3fe04
# ╠═88a8d702-3b89-43f6-b6b9-08ae8758e1a4
