### A Pluto.jl notebook ###
# v0.19.4

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
end

# ╔═╡ b785ab66-016f-4db5-820d-a5470e07ea88
using LinearAlgebra

# ╔═╡ 9634876d-e608-453c-806d-1fed7b901aa8
using StatsBase: mean, median

# ╔═╡ 958f5664-a00f-11ec-3fd3-bb3baffd5581
using BSON

# ╔═╡ bfdadb62-cfbf-489f-9443-92f65456455e
using CairoMakie

# ╔═╡ 40b4a582-04bd-419e-a16d-c45fc0098ec3
using PlutoUI

# ╔═╡ a736272f-4802-408e-b99b-046ae10cdeed
using NRRD

# ╔═╡ 63737ad6-b700-4cae-b787-0e7c1439181c
using FileIO

# ╔═╡ e3b5b96d-adf1-47f5-8abd-c3746be1d569
using ScikitLearn

# ╔═╡ 3c1a17ed-a5c9-4682-a3ae-3e0925a092f9
using Random

# ╔═╡ 00ae330d-d572-4af3-942f-935a012ad2c1
using TiffImages

# ╔═╡ 6ffbccdd-4764-4b45-b1f3-8ca288ea9a32
using HDF5

# ╔═╡ ece9ac51-2120-49ae-8cf8-3aa08c6ef4ed
import StatsBase

# ╔═╡ e96bffc8-7cb1-43a4-974c-bce6ed855396
DATAPATH = joinpath(@__DIR__, "../../data/")

# ╔═╡ 0ba9b019-cdea-4fd1-a539-7e75aefa387e
ATLAS_PATH = joinpath(DATAPATH, "5um_ABA_annotations.nrrd")

# ╔═╡ 45352a9d-ed02-44e5-9cce-1d3971cf2ab8
md"""
### Load input data
"""

# ╔═╡ b645f4c4-197e-4fcf-8697-2e7645148370
data = BSON.load(joinpath(DATAPATH, "cfos_factor_results_inputs.bson"));

# ╔═╡ c7d308df-d663-4a52-9568-0878b4c41101
params = data[:params]

# ╔═╡ 0d831637-07e3-4b9e-b60a-2678885bcd82
X = data[:X];

# ╔═╡ 55308b90-df25-403a-b93b-e632a03c7fe4
M = data[:M];

# ╔═╡ fcc15851-5968-4d41-8e8d-9d3215f3a715
K_range = params.K_range

# ╔═╡ 27167f42-41a8-4329-8d73-2e485a3381b7
md"""
### Load drug info
"""

# ╔═╡ f4ab4a90-a81b-4047-a8f7-0a3908af498d
drugs = params.drugs

# ╔═╡ a9f2a2b9-465f-4ed4-aaca-7ababbeb519e
drug_ids = sort(unique(drugs))

# ╔═╡ 19917061-6a54-4737-84d5-d4fc9750c32d
drug_colors = [:darkgreen, :red, :gray][[1, 1, 1, 2, 2, 1, 1, 2, 2, 3]]

# ╔═╡ fe2f2951-7122-4805-8291-c516a654b1f0
drug_labels = ["2A", "2AC", "2C", "2A", "2C", "1A", "1B", "1A", "1B", "S"]

# ╔═╡ 86fef9ad-cc11-4964-a7db-9083a2488b1e
drug_order = sortperm(drugs)

# ╔═╡ 892b4e68-93f8-4e6f-8691-6f43390889b3
drugs[drug_order]

# ╔═╡ 6d0aaf9a-d60f-4be4-b467-3a943255f024
dims = params.dims

# ╔═╡ 3faea637-5c00-4a60-9756-b9265d1181b0
md"""
### Load Atlas
"""

# ╔═╡ fbc174d2-6825-4114-a78f-eabadb7b9906
_atlas = load(ATLAS_PATH).data[1:20:end, 1:20:end, 1:20:end];

# ╔═╡ 7cbc9d20-db40-4430-8629-d9518034cf19
brain_regions = unique(_atlas)

# ╔═╡ cb7f1a4b-8065-4b28-b443-ea36b7f825b6
brain_map = Dict(k => i for (i, k) in enumerate(brain_regions))

# ╔═╡ 0187fb1c-bdda-43f1-bfcd-c2ce8b284608
atlas = [brain_map[z] for z in _atlas];

# ╔═╡ 98ff25bc-d799-4092-a7f5-caf281241f76
size(atlas)

# ╔═╡ c7be152f-db8c-4542-ac64-ed997838869d
dims

# ╔═╡ 261fbe1d-a401-481f-92eb-093430e9f3e3
# Look at variance explained
# let
#   import IterativeSolvers
# 	M0 = data[:M0]

# 	var_total = norm(M0 .* X)^2 / sum(M0)
# 	var_resid = norm(M0 .* (Wj*Hj' - X))^2 / sum(M0)
# 	var_explained = var_total - var_resid

# 	σ, L = IterativeSolvers.svdl(X, nsv=25)
	
# 	var_explained / var_total, sum(σ.^2 / sum(M0)) / var_total
# end

# ╔═╡ e7bcc23c-dc22-4c72-ba16-57c2181c51bf
md"""
## Plot data
"""

# ╔═╡ 69c5b395-ae0d-4cfe-876e-f082e2c8a89b
histogram_drugs = [10]

# ╔═╡ 6f4ba581-dc90-41f0-b7de-8d9a49425dba
weight_counts = reshape(X[:, 200], :)#3.5 * reshape(X[map(d -> d ∈ histogram_drugs, drugs), :], :)

# ╔═╡ 8b3d9bc9-83b3-4c67-9132-d425614f9529
let
	f = Figure(resolution=(600, 300))
	ax = Axis(f[1, 1])

	hist!(ax, rand(weight_counts, 10_000),
		bins=10,
		color=(:slategray, 0.4), strokecolor=:black, 
		strokewidth=2, 
		strokearound=true
	)
	ax.title = "Fos intensity distribution for drugs $(histogram_drugs)"

	f
end

# ╔═╡ 06f16766-b09b-4897-a885-074be81caef5
sum(abs.(weight_counts) .> StatsBase.std(weight_counts)) / length(weight_counts)

# ╔═╡ 1c139673-07e6-4780-8dff-07e82e520e80
StatsBase.summarystats(weight_counts)

# ╔═╡ ca13d100-dc82-4a3a-8eb2-55dbad21c49a
StatsBase.std(weight_counts)

# ╔═╡ 8cc3ff32-4b88-43e3-b78a-c97603921fce
md"""
## Validation plot
"""

# ╔═╡ 739572e0-dea1-4e72-ae39-123a8fcd950f
# let
# 	f = Figure(resolution=(600, 300))
# 	ax = Axis(f[1, 1])
# 	lines!(train_errors, linewidth=3, label="Train")
# 	lines!(test_errors, linewidth=3, label="Test")
# 	axislegend(ax)
# 	f
# end

# ╔═╡ 4832c657-2ccc-45de-a63f-4e735ee63cbc
md"""
## Plot factors
"""

# ╔═╡ 63bf92ae-cfb3-4576-b9da-ad801c164e7c
drugs

# ╔═╡ 2245409b-15ee-44bd-9620-b54a4ed2b16a
function reorder(params...)
	K = size(params[1], 2)
	mags = [prod([norm(Wi[:, k]) for Wi in params]) for k in 1:K]
	factor_order = sortperm(mags, rev=true)
	return [Wi[:, factor_order] for Wi in params], mags[factor_order]
end

# ╔═╡ ebd371e8-063a-4bae-be10-56e6d35ee5f9
function make_3d(hk)
	c = zeros(params[:num_voxels])
	c[data[:alive_voxels]] = hk
	return reshape(c, dims...) / StatsBase.quantile(abs.(hk), 0.999)
end

# ╔═╡ 315eaf0a-9d56-408c-93d5-b02a6c460681
joint_name = "best_low_k_2"

# ╔═╡ 756c0d8c-3407-44eb-88ff-0f461fac46d4
joint_results = BSON.load(joinpath(DATAPATH, "cfos_factor_results_$(joint_name).bson"));

# ╔═╡ c9660888-a1b3-4e69-9fb2-dbbee6d189db
(Wj, Hj, S, E, P), magsj = reorder(joint_results[:θ]...);

# ╔═╡ 827dde61-4673-4d77-b6c6-83c8d3d1f99a
Hj[:, 1]

# ╔═╡ 8081fca2-e919-49f4-9551-a11cbbbea24f
let
	fig = Figure(resolution=(600, 200))
	lines!(Axis(fig[1, 1]), Real.(joint_results[:hist])[1:end])
	fig
end

# ╔═╡ 8a9483a1-3a19-48ed-a702-a789704e8137
K = 1000

# ╔═╡ 67b8ae42-12bf-44c7-b27b-4db2cc68c984
i_K = findfirst(==(K), K_range)

# ╔═╡ 4d069249-9e20-4ecb-a7b1-0d5d1bc9cbe7
# Factor correlation
let
	Hj0 = Hj ./ sum(Hj, dims=1) * 500
	Σ = Hj0' * Hj0
	Σ = Σ / maximum(Σ)
	
	fig = Figure(resolution=(400, 300))
	ax = Axis(fig[1, 1])
	hm = heatmap!(ax, Σ, colorrange=(0, 1), colormap=:grays)
	cb = Colorbar(fig[1, 2], hm)

	fig
end

# ╔═╡ 43a567d5-4585-46f0-8b1e-27356de27e25


# ╔═╡ 9b121126-38f2-4d09-a2db-4e0d73e8497b
size(X)

# ╔═╡ 41f9d198-0d8a-4dda-bd72-0c76afa43d5b
md"Component (joint): $(@bind kj PlutoUI.Slider(1:K; show_value=true))"

# ╔═╡ 8cb1e494-2d8f-4d07-a112-35ac218f4aa0
md"Slice: $(@bind z PlutoUI.Slider(1:maximum(dims[2]); show_value=true))"

# ╔═╡ b60dc0ac-b01b-4e6a-87f2-e896db5e8583
function make_fos_fig(z, k, W, H, mags)
	Random.seed!(0)
	fig = Figure(resolution=(800, 300), fontsize=14)

	rel_mag = 1 #mags[k] / sum(mags)
	Wk = 100 * rel_mag * W[:, k] / norm(W[:, k])

	# Heatmap
	axL = Axis(fig[1, 1])
	hidedecorations!(axL)
	hm = heatmap!(axL, make_3d(H[:,k])[:, z, :], colorrange=(-1, 1), colormap=:bluesreds)
	axL.title = "z=$(round(z/maximum(dims[2]), digits=2))"

	# Colorbar
	cb = Colorbar(fig[1, 2], hm)

	# Factor plot
	axR = Axis(fig[1, 3])
	hidedecorations!(axR, ticks=false, ticklabels=false)
	factor_weights = [StatsBase.mean(Wk[drugs .== d]) for d in drug_ids]

	# First a barplot
	barplot!(axR, drug_ids, factor_weights, 
		color=drug_colors, 
		strokewidth=1,
	)

	hlines!(axR, [0], color=:black, lw=2)

	#upper_lim = 100*maximum(factor_weights)
	
	# Then a scatter plot
	scatter!(axR, 
		drugs .+ 0.2rand(length(drugs)) .- 0.1, 
		Wk, 
		markersize=5, 
		color=:black,
		#color=drug_colors[drugs],
		#strokewidth=2,
		#show_median=true,
	)
	
	axR.xticks = 1:10
	axR.xtickformat = xs -> drug_labels
	axR.title = "Component $k, Weight=$(round(rel_mag, digits=2))"

	# Tweak column sizes
	colsize!(fig.layout, 1, Aspect(1, 1.0))
	
	return fig
end

# ╔═╡ aeb55883-986a-46a8-9b33-82e542d9247b
# Joint
make_fos_fig(z, kj, Wj, Hj, magsj)

# ╔═╡ c5167799-af15-4043-9050-00f874f7aec5
md"""
### Make TIFF stacks
"""

# ╔═╡ 0682a20e-25ae-4c60-9872-4f186835b0bb
import Images

# ╔═╡ 5dae560a-f121-44cc-9667-9871d0a4758a
K

# ╔═╡ d3f9b0fd-d397-40da-ae1e-52b68f2f6daa
for k in 1:size(Wj, 2)
	TiffImages.save(
		joinpath(DATAPATH, "joint_fos_$(K)_$(k).tif"), 
		Images.Gray.(make_3d(Hj[:, k]))
	)
end

# ╔═╡ a106f966-58cb-4c36-bb82-84813df2b80b
md"""
### Save fos factors and mouse weights
"""

# ╔═╡ 1575464e-b40a-4076-a18b-a7dca4e3d080
md"""
### Lets check out these joint factors
"""

# ╔═╡ 77afc743-edbb-45ac-b1b7-d185676bd1f5
import MAT

# ╔═╡ ba6ca2c3-44ba-4fae-8c64-2536a7903095
MAT.matwrite(joinpath(DATAPATH, "best_factor_results_2", "joint_data.mat"), Dict("factors" => joint_results[:θ]))

# ╔═╡ 95ef2b80-29c0-4405-8a01-681c3e3acdd4
moseq_groups = h5open("../../data/behaviour/syllable_cluster.h5") do fid
	groups_raw = read(fid["labels"])
	group_ids_raw = sort(unique(groups_raw))

	map(g -> Dict(group_ids_raw .=> 1:length(group_ids_raw))[g], groups_raw)
end;

# ╔═╡ 5c6b4d0a-f451-45d5-ad60-9e006612e32a


# ╔═╡ d96c619d-4355-4aad-b78a-01e8cc21fdb0
factor_labels = [
	drugs,
	moseq_groups,
	nothing,
	nothing,
	nothing
]

# ╔═╡ 0bc3165f-c23f-45fe-b264-e5213016b696
factor_titles = ["Mouse", "Moseq", "Position", "Epoch"]

# ╔═╡ 7ecc0536-398e-4b3c-844e-a971ba695648
function make_component_plot(k)
	factors = (Wj, S, E, P)
	mags = [prod([norm(f[:, k]) for f in factors]) for k in 1:size(Wj, 2)]
	perm = sortperm(mags, rev=true)

	k0 = k
	k = perm[k]

	f = Figure(resolution=(800, 200), fontsize=8)
	axes = [Axis(f[1, i], xgridvisible=false, ygridvisible=false) 
		for i in 1:length(factors)]

	for (ax, W, title, ids) in zip(axes, factors, factor_titles, factor_labels)
		
		ax.xticks = [-1000]
		if isnothing(ids)
			order = Colon()
		else
			order = sortperm(ids)
		end
		
		if title == "Mouse"
			# Factor plot
			hidedecorations!(ax, ticks=false, ticklabels=false)
			factor_weights = [mean(W[drugs .== d, k]) for d in drug_ids]
			upper_lim = 2*maximum(factor_weights)
		
			# First a barplot
			barplot!(ax, drug_ids, factor_weights, 
				color=drug_colors, 
				strokewidth=1,
			)
		
			# Then a scatter plot
			scatter!(ax, 
				drugs .+ 0.2rand(length(drugs)) .- 0.1, 
				min.(W[:, k], upper_lim), 
				markersize=5, color=:black
			)
			
			ax.xticks = 1:10
			ax.xtickformat = xs -> drug_labels
		end

		if title == "Moseq"
			unique_ids = sort(unique(ids))
			splits = [findfirst(==(d), ids[order]) for d in unique_ids]
			splits = [splits; length(ids)]
			
			vlines!(ax, splits, color=(:black, 0.5), linewidth=0.5)
			for (s1, s2) in zip(splits[1:end-1], splits[2:end])
				vspan!(ax, [s1], [s2])
			end

			group_names = ["Rear", "Pause", "Dash", "", "Whisk", "Lurch", "", ""]

			ax.xticks = (splits[1:end-1] .+ splits[2:end]) / 2
			ax.xtickformat = xs -> group_names
		end

		if title != "Mouse"
			barplot!(ax, W[order, k], color=:black)
			xlims!(ax, 0.5, size(W, 1)+0.5)
		end
		
		ax.title = title
	end

	supertitle = Label(f[0, :], "Component $k, ($k0), $(mags[k])")
	
	return f
end

# ╔═╡ ee8ce46e-2cba-4e1e-a4ad-942559b92691
make_component_plot(kj)

# ╔═╡ 2be3226d-cbbc-4645-a394-6980f6620114
for k in 1:size(Wj, 2)
	K = size(Wj, 2)
  mkpath(joinpath(DATAPATH, "factor_results"))
# 	save(
# 		joinpath(DATAPATH, "factor_results/joint_weights_$(K)_$(k).png"),
# 		make_fos_fig(48, k, Wj, Hj, magsj)
# 	)

	save(
		joinpath(DATAPATH, "factor_results/joint_behavior_$(K)_$(k).png"),
		make_component_plot(k)
	)
end

# ╔═╡ 73f21598-d8b3-4539-95c5-8e27088951c0
#create the spaced values for the X = K axis
function makeK()
	kVals = []
	for k in 4:2:18
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end

	for k3 in 320: 20: 1300
		push!(kVals, k3)
	end
	return kVals
end

# ╔═╡ 4046627f-de01-4d81-b4e7-4d2675f1e760
function plotForAllK()
	xAxis = makeK()
	x = Float64.(xAxis)
	
	errors100 = Vector{Float32}([0.8469126, 0.82058996, 0.8186789, 0.7702022, 0.80273694, 0.73664343, 0.7782194, 0.7857748,0.73722, 0.7575105, 0.739798, 0.6857392, 0.77111703, 0.71797574, 0.6638033, 0.67553073, 0.74417984, 0.66009265, 0.70999414, 0.6417353, 0.6925206, 0.68221474, 0.69340724, 0.6402663, 0.71482444, 0.6589478, 0.6665416, 0.65098035, 0.6408982, 0.69009846, 0.6761508, 0.6355755, 0.6984321, 0.6183662, 0.65043896, 0.63089156, 0.66552186, 0.61856306, 0.64409167, 0.67613, 0.63868165, 0.66882896, 0.63169485, 0.62680566, 0.6336824, 0.65450317, 0.60416543, 0.6189229, 0.6331388, 0.60832036, 0.62177867, 0.6165226, 0.64692605, 0.6153062, 0.6441716, 0.64162153, 0.6301465, 0.6179201, 0.6224792, 0.63407916, 0.6398062, 0.6082923, 0.63036466, 0.62720394, 0.6432932, 0.65399086, 0.6181, 0.6425195, 0.6546198, 0.638612, 0.6379378, 0.61196023, 0.6478729, 0.6370727, 0.61658067, 0.6444863, 0.6318418, 0.62458575, 0.6258658, 0.62755376, 0.64241767, 0.6167826, 0.63424295, 0.64402217, 0.6440152, 0.62988245, 0.6114561])

	errors30 = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026,0.6251998, 0.6129371, 0.6356393, 0.64965755, 0.6143617, 0.63692033, 0.63235533, 0.62055176, 0.62385863, 0.6159714, 0.60391843, 0.5957163, 0.61433184, 0.5962978, 0.60283214, 0.609216, 0.58893234, 0.6196643, 0.6013699, 0.6132421, 0.5998086, 0.58648765, 0.58838505, 0.60396785, 0.61347085, 0.58777237, 0.59911895, 0.5991466, 0.59523267, 0.6160953, 0.5929585, 0.58883387, 0.6166172, 0.5729213, 0.5863747, 0.56732196, 0.57330203, 0.5804523, 0.56709754, 0.58270615, 0.60422766, 0.5949954, 0.60215366, 0.59080046, 0.60245615, 0.6075702, 0.6173462, 0.58491665, 0.55311984, 0.6089244, 0.5932132])

	errorsADAM = Vector{Float32}([0.87264293, 0.8465773, 0.8236581, 0.8130493, 0.79959095, 0.79338366, 0.78638136, 0.7667521, 0.7761658, 0.75353473, 0.7299678, 0.70520025, 0.7091497, 0.6923308, 0.68116254, 0.6691368, 0.65400285, 0.66997564, 0.6621977, 0.66864485, 0.6466609, 0.66057205, 0.6381094, 0.6391006, 0.6337631, 0.6338849, 0.6183152, 0.6401205, 0.62079376, 0.6074001, 0.61240196, 0.6067883, 0.60411537, 0.60303813, 0.5901207, 0.60828894, 0.6054845,0.5748628, 0.5779271, 0.59784937, 0.59243447, 0.58152497, 0.5855706, 0.5928106, 0.58672976, 0.59111017, 0.5668495, 0.56870484, 0.5819563, 0.54673874, 0.5743924, 0.58162165, 0.5590808, 0.5765937, 0.57895213, 0.56694686, 0.57087624, 0.54997784, 0.55277824, 0.5677217, 0.5616998, 0.5611124, 0.5702758, 0.57033503, 0.568493, 0.5431687, 0.56847775, 0.54195493, 0.55224246, 0.5523945, 0.5486482, 0.5529737, 0.55668664, 0.56556916, 0.5594028, 0.5720711, 0.5457715, 0.5497749, 0.55041516, 0.53702396, 0.5482921, 0.54438025, 0.547063, 0.5349238, 0.5609106, 0.5408945, 0.5287934])


	fig = Figure()
	Axis(fig[1, 1], xlabel = "Values of K", ylabel = "Test Error",
    title = "Test Error for changing K < 1300")
	lines(x, Float64.(errors30), color = :green, linewidth = 4, label = "Test Error 30 iterations")
	lines!(x, Float64.(errors100), color = :mediumblue, linewidth = 4,  label = "Test Error 100 iterations")
	lines!(x, Float64.(errorsADAM), color = :red3, linewidth = 4,  label = "Test Error 50 iterations (ADAM optimizer)")
	axislegend()
	current_figure()
end

# ╔═╡ 062e8be7-017d-4f99-b964-10c38199146f
plotForAllK()

# ╔═╡ ebf72ed5-1f96-4232-8996-54f451c83eea
#create the spaced values for the X = K axis
function makeKsmall()
	kVals = []
	for k in 4:2:18
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end
	return kVals
end

# ╔═╡ 15f0afaf-0e97-47ac-8ef8-4707843b306f
function plotForSmallK()
	xAxis = makeKsmall()
	x = Float64.(xAxis)
	
	errors100 = Vector{Float32}([0.8469126, 0.82058996, 0.8186789, 0.7702022, 0.80273694, 0.73664343, 0.7782194, 0.7857748,0.73722, 0.7575105, 0.739798, 0.6857392, 0.77111703, 0.71797574, 0.6638033, 0.67553073, 0.74417984, 0.66009265, 0.70999414, 0.6417353, 0.6925206, 0.68221474, 0.69340724, 0.6402663, 0.71482444, 0.6589478, 0.6665416, 0.65098035, 0.6408982, 0.69009846, 0.6761508, 0.6355755, 0.6984321, 0.6183662, 0.65043896, 0.63089156, 0.66552186,])

	errors30 = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026,0.6251998,])


	errors30Flattened = Vector{Float32}([0.85375303, 0.83866847, 0.8206693, 0.8111077, 0.80392885, 0.7929515, 0.79070437, 0.76384425, 0.76858723, 0.7559919, 0.7389878, 0.72510904, 0.7053851, 0.7186825, 0.7034671, 0.7037227, 0.6921232, 0.67903435, 0.6878216, 0.6729753, 0.6821154, 0.6796341, 0.72490305, 0.67559785, 0.657629, 0.65437824, 0.65660834, 0.65004545, 0.6728213, 0.6334677, 0.65075207, 0.6301658, 0.6342994, 0.64935106, 0.64619917, 0.6232026, 0.6251998])

	errors50 = Vector{Float32}([0.8418394, 0.82398224, 0.8066549, 0.8024235, 0.7856707, 0.75037694, 0.76385415, 0.7469445 ,0.775059, 0.7337958, 0.72878903, 0.71705425, 0.7028066, 0.7235079, 0.67875916, 0.695289, 0.6786978, 0.6474789, 0.6622247, 0.646214, 0.67248064, 0.66320246, 0.6946776, 0.63568264, 0.64054525, 0.6444316, 0.6394242, 0.60654306, 0.63820726, 0.62234634, 0.62871456, 0.63243186, 0.628539, 0.6163268, 0.62222314, 0.6225203, 0.6369632])


	errorsADAM = Vector{Float32}([0.87264293, 0.8465773, 0.8236581, 0.8130493, 0.79959095, 0.79338366, 0.78638136, 0.7667521, 0.7761658, 0.75353473, 0.7299678, 0.70520025, 0.7091497, 0.6923308, 0.68116254, 0.6691368, 0.65400285, 0.66997564, 0.6621977, 0.66864485, 0.6466609, 0.66057205, 0.6381094, 0.6391006, 0.6337631, 0.6338849, 0.6183152, 0.6401205, 0.62079376, 0.6074001, 0.61240196, 0.6067883, 0.60411537, 0.60303813, 0.5901207, 0.60828894, 0.6054845])

	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "Values of K", ylabel = "Test Error",
    title = "Test Error for changing K < 300")

	
	lines!(x, Float64.(errors30), color = :green, linewidth = 4, label = "Test Error 30 iterations")
	
	lines!(x, Float64.(errors30Flattened), color = :limegreen, linewidth = 4, label = "Test Error 30 iterations (flattened)")

	lines!(x, Float64.(errors50), color = :orange, linewidth = 4, label = "Test Error 50 iterations")
	
	lines!(x, Float64.(errors100), color = :mediumblue,linewidth = 4,  label = "Test Error 100 iterations")
	
	lines!(x, Float64.(errorsADAM), color = :red3,linewidth = 4,  label = "Test Error 50 iterations (ADAM optimizer)")

	axislegend()
	current_figure()

end

# ╔═╡ 0e0d904e-7891-49a2-acba-e14b3891af97
plotForSmallK()

# ╔═╡ 1a1c20ce-f5f8-427f-b3db-82af6e9821e5
function plotLambda()
	xAxis = [1,2,3,4,5,6,7,8,9,10]
	x = Float64.(xAxis)


	# K = 30
	error50 = [0.7505983, 0.7575279, 0.7585855, 0.79362357, 0.8749909, 0.99293524, 0.9940255, 0.9941372, 0.9941488, 0.9941499]
	
	error50train = [0.6332979, 0.6278, 0.659313123, 0.728741 , 0.85968, .992850, 0.9940255, 0.9941372, 0.9941488, 0.9941499]

	nonZero50 = [0.728, 0.658, 0.45933333, 0.222, 0.09, 0.014, 0.013333334, 0.0053333333, 0.004, 0.004] 

	error300 = [0.9477384, 1.082734, 0.8318603, 0.9380298, 0.8100503, 0.9999991, 1.0, 1.0, 1.0, 1.0]

	error300train = [0.467723, 0.466609514, 0.47973, 0.5589 , 0.7412438, 0.99293524, 0.990, 0.9994, 0.9994, 0.999]

	nonZero300 = [0.762, 0.71666664, 0.538, 0.316, 0.086, 0.009333333, 0.0026666666, 0.002, 0.0026666666, 0.0046666665]


	
	k300by50error = [0.6594371, 0.6770034, 0.74495465, 0.7837658, 0.90451115, 0.9239385, 0.9252564, 0.9253774, 0.92538947, 0.9253907]
	
	k300by50nonZero = [0.63626665, 0.45646667, 0.21086666, 0.11093333, 0.048333332, 0.0176, 0.012066667, 0.012, 0.012, 0.012]

	k300by300error = [0.83659023, 0.90575415, 0.8028276, 0.67472506, 0.77325, 0.9214313, 1.0, 1.0, 1.0, 1.0]
	
	k300by300train = [0.14435665148484086,0.143856570492788, 0.17695909308811505,0.3499011575849773,0.6119998547753202, 0.9164488100443546,  0.9999999999706426,  0.9999999999706426,  0.9999999999706426,  0.9999999999706426]

	k300by300nonZero = [0.6806, 0.5578, 0.3392, 0.09493333, 0.022466667, 0.006733333, 0.0031333333, 0.0022, 0.0047333334, 0.008466667]

	


	K = 300
	
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "lambda = 10^x", ylabel = "Test Error vs Non Zero %",
    title = "Test Error and % Non zero for changing lambda")

	
	lines!(x, Float64.(error50), color = :darkgreen, linewidth = 4, label = "Test Error 50 iterations")

	lines!(x, Float64.(error50train), color = :green, linewidth = 4, label = "Train Error 50 iterations")
	
	lines!(x, Float64.(nonZero50), color = :limegreen, linewidth = 4, label = "Non Zero % for 50 iterations")

	lines!(x, Float64.(error300), color = :darkblue, linewidth = 4, label = "Test Error 300 iterations")

	lines!(x, Float64.(error300train), color = :blue2, linewidth = 4, label = "Train Error 300 iterations")
	
	lines!(x, Float64.(nonZero300), color = :skyblue, linewidth = 4, label = "Non Zero % for 300 iterations")


	lines!(x, Float64.(k300by300error), color = :darkred, linewidth = 4, label = "Test Error 300 iterations k = 300")

	lines!(x, Float64.(k300by300train), color = :red2, linewidth = 4, label = "Train Error 300 iterations k = 300")
	
	lines!(x, Float64.(k300by300nonZero), color = :pink, linewidth = 4, label = "Non Zero % for 300 iterationsk k = 300")


	
	lines!(x, Float64.(k300by50error), color = :darkorange, linewidth = 4, label = "Test Error 50 iterations k = 300")

	lines!(x, Float64.(k300by50nonZero), color = :orange, linewidth = 4, label = "Non Zero % for 50 iterationsk k = 300")


	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()

end

# ╔═╡ dc3b3dd6-70f7-4503-ae5c-b25e48de71d1
plotLambda()

# ╔═╡ d026b376-d912-439f-adcc-488566c4c1b1
function plotLambdaShort()
	xAxis = [1,2,3,4,5,6]
	x = Float64.(xAxis)


	# K = 30
	error50 = [0.7505983, 0.7575279, 0.7585855, 0.79362357, 0.8749909, 0.99293524]
	
	error50train = [0.6332979, 0.6278, 0.659313123, 0.728741 , 0.85968, .992850]

	nonZero50 = [0.728, 0.658, 0.45933333, 0.222, 0.09, 0.014]

	error300 = [0.9477384, 1.082734, 0.8318603, 0.9380298, 0.8100503, 0.9999991]

	error300train = [0.467723, 0.466609514, 0.47973, 0.5589 , 0.7412438, 0.99293524]

	nonZero300 = [0.762, 0.71666664, 0.538, 0.316, 0.086, 0.009333333]


	
	k300by50error = [0.6594371, 0.6770034, 0.74495465, 0.7837658, 0.90451115, 0.9239385]
	
	k300by50nonZero = [0.63626665, 0.45646667, 0.21086666, 0.11093333, 0.048333332, 0.0176]

	k300by300error = [0.83659023, 0.90575415, 0.8028276, 0.67472506, 0.77325, 0.9214313]
	
	k300by300train = [0.14435665148484086,0.143856570492788, 0.17695909308811505,0.3499011575849773,0.6119998547753202, 0.9164488100443546]

	k300by300nonZero = [0.6806, 0.5578, 0.3392, 0.09493333, 0.022466667, 0.006733333]

	


	K = 300
	
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "lambda = 10^x", ylabel = "Test Error vs Non Zero %",
    title = "Test Error and % Non zero for changing lambda")

	
	lines!(x, Float64.(error50), color = :darkgreen, linewidth = 4, label = "Test Error 50 iterations")

	#lines!(x, Float64.(error50train), color = :green, linewidth = 4, label = "Train Error 50 iterations")
	
	lines!(x, Float64.(nonZero50), color = :limegreen, linewidth = 4, label = "Non Zero % for 50 iterations")

	lines!(x, Float64.(error300), color = :darkblue, linewidth = 4, label = "Test Error 300 iterations")

	#lines!(x, Float64.(error300train), color = :blue2, linewidth = 4, label = "Train Error 300 iterations")
	
	lines!(x, Float64.(nonZero300), color = :skyblue, linewidth = 4, label = "Non Zero % for 300 iterations")


	lines!(x, Float64.(k300by300error), color = :darkred, linewidth = 4, label = "Test Error 300 iterations k = 300")

	#lines!(x, Float64.(k300by300train), color = :red2, linewidth = 4, label = "Train Error 300 iterations k = 300")
	
	lines!(x, Float64.(k300by300nonZero), color = :pink, linewidth = 4, label = "Non Zero % for 300 iterationsk k = 300")


	
	lines!(x, Float64.(k300by50error), color = :darkorange, linewidth = 4, label = "Test Error 50 iterations k = 300")

	lines!(x, Float64.(k300by50nonZero), color = :orange, linewidth = 4, label = "Non Zero % for 50 iterationsk k = 300")


	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()

end

# ╔═╡ 9f43797f-354e-4cc7-ad75-71cda641d616
plotLambdaShort()

# ╔═╡ ed366c47-9e2e-4343-9af5-7f60ca65e2f3
function makeKsmallErrors()
	kVals = []
	for k in 1:1:19
		push!(kVals, k)
	end
	
	for k2 in 20: 10: 300
		push!(kVals, k2)
	end
	return kVals
end

# ╔═╡ ca9f4ec3-74f3-429c-aa71-2ddb9a3935ec
function errorBars()
	xAxis = makeKsmallErrors()
	
	seed_change = [0.9999604, 0.9722707, 0.9894832, 0.9606839, 0.97590804, 0.94020295, 0.8630761, 0.8647547, 0.85716844, 0.8383461, 0.826202, 0.8458783, 0.85653883, 0.79487693, 0.8199113, 0.7961234, 0.8142879, 0.79797137, 0.8076307, 0.82209086, 0.8053466, 0.7818136, 0.7739923, 0.76588064, 0.75571245, 0.7676981, 0.7543486, 0.7658718, 0.74177456, 0.74014056, 0.76176363, 0.7475422, 0.75154054, 0.7444895, 0.74558234, 0.74948376, 0.76543003, 0.7450797, 0.7463189, 0.7554125, 0.7346477, 0.751157, 0.7493752, 0.74631417, 0.7456514, 0.74847263, 0.73589736, 0.73902196, 0.9998496, 0.99848855, 0.99136555, 0.9678259, 0.9598794, 0.885908, 0.8617912, 0.8662803, 0.85899234, 0.8610992, 0.8506382, 0.8274299, 0.8119691, 0.8147812, 0.8180648, 0.8114962, 0.79465294, 0.81115776, 0.80749464, 0.8224649, 0.76592296, 0.7749147, 0.781311, 0.75495094, 0.74347615, 0.76438797, 0.7620152, 0.7463272, 0.74374, 0.7439262, 0.7401903, 0.7390253, 0.7352178, 0.7465281, 0.7470345, 0.76550436, 0.736057, 0.73617905, 0.7242226, 0.7311728, 0.7500093, 0.7355976, 0.73537266, 0.7432122, 0.74671453, 0.7179839, 0.7442969, 0.7433242, 1.0003424, 0.9856987, 0.97562563, 0.8975689, 0.890994, 0.8727385, 0.94981664, 0.8985901, 0.86093676, 0.8476527, 0.8607968, 0.8427383, 0.8305502, 0.81834877, 0.82998717, 0.83062065, 0.8128567, 0.8037158, 0.8038088, 0.825207, 0.79557794, 0.8023855, 0.7822743, 0.772376, 0.7715431, 0.77382267, 0.75610256, 0.765288, 0.75819033, 0.75983393, 0.76395386, 0.74152035, 0.7693725, 0.75469923, 0.7552132, 0.7428529, 0.73876566, 0.7494619, 0.72947145, 0.75035095, 0.7314506, 0.73301256, 0.75289935, 0.74806386, 0.7407323, 0.74587786, 0.75329983, 0.736108]

	seed1 = [1:(length(xAxsis))]
	seed2 = [(length(xAxsis) + 1):(length(xAxsis) * 2)]
	seed3 = [(length(xAxsis) * 2 + 1): length(seed_change)]
	errors = Dict()
	index = 1
	for key in xAxis
		errors[key] = [seed1[index], seed2[index], seed3[index]] 
		index = index + 1
	end
		
	means = []
	high_low = []

	for key in xAxis
		sorted = sort(errors[key])
		append!(means, StatsBase.mean(errors[key]))
		append!(high_low, sorted[3] - sorted[1])
	end

	# create the figure and plot the line
	fig2 = Figure()
	ax = Axis(fig2[1, 1], xlabel = "K", ylabel = "Errors",
    title = "Change in Accuracy over changing k")
	ax.xticks = 0:25:300
	
	
	# errorbars!(
	# 	x, Float64.(means), Float64.(high_low), color = range(0, 1, length = length(x)),whiskerwidth = 10, linewidth=2,  label="Range of Accuracy values")


	errorbars!(
		x, Float64.(means), Float64.(high_low), color= :green,whiskerwidth = 5, linewidth=2, label= "Range of Accuracy values")


	scatter!(x, Float64.(means), color= :black)
	
	fig2[1, 2] = Legend(fig2, ax, framevisible = false)
	current_figure()
end

# ╔═╡ Cell order:
# ╠═b785ab66-016f-4db5-820d-a5470e07ea88
# ╠═9634876d-e608-453c-806d-1fed7b901aa8
# ╠═ece9ac51-2120-49ae-8cf8-3aa08c6ef4ed
# ╠═958f5664-a00f-11ec-3fd3-bb3baffd5581
# ╠═bfdadb62-cfbf-489f-9443-92f65456455e
# ╠═40b4a582-04bd-419e-a16d-c45fc0098ec3
# ╠═a736272f-4802-408e-b99b-046ae10cdeed
# ╠═63737ad6-b700-4cae-b787-0e7c1439181c
# ╠═e3b5b96d-adf1-47f5-8abd-c3746be1d569
# ╠═0ba9b019-cdea-4fd1-a539-7e75aefa387e
# ╠═e96bffc8-7cb1-43a4-974c-bce6ed855396
# ╟─45352a9d-ed02-44e5-9cce-1d3971cf2ab8
# ╠═b645f4c4-197e-4fcf-8697-2e7645148370
# ╠═756c0d8c-3407-44eb-88ff-0f461fac46d4
# ╠═c9660888-a1b3-4e69-9fb2-dbbee6d189db
# ╠═c7d308df-d663-4a52-9568-0878b4c41101
# ╠═0d831637-07e3-4b9e-b60a-2678885bcd82
# ╠═55308b90-df25-403a-b93b-e632a03c7fe4
# ╠═fcc15851-5968-4d41-8e8d-9d3215f3a715
# ╟─27167f42-41a8-4329-8d73-2e485a3381b7
# ╠═a9f2a2b9-465f-4ed4-aaca-7ababbeb519e
# ╠═f4ab4a90-a81b-4047-a8f7-0a3908af498d
# ╠═19917061-6a54-4737-84d5-d4fc9750c32d
# ╠═fe2f2951-7122-4805-8291-c516a654b1f0
# ╠═86fef9ad-cc11-4964-a7db-9083a2488b1e
# ╠═892b4e68-93f8-4e6f-8691-6f43390889b3
# ╠═6d0aaf9a-d60f-4be4-b467-3a943255f024
# ╟─3faea637-5c00-4a60-9756-b9265d1181b0
# ╠═fbc174d2-6825-4114-a78f-eabadb7b9906
# ╠═7cbc9d20-db40-4430-8629-d9518034cf19
# ╠═cb7f1a4b-8065-4b28-b443-ea36b7f825b6
# ╠═0187fb1c-bdda-43f1-bfcd-c2ce8b284608
# ╠═98ff25bc-d799-4092-a7f5-caf281241f76
# ╠═c7be152f-db8c-4542-ac64-ed997838869d
# ╠═261fbe1d-a401-481f-92eb-093430e9f3e3
# ╟─e7bcc23c-dc22-4c72-ba16-57c2181c51bf
# ╠═69c5b395-ae0d-4cfe-876e-f082e2c8a89b
# ╠═6f4ba581-dc90-41f0-b7de-8d9a49425dba
# ╠═8b3d9bc9-83b3-4c67-9132-d425614f9529
# ╠═06f16766-b09b-4897-a885-074be81caef5
# ╠═1c139673-07e6-4780-8dff-07e82e520e80
# ╠═ca13d100-dc82-4a3a-8eb2-55dbad21c49a
# ╟─8cc3ff32-4b88-43e3-b78a-c97603921fce
# ╠═739572e0-dea1-4e72-ae39-123a8fcd950f
# ╟─4832c657-2ccc-45de-a63f-4e735ee63cbc
# ╠═3c1a17ed-a5c9-4682-a3ae-3e0925a092f9
# ╠═63bf92ae-cfb3-4576-b9da-ad801c164e7c
# ╠═67b8ae42-12bf-44c7-b27b-4db2cc68c984
# ╠═2245409b-15ee-44bd-9620-b54a4ed2b16a
# ╠═ebd371e8-063a-4bae-be10-56e6d35ee5f9
# ╠═8081fca2-e919-49f4-9551-a11cbbbea24f
# ╠═827dde61-4673-4d77-b6c6-83c8d3d1f99a
# ╠═315eaf0a-9d56-408c-93d5-b02a6c460681
# ╠═8a9483a1-3a19-48ed-a702-a789704e8137
# ╠═4d069249-9e20-4ecb-a7b1-0d5d1bc9cbe7
# ╠═43a567d5-4585-46f0-8b1e-27356de27e25
# ╠═9b121126-38f2-4d09-a2db-4e0d73e8497b
# ╠═41f9d198-0d8a-4dda-bd72-0c76afa43d5b
# ╠═8cb1e494-2d8f-4d07-a112-35ac218f4aa0
# ╠═aeb55883-986a-46a8-9b33-82e542d9247b
# ╠═ee8ce46e-2cba-4e1e-a4ad-942559b92691
# ╠═b60dc0ac-b01b-4e6a-87f2-e896db5e8583
# ╠═c5167799-af15-4043-9050-00f874f7aec5
# ╠═0682a20e-25ae-4c60-9872-4f186835b0bb
# ╠═00ae330d-d572-4af3-942f-935a012ad2c1
# ╠═ba6ca2c3-44ba-4fae-8c64-2536a7903095
# ╠═5dae560a-f121-44cc-9667-9871d0a4758a
# ╠═d3f9b0fd-d397-40da-ae1e-52b68f2f6daa
# ╟─a106f966-58cb-4c36-bb82-84813df2b80b
# ╟─1575464e-b40a-4076-a18b-a7dca4e3d080
# ╠═6ffbccdd-4764-4b45-b1f3-8ca288ea9a32
# ╠═77afc743-edbb-45ac-b1b7-d185676bd1f5
# ╠═95ef2b80-29c0-4405-8a01-681c3e3acdd4
# ╠═5c6b4d0a-f451-45d5-ad60-9e006612e32a
# ╠═d96c619d-4355-4aad-b78a-01e8cc21fdb0
# ╠═0bc3165f-c23f-45fe-b264-e5213016b696
# ╠═7ecc0536-398e-4b3c-844e-a971ba695648
# ╠═2be3226d-cbbc-4645-a394-6980f6620114
# ╠═73f21598-d8b3-4539-95c5-8e27088951c0
# ╠═4046627f-de01-4d81-b4e7-4d2675f1e760
# ╠═062e8be7-017d-4f99-b964-10c38199146f
# ╠═ebf72ed5-1f96-4232-8996-54f451c83eea
# ╠═15f0afaf-0e97-47ac-8ef8-4707843b306f
# ╠═0e0d904e-7891-49a2-acba-e14b3891af97
# ╠═1a1c20ce-f5f8-427f-b3db-82af6e9821e5
# ╠═dc3b3dd6-70f7-4503-ae5c-b25e48de71d1
# ╠═d026b376-d912-439f-adcc-488566c4c1b1
# ╠═9f43797f-354e-4cc7-ad75-71cda641d616
# ╠═ed366c47-9e2e-4343-9af5-7f60ca65e2f3
# ╠═ca9f4ec3-74f3-429c-aa71-2ddb9a3935ec
