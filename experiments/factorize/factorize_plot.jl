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
ATLAS_PATH = joinpath(DATAPATH, "25um_ABA_annotations.nrrd")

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
_atlas = load(ATLAS_PATH).data[1:20:end, 1:20:end, 1:20:end]

# ╔═╡ 7cbc9d20-db40-4430-8629-d9518034cf19
brain_regions = unique(_atlas)

# ╔═╡ 1d62dee3-d6a0-4fbc-b50a-d835c2ed8a1d
length(brain_regions)

# ╔═╡ cb7f1a4b-8065-4b28-b443-ea36b7f825b6
brain_map = Dict(k => i for (i, k) in enumerate(brain_regions))

# ╔═╡ 0187fb1c-bdda-43f1-bfcd-c2ce8b284608
atlas = [brain_map[z] for z in _atlas];

# ╔═╡ b9ef8122-4336-44b5-88df-32703a949a75
atlas

# ╔═╡ 98ff25bc-d799-4092-a7f5-caf281241f76
size(atlas)

# ╔═╡ c7be152f-db8c-4542-ac64-ed997838869d
dims

# ╔═╡ 73ca8bda-c9d8-499e-9787-53cfbeffae9f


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
joint_name = "best_cfos_low_k"

# ╔═╡ 756c0d8c-3407-44eb-88ff-0f461fac46d4
joint_results = BSON.load(joinpath(DATAPATH, "cfos_factor_results_$(joint_name).bson"));

# ╔═╡ c9660888-a1b3-4e69-9fb2-dbbee6d189db
(Wj, Hj, S, E, P), magsj = reorder(joint_results[:θ]...);

# ╔═╡ 261fbe1d-a401-481f-92eb-093430e9f3e3
# Look at variance explained
let
  import IterativeSolvers
	M0 = data[:M0]

	var_total = norm(M0 .* X)^2 / sum(M0)
	var_resid = norm(M0 .* (Wj*Hj' - X))^2 / sum(M0)
	var_explained = var_total - var_resid

	σ, L = IterativeSolvers.svdl(X, nsv=25)
	
	var_explained / var_total, sum(σ.^2 / sum(M0)) / var_total
end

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
		joinpath(DATAPATH, "fos_$(K)_$(k).tif"), 
		Images.Gray.(make_3d(Hj[:, k]))
	)
end

# ╔═╡ eb399776-39d4-4a0c-882d-2eb850b37f75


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
MAT.matwrite(joinpath(DATAPATH, "best_cfos_factors", "joint_data.mat"), Dict("factors" => joint_results[:θ]))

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

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
BSON = "fbb218c0-5317-5bc6-957e-2ee96dd4b1f0"
CairoMakie = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
HDF5 = "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"
Images = "916415d5-f1e6-5110-898d-aaa5f9f070e0"
IterativeSolvers = "42fd0dbc-a981-5370-80f2-aaf504508153"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
MAT = "23992714-dd62-5051-b70f-ba57cb901cac"
NRRD = "9bb6cfbd-7763-5393-b1b5-1c8e09872146"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
ScikitLearn = "3646fa90-6ef7-5e7e-9f22-8aca16db6324"
StatsBase = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
TiffImages = "731e570b-9d59-4bfa-96dc-6df516fadf69"

[compat]
BSON = "~0.3.5"
CairoMakie = "~0.8.8"
FileIO = "~1.14.0"
HDF5 = "~0.16.10"
Images = "~0.25.2"
IterativeSolvers = "~0.9.2"
MAT = "~0.10.3"
NRRD = "~0.6.4"
PlutoUI = "~0.7.39"
ScikitLearn = "~0.6.4"
StatsBase = "~0.33.18"
TiffImages = "~0.6.0"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.8.0"
manifest_format = "2.0"
project_hash = "954e9280271f26d1a4ada2c46b4acc24b21dce76"

[[deps.AbstractFFTs]]
deps = ["ChainRulesCore", "LinearAlgebra"]
git-tree-sha1 = "69f7020bd72f069c219b5e8c236c1fa90d2cb409"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.2.1"

[[deps.AbstractPlutoDingetjes]]
deps = ["Pkg"]
git-tree-sha1 = "8eaf9f1b4921132a4cff3f36a1d9ba923b14a481"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.1.4"

[[deps.AbstractTrees]]
git-tree-sha1 = "5c0b629df8a5566a06f5fef5100b53ea56e465a0"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.2"

[[deps.Adapt]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "af92965fb30777147966f58acb05da51c5616b5f"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "3.3.3"

[[deps.Animations]]
deps = ["Colors"]
git-tree-sha1 = "e81c509d2c8e49592413bfb0bb3b08150056c79d"
uuid = "27a7e980-b3e6-11e9-2bcd-0b925532e340"
version = "0.4.1"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.1"

[[deps.ArnoldiMethod]]
deps = ["LinearAlgebra", "Random", "StaticArrays"]
git-tree-sha1 = "62e51b39331de8911e4a7ff6f5aaf38a5f4cc0ae"
uuid = "ec485272-7323-5ecc-a04f-4719b315124d"
version = "0.2.0"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"

[[deps.Automa]]
deps = ["Printf", "ScanByte", "TranscodingStreams"]
git-tree-sha1 = "d50976f217489ce799e366d9561d56a98a30d7fe"
uuid = "67c07d97-cdcb-5c2c-af73-a7f9c32a568b"
version = "0.8.2"

[[deps.AxisAlgorithms]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "WoodburyMatrices"]
git-tree-sha1 = "66771c8d21c8ff5e3a93379480a2307ac36863f7"
uuid = "13072b0f-2c55-5437-9ae7-d433b7a33950"
version = "1.0.1"

[[deps.AxisArrays]]
deps = ["Dates", "IntervalSets", "IterTools", "RangeArrays"]
git-tree-sha1 = "1dd4d9f5beebac0c03446918741b1a03dc5e5788"
uuid = "39de3d68-74b9-583c-8d2d-e117c070f3a9"
version = "0.4.6"

[[deps.BSON]]
git-tree-sha1 = "306bb5574b0c1c56d7e1207581516c557d105cad"
uuid = "fbb218c0-5317-5bc6-957e-2ee96dd4b1f0"
version = "0.3.5"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"

[[deps.BufferedStreams]]
git-tree-sha1 = "bb065b14d7f941b8617bc323063dbe79f55d16ea"
uuid = "e1450e63-4bb3-523b-b2a4-4ffa8c0fd77d"
version = "1.1.0"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "19a35467a82e236ff51bc17a3a44b69ef35185a2"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.8+0"

[[deps.CEnum]]
git-tree-sha1 = "eb4cb44a499229b3b8426dcfb5dd85333951ff90"
uuid = "fa961155-64e5-5f13-b03f-caf6b980ea82"
version = "0.4.2"

[[deps.Cairo]]
deps = ["Cairo_jll", "Colors", "Glib_jll", "Graphics", "Libdl", "Pango_jll"]
git-tree-sha1 = "d0b3f8b4ad16cb0a2988c6788646a5e6a17b6b1b"
uuid = "159f3aea-2a34-519c-b102-8c37f9878175"
version = "1.0.5"

[[deps.CairoMakie]]
deps = ["Base64", "Cairo", "Colors", "FFTW", "FileIO", "FreeType", "GeometryBasics", "LinearAlgebra", "Makie", "SHA"]
git-tree-sha1 = "76d499235febafad126b229e8d5027800a91874d"
uuid = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
version = "0.8.8"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "LZO_jll", "Libdl", "Pixman_jll", "Pkg", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "4b859a208b2397a7a623a03449e4636bdb17bcf2"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.16.1+1"

[[deps.Calculus]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "f641eb0a4f00c343bbc32346e1217b86f3ce9dad"
uuid = "49dc2e85-a5d0-5ad3-a950-438e2897f1b9"
version = "0.5.1"

[[deps.CatIndices]]
deps = ["CustomUnitRanges", "OffsetArrays"]
git-tree-sha1 = "a0f80a09780eed9b1d106a1bf62041c2efc995bc"
uuid = "aafaddc9-749c-510e-ac4f-586e18779b91"
version = "0.2.2"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "2dd813e5f2f7eec2d1268c57cf2373d3ee91fcea"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.15.1"

[[deps.ChangesOfVariables]]
deps = ["ChainRulesCore", "LinearAlgebra", "Test"]
git-tree-sha1 = "1e315e3f4b0b7ce40feded39c73049692126cf53"
uuid = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
version = "0.1.3"

[[deps.Clustering]]
deps = ["Distances", "LinearAlgebra", "NearestNeighbors", "Printf", "SparseArrays", "Statistics", "StatsBase"]
git-tree-sha1 = "75479b7df4167267d75294d14b58244695beb2ac"
uuid = "aaaa29a8-35af-508c-8bc3-b662a17a0fe5"
version = "0.14.2"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "ded953804d019afa9a3f98981d99b33e3db7b6da"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.0"

[[deps.ColorBrewer]]
deps = ["Colors", "JSON", "Test"]
git-tree-sha1 = "61c5334f33d91e570e1d0c3eb5465835242582c4"
uuid = "a2cac450-b92f-5266-8821-25eda20663c8"
version = "0.4.0"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "Random"]
git-tree-sha1 = "1fd869cc3875b57347f7027521f561cf46d1fcd8"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.19.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "eb7f0f8307f71fac7c606984ea5fb2817275d6e4"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.11.4"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "SpecialFunctions", "Statistics", "TensorCore"]
git-tree-sha1 = "d08c20eef1f2cbc6e60fd3612ac4340b89fea322"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.9.9"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "417b0ed7b8b838aa6ca0a87aadf1bb9eb111ce40"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.12.8"

[[deps.Compat]]
deps = ["Base64", "Dates", "DelimitedFiles", "Distributed", "InteractiveUtils", "LibGit2", "Libdl", "LinearAlgebra", "Markdown", "Mmap", "Pkg", "Printf", "REPL", "Random", "SHA", "Serialization", "SharedArrays", "Sockets", "SparseArrays", "Statistics", "Test", "UUIDs", "Unicode"]
git-tree-sha1 = "9be8be1d8a6f44b96482c8af52238ea7987da3e3"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "3.45.0"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "0.5.2+0"

[[deps.ComputationalResources]]
git-tree-sha1 = "52cb3ec90e8a8bea0e62e275ba577ad0f74821f7"
uuid = "ed09eef8-17a6-5b46-8889-db040fac31e3"
version = "0.3.2"

[[deps.Conda]]
deps = ["Downloads", "JSON", "VersionParsing"]
git-tree-sha1 = "6e47d11ea2776bc5627421d59cdcc1296c058071"
uuid = "8f4d0f93-b110-5947-807f-2305c1781a2d"
version = "1.7.0"

[[deps.ConstructionBase]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "59d00b3139a9de4eb961057eabb65ac6522be954"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.4.0"

[[deps.Contour]]
deps = ["StaticArrays"]
git-tree-sha1 = "9f02045d934dc030edad45944ea80dbd1f0ebea7"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.5.7"

[[deps.CoordinateTransformations]]
deps = ["LinearAlgebra", "StaticArrays"]
git-tree-sha1 = "681ea870b918e7cff7111da58791d7f718067a19"
uuid = "150eb455-5306-5404-9cee-2592286d6298"
version = "0.6.2"

[[deps.Crayons]]
git-tree-sha1 = "249fe38abf76d48563e2f4556bebd215aa317e15"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.1.1"

[[deps.CustomUnitRanges]]
git-tree-sha1 = "1a3f97f907e6dd8983b744d2642651bb162a3f7a"
uuid = "dc8bdbbb-1ca9-579f-8c36-e416f6a65cce"
version = "1.0.2"

[[deps.DataAPI]]
git-tree-sha1 = "fb5f5316dd3fd4c5e7c30a24d50643b73e37cd40"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.10.0"

[[deps.DataFrames]]
deps = ["Compat", "DataAPI", "Future", "InvertedIndices", "IteratorInterfaceExtensions", "LinearAlgebra", "Markdown", "Missings", "PooledArrays", "PrettyTables", "Printf", "REPL", "Reexport", "SortingAlgorithms", "Statistics", "TableTraits", "Tables", "Unicode"]
git-tree-sha1 = "daa21eb85147f72e41f6352a57fccea377e310a9"
uuid = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
version = "1.3.4"

[[deps.DataStructures]]
deps = ["Compat", "InteractiveUtils", "OrderedCollections"]
git-tree-sha1 = "d1fff3a548102f48987a52a2e0d114fa97d730f0"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.18.13"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"

[[deps.DensityInterface]]
deps = ["InverseFunctions", "Test"]
git-tree-sha1 = "80c3e8639e3353e5d2912fb3a1916b8455e2494b"
uuid = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
version = "0.4.0"

[[deps.Distances]]
deps = ["LinearAlgebra", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "3258d0659f812acde79e8a74b11f17ac06d0ca04"
uuid = "b4f34e82-e78d-54a5-968a-f98e89d6e8f7"
version = "0.10.7"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"

[[deps.Distributions]]
deps = ["ChainRulesCore", "DensityInterface", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "SparseArrays", "SpecialFunctions", "Statistics", "StatsBase", "StatsFuns", "Test"]
git-tree-sha1 = "d530092b57aef8b96b27694e51c575b09c7f0b2e"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.64"

[[deps.DocStringExtensions]]
deps = ["LibGit2"]
git-tree-sha1 = "b19534d1895d702889b219c382a6e18010797f0b"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.8.6"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.6.0"

[[deps.DualNumbers]]
deps = ["Calculus", "NaNMath", "SpecialFunctions"]
git-tree-sha1 = "5837a837389fccf076445fce071c8ddaea35a566"
uuid = "fa6b7ba4-c1ee-5f82-b5fc-ecf0adba8f74"
version = "0.6.8"

[[deps.EarCut_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "3f3a2501fa7236e9b911e0f7a588c657e822bb6d"
uuid = "5ae413db-bbd1-5e63-b57d-d24a61df00f5"
version = "2.2.3+0"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "bad72f730e9e91c08d9427d5e8db95478a3c323d"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.4.8+0"

[[deps.FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "b57e3acbe22f8484b4b5ff66a7499717fe1a9cc8"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.1"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "Pkg", "Zlib_jll", "libass_jll", "libfdk_aac_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "d8a578692e3077ac998b50c0217dfd67f21d1e5f"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "4.4.0+0"

[[deps.FFTViews]]
deps = ["CustomUnitRanges", "FFTW"]
git-tree-sha1 = "cbdf14d1e8c7c8aacbe8b19862e0179fd08321c2"
uuid = "4f61f5a4-77b1-5117-aa51-3ab5ef4ef0cd"
version = "0.3.2"

[[deps.FFTW]]
deps = ["AbstractFFTs", "FFTW_jll", "LinearAlgebra", "MKL_jll", "Preferences", "Reexport"]
git-tree-sha1 = "90630efff0894f8142308e334473eba54c433549"
uuid = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
version = "1.5.0"

[[deps.FFTW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "c6033cc3892d0ef5bb9cd29b7f2f0331ea5184ea"
uuid = "f5851436-0d7a-5f13-b9de-f02708fd171a"
version = "3.3.10+0"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "9267e5f50b0e12fdfd5a2455534345c4cf2c7f7a"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.14.0"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"

[[deps.FillArrays]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "Statistics"]
git-tree-sha1 = "246621d23d1f43e3b9c368bf3b72b2331a27c286"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "0.13.2"

[[deps.FixedPointNumbers]]
deps = ["Statistics"]
git-tree-sha1 = "335bfdceacc84c5cdf16aadc768aa5ddfc5383cc"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.4"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "21efd19106a55620a188615da6d3d06cd7f6ee03"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.13.93+0"

[[deps.Formatting]]
deps = ["Printf"]
git-tree-sha1 = "8339d61043228fdd3eb658d86c926cb282ae72a8"
uuid = "59287772-0a20-5a39-b81b-1366585eb4c0"
version = "0.4.2"

[[deps.FreeType]]
deps = ["CEnum", "FreeType2_jll"]
git-tree-sha1 = "cabd77ab6a6fdff49bfd24af2ebe76e6e018a2b4"
uuid = "b38be410-82b0-50bf-ab77-7b57e271db43"
version = "4.0.0"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "87eb71354d8ec1a96d4a7636bd57a7347dde3ef9"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.10.4+0"

[[deps.FreeTypeAbstraction]]
deps = ["ColorVectorSpace", "Colors", "FreeType", "GeometryBasics"]
git-tree-sha1 = "b5c7fe9cea653443736d264b85466bad8c574f4a"
uuid = "663a7486-cb36-511b-a19d-713bb74d65c9"
version = "0.9.9"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "aa31987c2ba8704e23c6c8ba8a4f769d5d7e4f91"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.10+0"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"

[[deps.GeometryBasics]]
deps = ["EarCut_jll", "IterTools", "LinearAlgebra", "StaticArrays", "StructArrays", "Tables"]
git-tree-sha1 = "83ea630384a13fc4f002b77690bc0afeb4255ac9"
uuid = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
version = "0.4.2"

[[deps.Gettext_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll", "Pkg", "XML2_jll"]
git-tree-sha1 = "9b02998aba7bf074d14de89f9d37ca24a1a0b046"
uuid = "78b55507-aeef-58d4-861c-77aaff3498b1"
version = "0.21.0+0"

[[deps.Ghostscript_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "78e2c69783c9753a91cdae88a8d432be85a2ab5e"
uuid = "61579ee1-b43e-5ca0-a5da-69d92c66a64b"
version = "9.55.0+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "Gettext_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "a32d672ac2c967f3deb8a81d828afc739c838a06"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.68.3+2"

[[deps.Graphics]]
deps = ["Colors", "LinearAlgebra", "NaNMath"]
git-tree-sha1 = "d61890399bc535850c4bf08e4e0d3a7ad0f21cbd"
uuid = "a2bd30eb-e257-5431-a919-1863eab51364"
version = "1.1.2"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "344bf40dcab1073aca04aa0df4fb092f920e4011"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.14+0"

[[deps.Graphs]]
deps = ["ArnoldiMethod", "Compat", "DataStructures", "Distributed", "Inflate", "LinearAlgebra", "Random", "SharedArrays", "SimpleTraits", "SparseArrays", "Statistics"]
git-tree-sha1 = "db5c7e27c0d46fd824d470a3c32a4fc6c935fa96"
uuid = "86223c79-3864-5bf0-83f7-82e725a168b6"
version = "1.7.1"

[[deps.GridLayoutBase]]
deps = ["GeometryBasics", "InteractiveUtils", "Observables"]
git-tree-sha1 = "9d9c9b62f0f63242b8f5a9c33bbcda5f3ac5c551"
uuid = "3955a311-db13-416c-9275-1d80ed98e5e9"
version = "0.7.10"

[[deps.Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[deps.HDF5]]
deps = ["Compat", "HDF5_jll", "Libdl", "Mmap", "Random", "Requires"]
git-tree-sha1 = "9ffc57b9bb643bf3fce34f3daf9ff506ed2d8b7a"
uuid = "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"
version = "0.16.10"

[[deps.HDF5_jll]]
deps = ["Artifacts", "JLLWrappers", "LibCURL_jll", "Libdl", "OpenSSL_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "bab67c0d1c4662d2c4be8c6007751b0b6111de5c"
uuid = "0234f1f7-429e-5d53-9886-15a909be8d59"
version = "1.12.1+0"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Pkg"]
git-tree-sha1 = "129acf094d168394e80ee1dc4bc06ec835e510a3"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "2.8.1+1"

[[deps.HypergeometricFunctions]]
deps = ["DualNumbers", "LinearAlgebra", "SpecialFunctions", "Test"]
git-tree-sha1 = "cb7099a0109939f16a4d3b572ba8396b1f6c7c31"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.10"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "8d511d5b81240fc8e6802386302675bdf47737b9"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.4"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "c47c5fa4c5308f27ccaac35504858d8914e102f9"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "0.9.4"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "f7be53659ab06ddc986428d3a9dcc95f6fa6705a"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "0.2.2"

[[deps.ImageAxes]]
deps = ["AxisArrays", "ImageBase", "ImageCore", "Reexport", "SimpleTraits"]
git-tree-sha1 = "c54b581a83008dc7f292e205f4c409ab5caa0f04"
uuid = "2803e5a7-5153-5ecf-9a86-9b4c37f5f5ac"
version = "0.6.10"

[[deps.ImageBase]]
deps = ["ImageCore", "Reexport"]
git-tree-sha1 = "b51bb8cae22c66d0f6357e3bcb6363145ef20835"
uuid = "c817782e-172a-44cc-b673-b171935fbb9e"
version = "0.1.5"

[[deps.ImageContrastAdjustment]]
deps = ["ImageCore", "ImageTransformations", "Parameters"]
git-tree-sha1 = "0d75cafa80cf22026cea21a8e6cf965295003edc"
uuid = "f332f351-ec65-5f6a-b3d1-319c6670881a"
version = "0.3.10"

[[deps.ImageCore]]
deps = ["AbstractFFTs", "ColorVectorSpace", "Colors", "FixedPointNumbers", "Graphics", "MappedArrays", "MosaicViews", "OffsetArrays", "PaddedViews", "Reexport"]
git-tree-sha1 = "acf614720ef026d38400b3817614c45882d75500"
uuid = "a09fc81d-aa75-5fe9-8630-4744c3626534"
version = "0.9.4"

[[deps.ImageDistances]]
deps = ["Distances", "ImageCore", "ImageMorphology", "LinearAlgebra", "Statistics"]
git-tree-sha1 = "b1798a4a6b9aafb530f8f0c4a7b2eb5501e2f2a3"
uuid = "51556ac3-7006-55f5-8cb3-34580c88182d"
version = "0.2.16"

[[deps.ImageFiltering]]
deps = ["CatIndices", "ComputationalResources", "DataStructures", "FFTViews", "FFTW", "ImageBase", "ImageCore", "LinearAlgebra", "OffsetArrays", "Reexport", "SparseArrays", "StaticArrays", "Statistics", "TiledIteration"]
git-tree-sha1 = "15bd05c1c0d5dbb32a9a3d7e0ad2d50dd6167189"
uuid = "6a3955dd-da59-5b1f-98d4-e7296123deb5"
version = "0.7.1"

[[deps.ImageIO]]
deps = ["FileIO", "IndirectArrays", "JpegTurbo", "LazyModules", "Netpbm", "OpenEXR", "PNGFiles", "QOI", "Sixel", "TiffImages", "UUIDs"]
git-tree-sha1 = "342f789fd041a55166764c351da1710db97ce0e0"
uuid = "82e4d734-157c-48bb-816b-45c225c6df19"
version = "0.6.6"

[[deps.ImageMagick]]
deps = ["FileIO", "ImageCore", "ImageMagick_jll", "InteractiveUtils", "Libdl", "Pkg", "Random"]
git-tree-sha1 = "5bc1cb62e0c5f1005868358db0692c994c3a13c6"
uuid = "6218d12a-5da1-5696-b52f-db25d2ecc6d1"
version = "1.2.1"

[[deps.ImageMagick_jll]]
deps = ["Artifacts", "Ghostscript_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pkg", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "f025b79883f361fa1bd80ad132773161d231fd9f"
uuid = "c73af94c-d91f-53ed-93a7-00f77d67a9d7"
version = "6.9.12+2"

[[deps.ImageMetadata]]
deps = ["AxisArrays", "ImageAxes", "ImageBase", "ImageCore"]
git-tree-sha1 = "36cbaebed194b292590cba2593da27b34763804a"
uuid = "bc367c6b-8a6b-528e-b4bd-a4b897500b49"
version = "0.9.8"

[[deps.ImageMorphology]]
deps = ["ImageCore", "LinearAlgebra", "Requires", "TiledIteration"]
git-tree-sha1 = "e7c68ab3df4a75511ba33fc5d8d9098007b579a8"
uuid = "787d08f9-d448-5407-9aad-5290dd7ab264"
version = "0.3.2"

[[deps.ImageQualityIndexes]]
deps = ["ImageContrastAdjustment", "ImageCore", "ImageDistances", "ImageFiltering", "LazyModules", "OffsetArrays", "Statistics"]
git-tree-sha1 = "40c9e991dbe0782a1422e6dca6c487158f3ca848"
uuid = "2996bd0c-7a13-11e9-2da2-2f5ce47296a9"
version = "0.3.2"

[[deps.ImageSegmentation]]
deps = ["Clustering", "DataStructures", "Distances", "Graphs", "ImageCore", "ImageFiltering", "ImageMorphology", "LinearAlgebra", "MetaGraphs", "RegionTrees", "SimpleWeightedGraphs", "StaticArrays", "Statistics"]
git-tree-sha1 = "36832067ea220818d105d718527d6ed02385bf22"
uuid = "80713f31-8817-5129-9cf8-209ff8fb23e1"
version = "1.7.0"

[[deps.ImageShow]]
deps = ["Base64", "FileIO", "ImageBase", "ImageCore", "OffsetArrays", "StackViews"]
git-tree-sha1 = "b563cf9ae75a635592fc73d3eb78b86220e55bd8"
uuid = "4e3cecfd-b093-5904-9786-8bbb286a6a31"
version = "0.3.6"

[[deps.ImageTransformations]]
deps = ["AxisAlgorithms", "ColorVectorSpace", "CoordinateTransformations", "ImageBase", "ImageCore", "Interpolations", "OffsetArrays", "Rotations", "StaticArrays"]
git-tree-sha1 = "42fe8de1fe1f80dab37a39d391b6301f7aeaa7b8"
uuid = "02fcd773-0e25-5acc-982a-7f6622650795"
version = "0.9.4"

[[deps.Images]]
deps = ["Base64", "FileIO", "Graphics", "ImageAxes", "ImageBase", "ImageContrastAdjustment", "ImageCore", "ImageDistances", "ImageFiltering", "ImageIO", "ImageMagick", "ImageMetadata", "ImageMorphology", "ImageQualityIndexes", "ImageSegmentation", "ImageShow", "ImageTransformations", "IndirectArrays", "IntegralArrays", "Random", "Reexport", "SparseArrays", "StaticArrays", "Statistics", "StatsBase", "TiledIteration"]
git-tree-sha1 = "03d1301b7ec885b266c0f816f338368c6c0b81bd"
uuid = "916415d5-f1e6-5110-898d-aaa5f9f070e0"
version = "0.25.2"

[[deps.Imath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "87f7662e03a649cffa2e05bf19c303e168732d3e"
uuid = "905a6f67-0a94-5f89-b386-d35d92009cd1"
version = "3.1.2+0"

[[deps.IndirectArrays]]
git-tree-sha1 = "012e604e1c7458645cb8b436f8fba789a51b257f"
uuid = "9b13fd28-a010-5f03-acff-a1bbcff69959"
version = "1.0.0"

[[deps.Inflate]]
git-tree-sha1 = "f5fc07d4e706b84f72d54eedcc1c13d92fb0871c"
uuid = "d25df0c9-e2be-5dd7-82c8-3ad0b3e990b9"
version = "0.1.2"

[[deps.IntegralArrays]]
deps = ["ColorTypes", "FixedPointNumbers", "IntervalSets"]
git-tree-sha1 = "be8e690c3973443bec584db3346ddc904d4884eb"
uuid = "1d092043-8f09-5a30-832f-7509e371ab51"
version = "0.1.5"

[[deps.IntelOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "d979e54b71da82f3a65b62553da4fc3d18c9004c"
uuid = "1d5cc7b8-4909-519e-a0f8-d0f5ad9712d0"
version = "2018.0.3+2"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"

[[deps.Interpolations]]
deps = ["AxisAlgorithms", "ChainRulesCore", "LinearAlgebra", "OffsetArrays", "Random", "Ratios", "Requires", "SharedArrays", "SparseArrays", "StaticArrays", "WoodburyMatrices"]
git-tree-sha1 = "b7bc05649af456efc75d178846f47006c2c4c3c7"
uuid = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
version = "0.13.6"

[[deps.IntervalSets]]
deps = ["Dates", "Random", "Statistics"]
git-tree-sha1 = "57af5939800bce15980bddd2426912c4f83012d8"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.7.1"

[[deps.InverseFunctions]]
deps = ["Test"]
git-tree-sha1 = "b3364212fb5d870f724876ffcd34dd8ec6d98918"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.7"

[[deps.InvertedIndices]]
git-tree-sha1 = "bee5f1ef5bf65df56bdd2e40447590b272a5471f"
uuid = "41ab1584-1d38-5bbf-9106-f11c6c58b48f"
version = "1.1.0"

[[deps.IrrationalConstants]]
git-tree-sha1 = "7fd44fd4ff43fc60815f8e764c0f352b83c49151"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.1.1"

[[deps.Isoband]]
deps = ["isoband_jll"]
git-tree-sha1 = "f9b6d97355599074dc867318950adaa6f9946137"
uuid = "f1662d9f-8043-43de-a69a-05efc1cc6ff4"
version = "0.1.1"

[[deps.IterTools]]
git-tree-sha1 = "fa6287a4469f5e048d763df38279ee729fbd44e5"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.4.0"

[[deps.IterativeSolvers]]
deps = ["LinearAlgebra", "Printf", "Random", "RecipesBase", "SparseArrays"]
git-tree-sha1 = "1169632f425f79429f245113b775a0e3d121457c"
uuid = "42fd0dbc-a981-5370-80f2-aaf504508153"
version = "0.9.2"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLD2]]
deps = ["FileIO", "MacroTools", "Mmap", "OrderedCollections", "Pkg", "Printf", "Reexport", "TranscodingStreams", "UUIDs"]
git-tree-sha1 = "81b9477b49402b47fbe7f7ae0b252077f53e4a08"
uuid = "033835bb-8acc-5ee8-8aae-3f567f8a3819"
version = "0.4.22"

[[deps.JLLWrappers]]
deps = ["Preferences"]
git-tree-sha1 = "abc9885a7ca2052a736a600f7fa66209f96506e1"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.4.1"

[[deps.JSON]]
deps = ["Dates", "Mmap", "Parsers", "Unicode"]
git-tree-sha1 = "3c837543ddb02250ef42f4738347454f95079d4e"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "0.21.3"

[[deps.JpegTurbo]]
deps = ["CEnum", "FileIO", "ImageCore", "JpegTurbo_jll", "TOML"]
git-tree-sha1 = "a77b273f1ddec645d1b7c4fd5fb98c8f90ad10a5"
uuid = "b835a17e-a41a-41e7-81f0-2f016b05efe0"
version = "0.1.1"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "b53380851c6e6664204efb2e62cd24fa5c47e4ba"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "2.1.2+0"

[[deps.KernelDensity]]
deps = ["Distributions", "DocStringExtensions", "FFTW", "Interpolations", "StatsBase"]
git-tree-sha1 = "591e8dc09ad18386189610acafb970032c519707"
uuid = "5ab0869b-81aa-558d-bb23-cbf5423bbe9b"
version = "0.6.3"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "f6250b16881adf048549549fba48b1161acdac8c"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.1+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "bf36f528eec6634efc60d7ec062008f171071434"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "3.0.0+1"

[[deps.LZO_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e5b909bcf985c5e2605737d2ce278ed791b89be6"
uuid = "dd4b983a-f0e5-5f8d-a1b7-129d4a5fb1ac"
version = "2.10.1+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "f2355693d6778a178ade15952b7ac47a4ff97996"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.3.0"

[[deps.LazyArtifacts]]
deps = ["Artifacts", "Pkg"]
uuid = "4af54fe1-eca0-43a8-85a7-787d91b784e3"

[[deps.LazyModules]]
git-tree-sha1 = "a560dd966b386ac9ae60bdd3a3d3a326062d3c3e"
uuid = "8cdb02fc-e678-4876-92c5-9defec4f444e"
version = "0.3.1"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.3"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "7.84.0+0"

[[deps.LibGit2]]
deps = ["Base64", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "MbedTLS_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.10.2+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "0b4a5d71f3e5200a7dff793393e09dfc2d874290"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.2.2+1"

[[deps.Libgcrypt_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libgpg_error_jll", "Pkg"]
git-tree-sha1 = "64613c82a59c120435c067c2b809fc61cf5166ae"
uuid = "d4300ac3-e22c-5743-9152-c294e39db1e4"
version = "1.8.7+0"

[[deps.Libgpg_error_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "c333716e46366857753e273ce6a69ee0945a6db9"
uuid = "7add5ba3-2f88-524e-9cd5-f83b8a55f7b8"
version = "1.42.0+0"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "42b62845d70a619f063a7da093d995ec8e15e778"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.16.1+1"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "9c30530bf0effd46e15e0fdcf2b8636e78cbbd73"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.35.0+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "Pkg", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "3eb79b0ca5764d4799c06699573fd8f533259713"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.4.0+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "7f3efec06033682db852f8b3bc3c1d2b0a0ab066"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.36.0+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"

[[deps.LogExpFunctions]]
deps = ["ChainRulesCore", "ChangesOfVariables", "DocStringExtensions", "InverseFunctions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "09e4b894ce6a976c354a69041a04748180d43637"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.15"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"

[[deps.MAT]]
deps = ["BufferedStreams", "CodecZlib", "HDF5", "SparseArrays"]
git-tree-sha1 = "971be550166fe3f604d28715302b58a3f7293160"
uuid = "23992714-dd62-5051-b70f-ba57cb901cac"
version = "0.10.3"

[[deps.MKL_jll]]
deps = ["Artifacts", "IntelOpenMP_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "Pkg"]
git-tree-sha1 = "e595b205efd49508358f7dc670a940c790204629"
uuid = "856f044c-d86e-5d09-b602-aeab76dc8ba7"
version = "2022.0.0+0"

[[deps.MacroTools]]
deps = ["Markdown", "Random"]
git-tree-sha1 = "3d3e902b31198a27340d0bf00d6ac452866021cf"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.9"

[[deps.Makie]]
deps = ["Animations", "Base64", "ColorBrewer", "ColorSchemes", "ColorTypes", "Colors", "Contour", "Distributions", "DocStringExtensions", "FFMPEG", "FileIO", "FixedPointNumbers", "Formatting", "FreeType", "FreeTypeAbstraction", "GeometryBasics", "GridLayoutBase", "ImageIO", "IntervalSets", "Isoband", "KernelDensity", "LaTeXStrings", "LinearAlgebra", "MakieCore", "Markdown", "Match", "MathTeXEngine", "Observables", "OffsetArrays", "Packing", "PlotUtils", "PolygonOps", "Printf", "Random", "RelocatableFolders", "Serialization", "Showoff", "SignedDistanceFields", "SparseArrays", "Statistics", "StatsBase", "StatsFuns", "StructArrays", "UnicodeFun"]
git-tree-sha1 = "b0946fd8f4f981210980bef0a7ed63ab5fb4206f"
uuid = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
version = "0.17.8"

[[deps.MakieCore]]
deps = ["Observables"]
git-tree-sha1 = "469221640e5e798b52877fd12c596204cee05df1"
uuid = "20f20a25-4f0e-4fdf-b5d1-57303727442b"
version = "0.3.4"

[[deps.MappedArrays]]
git-tree-sha1 = "e8b359ef06ec72e8c030463fe02efe5527ee5142"
uuid = "dbb5928d-eab1-5f90-85c2-b9b0edb7c900"
version = "0.4.1"

[[deps.Markdown]]
deps = ["Base64"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"

[[deps.Match]]
git-tree-sha1 = "1d9bc5c1a6e7ee24effb93f175c9342f9154d97f"
uuid = "7eb4fadd-790c-5f42-8a69-bfa0b872bfbf"
version = "1.2.0"

[[deps.MathTeXEngine]]
deps = ["AbstractTrees", "Automa", "DataStructures", "FreeTypeAbstraction", "GeometryBasics", "LaTeXStrings", "REPL", "RelocatableFolders", "Test"]
git-tree-sha1 = "114ef48a73aea632b8aebcb84f796afcc510ac7c"
uuid = "0a4f8689-d25c-4efe-a92b-7142dfc1aa53"
version = "0.4.3"

[[deps.MbedTLS_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"
version = "2.28.0+0"

[[deps.MetaGraphs]]
deps = ["Graphs", "JLD2", "Random"]
git-tree-sha1 = "2af69ff3c024d13bde52b34a2a7d6887d4e7b438"
uuid = "626554b9-1ddb-594c-aa3c-2596fe9399a5"
version = "0.7.1"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "bf210ce90b6c9eed32d25dbcae1ebc565df2687f"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.0.2"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"

[[deps.MosaicViews]]
deps = ["MappedArrays", "OffsetArrays", "PaddedViews", "StackViews"]
git-tree-sha1 = "b34e3bc3ca7c94914418637cb10cc4d1d80d877d"
uuid = "e94cdb99-869f-56ef-bcf0-1ae2bcbe0389"
version = "0.3.3"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2022.2.1"

[[deps.NRRD]]
deps = ["CodecZlib", "FileIO", "ImageAxes", "ImageCore", "Mmap", "Printf", "Quaternions", "StaticArrays", "Unitful"]
git-tree-sha1 = "e8e1df13751ce6d1fbe86dae509184fa709676ee"
uuid = "9bb6cfbd-7763-5393-b1b5-1c8e09872146"
version = "0.6.4"

[[deps.NaNMath]]
git-tree-sha1 = "737a5957f387b17e74d4ad2f440eb330b39a62c5"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.0.0"

[[deps.NearestNeighbors]]
deps = ["Distances", "StaticArrays"]
git-tree-sha1 = "0e353ed734b1747fc20cd4cba0edd9ac027eff6a"
uuid = "b8a86587-4115-5ab1-83bc-aa920d37bbce"
version = "0.4.11"

[[deps.Netpbm]]
deps = ["FileIO", "ImageCore"]
git-tree-sha1 = "18efc06f6ec36a8b801b23f076e3c6ac7c3bf153"
uuid = "f09324ee-3d7c-5217-9330-fc30815ba969"
version = "1.0.2"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.2.0"

[[deps.Observables]]
git-tree-sha1 = "dfd8d34871bc3ad08cd16026c1828e271d554db9"
uuid = "510215fc-4207-5dde-b226-833fc4488ee2"
version = "0.5.1"

[[deps.OffsetArrays]]
deps = ["Adapt"]
git-tree-sha1 = "1ea784113a6aa054c5ebd95945fa5e52c2f378e7"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.12.7"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "887579a3eb005446d514ab7aeac5d1d027658b8f"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.5+1"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.20+0"

[[deps.OpenEXR]]
deps = ["Colors", "FileIO", "OpenEXR_jll"]
git-tree-sha1 = "327f53360fdb54df7ecd01e96ef1983536d1e633"
uuid = "52e1d378-f018-4a11-a4be-720524705ac7"
version = "0.3.2"

[[deps.OpenEXR_jll]]
deps = ["Artifacts", "Imath_jll", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "923319661e9a22712f24596ce81c54fc0366f304"
uuid = "18a262bb-aa17-5467-a713-aee519bc75cb"
version = "3.1.1+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.1+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "9a36165cf84cff35851809a40a928e1103702013"
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "1.1.16+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "13652491f6856acfd2db29360e1bbcd4565d04f1"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.5+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "51a08fb14ec28da2ec7a927c4337e4332c2a4720"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.3.2+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "85f8e6578bf1f9ee0d11e7bb1b1456435479d47c"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.4.1"

[[deps.PCRE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "b2a7af664e098055a7529ad1a900ded962bca488"
uuid = "2f80f16e-611a-54ab-bc61-aa92de5b98fc"
version = "8.44.0+0"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "9351c1a6c0e922cc862bd96822a98c9029a6d142"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.15"

[[deps.PNGFiles]]
deps = ["Base64", "CEnum", "ImageCore", "IndirectArrays", "OffsetArrays", "libpng_jll"]
git-tree-sha1 = "e925a64b8585aa9f4e3047b8d2cdc3f0e79fd4e4"
uuid = "f57f5aa1-a3ce-4bc8-8ab9-96f992907883"
version = "0.3.16"

[[deps.Packing]]
deps = ["GeometryBasics"]
git-tree-sha1 = "1155f6f937fa2b94104162f01fa400e192e4272f"
uuid = "19eb6ba3-879d-56ad-ad62-d5c202156566"
version = "0.4.2"

[[deps.PaddedViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "03a7a85b76381a3d04c7a1656039197e70eda03d"
uuid = "5432bcbf-9aad-5242-b902-cca2824c8663"
version = "0.5.11"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "3a121dfbba67c94a5bec9dde613c3d0cbcf3a12b"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.50.3+0"

[[deps.Parameters]]
deps = ["OrderedCollections", "UnPack"]
git-tree-sha1 = "34c0e9ad262e5f7fc75b10a9952ca7692cfc5fbe"
uuid = "d96e819e-fc66-5662-9728-84c9c7592b0a"
version = "0.12.3"

[[deps.Parsers]]
deps = ["Dates"]
git-tree-sha1 = "0044b23da09b5608b4ecacb4e5e6c6332f833a7e"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.3.2"

[[deps.Pixman_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "b4f5d02549a10e20780a24fce72bea96b6329e29"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.40.1+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "REPL", "Random", "SHA", "Serialization", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.8.0"

[[deps.PkgVersion]]
deps = ["Pkg"]
git-tree-sha1 = "a7a7e1a88853564e551e4eba8650f8c38df79b37"
uuid = "eebad327-c553-4316-9ea0-9fa01ccd7688"
version = "0.1.1"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "Printf", "Random", "Reexport", "Statistics"]
git-tree-sha1 = "9888e59493658e476d3073f1ce24348bdc086660"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.3.0"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "JSON", "Logging", "Markdown", "Random", "Reexport", "UUIDs"]
git-tree-sha1 = "8d1f54886b9037091edf146b517989fc4a09efec"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.39"

[[deps.PolygonOps]]
git-tree-sha1 = "77b3d3605fc1cd0b42d95eba87dfcd2bf67d5ff6"
uuid = "647866c9-e3ac-4575-94e7-e3d426903924"
version = "0.1.2"

[[deps.PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "a6062fe4063cdafe78f4a0a81cfffb89721b30e7"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.4.2"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "47e5f437cc0e7ef2ce8406ce1e7e24d44915f88d"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.3.0"

[[deps.PrettyTables]]
deps = ["Crayons", "Formatting", "Markdown", "Reexport", "Tables"]
git-tree-sha1 = "dfb54c4e414caa595a1f2ed759b160f5a3ddcba5"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "1.3.1"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.ProgressMeter]]
deps = ["Distributed", "Printf"]
git-tree-sha1 = "d7a7aef8f8f2d537104f170139553b14dfe39fe9"
uuid = "92933f4c-e287-5a05-a399-4b506db050ca"
version = "1.7.2"

[[deps.PyCall]]
deps = ["Conda", "Dates", "Libdl", "LinearAlgebra", "MacroTools", "Serialization", "VersionParsing"]
git-tree-sha1 = "1fc929f47d7c151c839c5fc1375929766fb8edcc"
uuid = "438e738f-606a-5dbb-bf0a-cddfbfd45ab0"
version = "1.93.1"

[[deps.QOI]]
deps = ["ColorTypes", "FileIO", "FixedPointNumbers"]
git-tree-sha1 = "18e8f4d1426e965c7b532ddd260599e1510d26ce"
uuid = "4b34888f-f399-49d4-9bb3-47ed5cae4e65"
version = "1.0.0"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "78aadffb3efd2155af139781b8a8df1ef279ea39"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.4.2"

[[deps.Quaternions]]
deps = ["DualNumbers", "LinearAlgebra", "Random"]
git-tree-sha1 = "0b345302b17b0e694092621915de0e0dc7443a1a"
uuid = "94ee1d12-ae83-5a48-8b1c-48b8ff168ae0"
version = "0.4.9"

[[deps.REPL]]
deps = ["InteractiveUtils", "Markdown", "Sockets", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"

[[deps.Random]]
deps = ["SHA", "Serialization"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[[deps.RangeArrays]]
git-tree-sha1 = "b9039e93773ddcfc828f12aadf7115b4b4d225f5"
uuid = "b3c3ace0-ae52-54e7-9d0b-2c1406fd6b9d"
version = "0.3.2"

[[deps.Ratios]]
deps = ["Requires"]
git-tree-sha1 = "dc84268fe0e3335a62e315a3a7cf2afa7178a734"
uuid = "c84ed2f1-dad5-54f0-aa8e-dbefe2724439"
version = "0.4.3"

[[deps.RecipesBase]]
git-tree-sha1 = "6bf3f380ff52ce0832ddd3a2a7b9538ed1bcca7d"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.2.1"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RegionTrees]]
deps = ["IterTools", "LinearAlgebra", "StaticArrays"]
git-tree-sha1 = "4618ed0da7a251c7f92e869ae1a19c74a7d2a7f9"
uuid = "dee08c22-ab7f-5625-9660-a9af2021b33f"
version = "0.3.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "22c5201127d7b243b9ee1de3b43c408879dff60f"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "0.3.0"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "838a3a4188e2ded87a4f9f184b4b0d78a1e91cb7"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.0"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "bf3188feca147ce108c76ad82c2792c57abe7b1f"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.7.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "68db32dff12bb6127bac73c209881191bf0efbb7"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.3.0+0"

[[deps.Rotations]]
deps = ["LinearAlgebra", "Quaternions", "Random", "StaticArrays", "Statistics"]
git-tree-sha1 = "a167638e2cbd8ac41f9cd57282cab9b042fa26e6"
uuid = "6038ab10-8711-5258-84ad-4b1120ba62dc"
version = "1.3.0"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SIMD]]
git-tree-sha1 = "7dbc15af7ed5f751a82bf3ed37757adf76c32402"
uuid = "fdea26ae-647d-5447-a871-4b548cad5224"
version = "3.4.1"

[[deps.ScanByte]]
deps = ["Libdl", "SIMD"]
git-tree-sha1 = "8c3e2c64dac132efa8828b1b045a47cbf0881def"
uuid = "7b38b023-a4d7-4c5e-8d43-3f3097f304eb"
version = "0.3.2"

[[deps.ScikitLearn]]
deps = ["Compat", "Conda", "DataFrames", "Distributed", "IterTools", "LinearAlgebra", "MacroTools", "Parameters", "Printf", "PyCall", "Random", "ScikitLearnBase", "SparseArrays", "StatsBase", "VersionParsing"]
git-tree-sha1 = "ccb822ff4222fcf6ff43bbdbd7b80332690f168e"
uuid = "3646fa90-6ef7-5e7e-9f22-8aca16db6324"
version = "0.6.4"

[[deps.ScikitLearnBase]]
deps = ["LinearAlgebra", "Random", "Statistics"]
git-tree-sha1 = "7877e55c1523a4b336b433da39c8e8c08d2f221f"
uuid = "6e75b9c4-186b-50bd-896f-2d2496a4843e"
version = "0.5.0"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "0b4b7f1393cff97c33891da2a0bf69c6ed241fda"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.1.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"

[[deps.SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"

[[deps.Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[deps.SignedDistanceFields]]
deps = ["Random", "Statistics", "Test"]
git-tree-sha1 = "d263a08ec505853a5ff1c1ebde2070419e3f28e9"
uuid = "73760f76-fbc4-59ce-8f25-708e95d2df96"
version = "0.4.0"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "5d7e3f4e11935503d3ecaf7186eac40602e7d231"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.4"

[[deps.SimpleWeightedGraphs]]
deps = ["Graphs", "LinearAlgebra", "Markdown", "SparseArrays", "Test"]
git-tree-sha1 = "a6f404cc44d3d3b28c793ec0eb59af709d827e4e"
uuid = "47aef6b3-ad0c-573a-a1e2-d07658019622"
version = "1.2.1"

[[deps.Sixel]]
deps = ["Dates", "FileIO", "ImageCore", "IndirectArrays", "OffsetArrays", "REPL", "libsixel_jll"]
git-tree-sha1 = "8fb59825be681d451c246a795117f317ecbcaa28"
uuid = "45858cf5-a6b0-47a3-bbea-62219f50df47"
version = "0.1.2"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "b3363d7460f7d098ca0912c69b082f75625d7508"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.0.1"

[[deps.SparseArrays]]
deps = ["LinearAlgebra", "Random"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[deps.SpecialFunctions]]
deps = ["ChainRulesCore", "IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "d75bda01f8c31ebb72df80a46c88b25d1c79c56d"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.1.7"

[[deps.StackViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "46e589465204cd0c08b4bd97385e4fa79a0c770c"
uuid = "cae243ae-269e-4f55-b966-ac2d0dc13c15"
version = "0.1.1"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "Random", "StaticArraysCore", "Statistics"]
git-tree-sha1 = "9f8a5dc5944dc7fbbe6eb4180660935653b0a9d9"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.5.0"

[[deps.StaticArraysCore]]
git-tree-sha1 = "66fe9eb253f910fe8cf161953880cfdaef01cdf0"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.0.1"

[[deps.Statistics]]
deps = ["LinearAlgebra", "SparseArrays"]
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "2c11d7290036fe7aac9038ff312d3b3a2a5bf89e"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.4.0"

[[deps.StatsBase]]
deps = ["DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "48598584bacbebf7d30e20880438ed1d24b7c7d6"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.33.18"

[[deps.StatsFuns]]
deps = ["ChainRulesCore", "HypergeometricFunctions", "InverseFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "5783b877201a82fc0014cbf381e7e6eb130473a4"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "1.0.1"

[[deps.StructArrays]]
deps = ["Adapt", "DataAPI", "StaticArrays", "Tables"]
git-tree-sha1 = "ec47fb6069c57f1cee2f67541bf8f23415146de7"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.6.11"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.0"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "LinearAlgebra", "OrderedCollections", "TableTraits", "Test"]
git-tree-sha1 = "5ce79ce186cc678bbb5c5681ca3379d1ddae11a1"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.7.0"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.TiffImages]]
deps = ["ColorTypes", "DataStructures", "DocStringExtensions", "FileIO", "FixedPointNumbers", "IndirectArrays", "Inflate", "Mmap", "OffsetArrays", "PkgVersion", "ProgressMeter", "UUIDs"]
git-tree-sha1 = "fcf41697256f2b759de9380a7e8196d6516f0310"
uuid = "731e570b-9d59-4bfa-96dc-6df516fadf69"
version = "0.6.0"

[[deps.TiledIteration]]
deps = ["OffsetArrays"]
git-tree-sha1 = "5683455224ba92ef59db72d10690690f4a8dc297"
uuid = "06e1c1a7-607b-532d-9fad-de7d9aa2abac"
version = "0.3.1"

[[deps.TranscodingStreams]]
deps = ["Random", "Test"]
git-tree-sha1 = "216b95ea110b5972db65aa90f88d8d89dcb8851c"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.9.6"

[[deps.Tricks]]
git-tree-sha1 = "6bac775f2d42a611cdfcd1fb217ee719630c4175"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.6"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"

[[deps.UnPack]]
git-tree-sha1 = "387c1f73762231e86e0c9c5443ce3b4a0a9a0c2b"
uuid = "3a884ed6-31ef-47d7-9d2a-63182c4928ed"
version = "1.0.2"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["ConstructionBase", "Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "b649200e887a487468b71821e2644382699f1b0f"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.11.0"

[[deps.VersionParsing]]
git-tree-sha1 = "58d6e80b4ee071f5efd07fda82cb9fbe17200868"
uuid = "81def892-9a0e-5fdd-b105-ffc91e053289"
version = "1.3.0"

[[deps.WoodburyMatrices]]
deps = ["LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "de67fa59e33ad156a590055375a30b23c40299d3"
uuid = "efce3f68-66dc-5838-9240-27a6d6f5f9b6"
version = "0.5.5"

[[deps.XML2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libiconv_jll", "Pkg", "Zlib_jll"]
git-tree-sha1 = "58443b63fb7e465a8a7210828c91c08b92132dff"
uuid = "02c8fc9c-b97f-50b9-bbe4-9be30ff0a78a"
version = "2.9.14+0"

[[deps.XSLT_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libgcrypt_jll", "Libgpg_error_jll", "Libiconv_jll", "Pkg", "XML2_jll", "Zlib_jll"]
git-tree-sha1 = "91844873c4085240b95e795f692c4cec4d805f8a"
uuid = "aed1982a-8fda-507f-9586-7b0439959a61"
version = "1.1.34+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "5be649d550f3f4b95308bf0183b82e2582876527"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.6.9+4"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "4e490d5c960c314f33885790ed410ff3a94ce67e"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.9+4"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "4fe47bd2247248125c428978740e18a681372dd4"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.3+4"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll"]
git-tree-sha1 = "b7c0aa8c376b31e4852b360222848637f481f8c3"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.4+4"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libX11_jll"]
git-tree-sha1 = "19560f30fd49f4d4efbe7002a1037f8c43d43b96"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.10+4"

[[deps.Xorg_libpthread_stubs_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "6783737e45d3c59a4a4c4091f5f88cdcf0908cbb"
uuid = "14d82f49-176c-5ed1-bb49-ad3f5cbd8c74"
version = "0.1.0+3"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "XSLT_jll", "Xorg_libXau_jll", "Xorg_libXdmcp_jll", "Xorg_libpthread_stubs_jll"]
git-tree-sha1 = "daf17f441228e7a3833846cd048892861cff16d6"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.13.0+3"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "79c31e7844f6ecf779705fbc12146eb190b7d845"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.4.0+3"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.2.12+3"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e45044cd873ded54b6a5bac0eb5c971392cf1927"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.2+0"

[[deps.isoband_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "51b5eeb3f98367157a7a12a1fb0aa5328946c03c"
uuid = "9a68df92-36a6-505f-a73e-abb412b6bfb4"
version = "0.2.3+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "5982a94fcba20f02f42ace44b9894ee2b140fe47"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.15.1+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl", "OpenBLAS_jll"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.1.1+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "daacc84a041563f965be61859a36e17c4e4fcd55"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.2+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Zlib_jll"]
git-tree-sha1 = "94d180a6d2b5e55e447e2d27a29ed04fe79eb30c"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.38+0"

[[deps.libsixel_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "78736dab31ae7a53540a6b752efc61f77b304c5b"
uuid = "075b6546-f08a-558a-be8f-8157d0f608a5"
version = "1.8.6+1"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll", "Pkg"]
git-tree-sha1 = "b910cb81ef3fe6e78bf6acee440bda86fd6ae00c"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.7+1"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.48.0+0"

[[deps.p7zip_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.4.0+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "4fea590b89e6ec504593146bf8b988b2c00922b2"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "2021.5.5+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "ee567a171cce03570d77ad3a43e90218e38937a9"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "3.5.0+0"
"""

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
# ╠═1d62dee3-d6a0-4fbc-b50a-d835c2ed8a1d
# ╠═cb7f1a4b-8065-4b28-b443-ea36b7f825b6
# ╠═0187fb1c-bdda-43f1-bfcd-c2ce8b284608
# ╠═b9ef8122-4336-44b5-88df-32703a949a75
# ╠═98ff25bc-d799-4092-a7f5-caf281241f76
# ╠═c7be152f-db8c-4542-ac64-ed997838869d
# ╠═261fbe1d-a401-481f-92eb-093430e9f3e3
# ╠═73ca8bda-c9d8-499e-9787-53cfbeffae9f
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
# ╠═eb399776-39d4-4a0c-882d-2eb850b37f75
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
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
