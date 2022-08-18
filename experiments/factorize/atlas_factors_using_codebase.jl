### A Pluto.jl notebook ###
# v0.19.8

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

# ╔═╡ 6fc4a7ba-cfba-4b74-ab49-6c3bc836c973
using Pkg

# ╔═╡ 1c3a9cc2-fee7-4cf7-b8a7-789f95e86d27
Pkg.activate(joinpath(@__DIR__, "../../dev/"))

# ╔═╡ bfdadb62-cfbf-489f-9443-92f65456455e
begin
	Pkg.add("CairoMakie")
	using CairoMakie
end

# ╔═╡ b785ab66-016f-4db5-820d-a5470e07ea88
using LinearAlgebra

# ╔═╡ 9634876d-e608-453c-806d-1fed7b901aa8
using StatsBase: mean, median

# ╔═╡ 958f5664-a00f-11ec-3fd3-bb3baffd5581
using BSON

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

# ╔═╡ dc7d6b44-59c1-42ba-98e0-6fb1d44b4acb
md
"""
# Atlas factors using codebase

We are going to try to load the allen brain atlas ids into dimensions of both 89x95x80 and 354x378x320 using the function load_atlas in src/files.jl
"""

# ╔═╡ ece9ac51-2120-49ae-8cf8-3aa08c6ef4ed
import StatsBase

# ╔═╡ b29e363c-8c7e-4d70-8735-2809f722f538
using SerotoninNetworks

# ╔═╡ 6cf30fdb-7bae-471b-88e9-b1d991233065
DATAPATH = joinpath(@__DIR__, "../../data/")

# ╔═╡ 6c7109d5-3dd1-4197-a555-3f08d6b9987e
ATLAS_PATH = joinpath(DATAPATH, "25um_ABA_annotations.nrrd")


# ╔═╡ 0ba9b019-cdea-4fd1-a539-7e75aefa387e
md"""
### Load Atlas Alan Brain Regions
"""

# ╔═╡ c51519e9-ac85-4fea-929e-c027298adf5d
pleasework = load_atlas()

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

# ╔═╡ e7a154ca-af3a-47d8-a23b-e6c373ecd874
atlas_mask = zeros((90,95,80))

# ╔═╡ ab7b4909-f5d1-4522-a24c-9395e2114654
fives = zeros((5,5,5))

# ╔═╡ fe53bea2-bcb1-4a35-a696-41d20430096d
begin
	for i in range(1, 18)
		for j in range(1, 19)
			for k in range(1,16)
				id = atlas[i,j,k]
				filler = fill(id, (5,5,5))
				atlas_mask[(1+(i-1)*5): i*5, (1+(j-1)*5): j*5, (1+(k-1)*5): k*5] = filler
	
			end
		end
	end
end



# ╔═╡ 52f53d89-da8f-4d2d-9165-865f982a2e09
mean(atlas_mask)

# ╔═╡ 4132a825-63e1-4d7f-b78d-16a729419a1b
maximum(atlas_mask)

# ╔═╡ 5850b48d-e2a9-4dce-8281-fe6930b64081
minimum(atlas_mask)

# ╔═╡ 14f68a16-46cc-4254-a904-01553bde70b1
atlas_mask

# ╔═╡ 525a2aa2-6c4c-419d-99fb-1fe9d0f4dd74
size(atlas_mask)

# ╔═╡ 9a8f9451-fd00-4d84-a30c-70120906e9d0
md"""
## Load RAW CFOS
"""

# ╔═╡ e10bc963-023d-4340-b892-4e44a07e2b33
begin
	FOS_DATA = joinpath(DATAPATH, "cfos_data_update.bson")
	cfos_data = BSON.load(FOS_DATA)
	fos_raw = cfos_data[:X]
	dims = cfos_data[:dims]
end

# ╔═╡ 3248bab0-06a3-41c5-9d66-77ea6d25f313
cfos_data[:ids]

# ╔═╡ e3e9d9bc-3c3d-4f30-84cb-94d7442bf626
cfos_data[:X]

# ╔═╡ d543e7d1-26d8-4d1f-a8fa-7f0d86a8dafd
cfos_data

# ╔═╡ d488a287-9e2e-4403-8df9-89a5e7c4a850
size(fos_raw)

# ╔═╡ 364a174a-a3a4-4116-bc33-052add2d3502
fos_raw[1]

# ╔═╡ 40f98034-db1b-4efa-b04a-89a7eda9f7c3
md"""
More data pre processing. Including batch normilization and log tranform.
"""

# ╔═╡ 93c71daf-bbfb-45bd-9ba3-924356bc7384
X_batch = fos_raw ./ (sum(fos_raw, dims=2) / 1f6)

# ╔═╡ 512a2e3a-491a-4aa7-a1d6-01c6d63ab2cc
X_norm = log.(X_batch.+ 1)

# ╔═╡ cc016cf3-40da-4a39-9c2a-2219ec4a5bbd
X_tensor = reshape(X_norm, (168,89,95,80))

# ╔═╡ 94ce409c-89b1-4260-936e-8e29cc1cdcea
md"""
## Create Regions
"""

# ╔═╡ daee5969-2162-4d14-a12d-ae4541d212e6
# for region in range(1,211)
# 	for mouse in range(1,168)
		
# 	end
# end

# ╔═╡ 199b41d6-e732-48a0-83ee-dbe4fa090bc5
# x y z intensity atlas id
begin
	regions = Dict()
	for region in range(1,211)
		regions[region] = (atlas_mask .== region)
	end
	
	mouse_atlas_act = zeros(168, 211)
	for mouse in range(1,168)
		for region in range(1,211)
			region_mask = regions[region]
			mouse_atlas_act[mouse, region] = sum(dot(X_tensor[mouse, :, :, :], region_mask[1:89, :, :]))
		end
	end
end

# ╔═╡ f567ce7f-9ab1-4059-9dfb-c675aeeff753
mouse_atlas_act

# ╔═╡ 0812449c-d2c7-4dfe-80c2-0df8cd92be52
bson(joinpath(DATAPATH, "atlas_factors.bson"), Dict(:data=>mouse_atlas_act))

# ╔═╡ 17f0d678-64c8-408c-a6fa-485959b6fcb5
md"mouse: $(@bind mouse PlutoUI.Slider(1:168; show_value=true))"

# ╔═╡ fa68fb31-820c-4cb1-bdc8-9a872f9bdf86
md"Z position: $(@bind z PlutoUI.Slider(1:dims[3]; show_value=true))"

# ╔═╡ 3e28dce8-ab4f-413d-831a-bcf29ff95c41
begin
	f = Figure(resolution=(1100, 600), fontsize=14)
	CairoMakie.heatmap(f[1,1], atlas_mask[:, :, z], colorrange = (1, 211), colormap=:amp)
	CairoMakie.heatmap(f[1,2], X_tensor[mouse, :, :, z], colorrange = (-4, 4), colormap=:bluesreds)
	f
end

# ╔═╡ 0686424b-df70-4c13-851b-b4ce1d11b7cf
md"Z position: $(@bind z2 PlutoUI.Slider(1:dims[3]; show_value=true))"

# ╔═╡ c95ee0c4-6153-4562-bb1f-a96951ac7ff8
begin
	fig = Figure(resolution=(600, 600))
	ax = Axis(fig[1, 1])
	hm = heatmap!(fig[1,1], atlas_mask[:, :, z2], colorrange = (1, 211), colormap=:amp)
	cb = Colorbar(fig[1, 2], hm)

	fig
end

# ╔═╡ 38479367-f60a-48e0-825b-1ad20e838ab2


# ╔═╡ 19155bc4-f324-4df8-8fe6-5c3c34e78eeb
md"""
## Load RAW CFOS NEW
"""

# ╔═╡ cb85f521-cd04-4bb9-a6ff-85503190d254
begin
	FOS_DATA_n = joinpath(DATAPATH, "cfos_data_update.bson")
	cfos_data_n = BSON.load(FOS_DATA)
	fos_raw_n = cfos_data[:X]
	dims_N = cfos_data[:dims]
end

# ╔═╡ c8df2359-fd6d-46e9-8173-7f4eacca21e6
fos_raw_n

# ╔═╡ 378b0176-2073-4f31-be1e-4f7be87727fb
cfos_data_n

# ╔═╡ Cell order:
# ╠═dc7d6b44-59c1-42ba-98e0-6fb1d44b4acb
# ╠═6fc4a7ba-cfba-4b74-ab49-6c3bc836c973
# ╠═b785ab66-016f-4db5-820d-a5470e07ea88
# ╠═9634876d-e608-453c-806d-1fed7b901aa8
# ╠═ece9ac51-2120-49ae-8cf8-3aa08c6ef4ed
# ╠═958f5664-a00f-11ec-3fd3-bb3baffd5581
# ╠═bfdadb62-cfbf-489f-9443-92f65456455e
# ╠═40b4a582-04bd-419e-a16d-c45fc0098ec3
# ╠═a736272f-4802-408e-b99b-046ae10cdeed
# ╠═63737ad6-b700-4cae-b787-0e7c1439181c
# ╠═e3b5b96d-adf1-47f5-8abd-c3746be1d569
# ╠═1c3a9cc2-fee7-4cf7-b8a7-789f95e86d27
# ╠═b29e363c-8c7e-4d70-8735-2809f722f538
# ╠═6cf30fdb-7bae-471b-88e9-b1d991233065
# ╠═6c7109d5-3dd1-4197-a555-3f08d6b9987e
# ╠═0ba9b019-cdea-4fd1-a539-7e75aefa387e
# ╠═c51519e9-ac85-4fea-929e-c027298adf5d
# ╠═fbc174d2-6825-4114-a78f-eabadb7b9906
# ╠═7cbc9d20-db40-4430-8629-d9518034cf19
# ╠═1d62dee3-d6a0-4fbc-b50a-d835c2ed8a1d
# ╠═cb7f1a4b-8065-4b28-b443-ea36b7f825b6
# ╠═0187fb1c-bdda-43f1-bfcd-c2ce8b284608
# ╠═b9ef8122-4336-44b5-88df-32703a949a75
# ╠═98ff25bc-d799-4092-a7f5-caf281241f76
# ╠═e7a154ca-af3a-47d8-a23b-e6c373ecd874
# ╠═ab7b4909-f5d1-4522-a24c-9395e2114654
# ╠═fe53bea2-bcb1-4a35-a696-41d20430096d
# ╠═52f53d89-da8f-4d2d-9165-865f982a2e09
# ╠═4132a825-63e1-4d7f-b78d-16a729419a1b
# ╠═5850b48d-e2a9-4dce-8281-fe6930b64081
# ╠═14f68a16-46cc-4254-a904-01553bde70b1
# ╠═525a2aa2-6c4c-419d-99fb-1fe9d0f4dd74
# ╠═9a8f9451-fd00-4d84-a30c-70120906e9d0
# ╠═e10bc963-023d-4340-b892-4e44a07e2b33
# ╠═3248bab0-06a3-41c5-9d66-77ea6d25f313
# ╠═e3e9d9bc-3c3d-4f30-84cb-94d7442bf626
# ╠═d543e7d1-26d8-4d1f-a8fa-7f0d86a8dafd
# ╠═d488a287-9e2e-4403-8df9-89a5e7c4a850
# ╠═364a174a-a3a4-4116-bc33-052add2d3502
# ╠═40f98034-db1b-4efa-b04a-89a7eda9f7c3
# ╠═93c71daf-bbfb-45bd-9ba3-924356bc7384
# ╠═512a2e3a-491a-4aa7-a1d6-01c6d63ab2cc
# ╠═cc016cf3-40da-4a39-9c2a-2219ec4a5bbd
# ╠═3c1a17ed-a5c9-4682-a3ae-3e0925a092f9
# ╠═00ae330d-d572-4af3-942f-935a012ad2c1
# ╠═6ffbccdd-4764-4b45-b1f3-8ca288ea9a32
# ╠═94ce409c-89b1-4260-936e-8e29cc1cdcea
# ╠═daee5969-2162-4d14-a12d-ae4541d212e6
# ╠═199b41d6-e732-48a0-83ee-dbe4fa090bc5
# ╠═f567ce7f-9ab1-4059-9dfb-c675aeeff753
# ╠═0812449c-d2c7-4dfe-80c2-0df8cd92be52
# ╠═17f0d678-64c8-408c-a6fa-485959b6fcb5
# ╠═fa68fb31-820c-4cb1-bdc8-9a872f9bdf86
# ╠═3e28dce8-ab4f-413d-831a-bcf29ff95c41
# ╠═0686424b-df70-4c13-851b-b4ce1d11b7cf
# ╠═c95ee0c4-6153-4562-bb1f-a96951ac7ff8
# ╠═38479367-f60a-48e0-825b-1ad20e838ab2
# ╠═19155bc4-f324-4df8-8fe6-5c3c34e78eeb
# ╠═cb85f521-cd04-4bb9-a6ff-85503190d254
# ╠═c8df2359-fd6d-46e9-8173-7f4eacca21e6
# ╠═378b0176-2073-4f31-be1e-4f7be87727fb
