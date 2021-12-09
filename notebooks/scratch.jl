### A Pluto.jl notebook ###
# v0.16.4

using Markdown
using InteractiveUtils

# ╔═╡ f27e98a0-2d1c-11ec-1482-936d407ce535
begin
	using Pkg; 
	Pkg.instantiate()
	Pkg.activate("..")
	
	using Revise
	using NPZ
	
	include("../src/MouseStruct.jl")
	using .MouseStruct
end;

# ╔═╡ 07e6d4b6-6b4e-4fae-906e-378fc8b788f1
begin
	using Plots
	mouse = 4
end

# ╔═╡ fd5fdb0d-7925-4916-ac49-c5fbfdae386b
using StatsBase

# ╔═╡ 5b3c2593-585e-40f1-b247-c19f67d1d07c
using HDF5

# ╔═╡ 71521eca-eace-4cd8-ad07-9c0f056f19c6
begin
	NUM_MOSEQ_STATES = 50
end;

# ╔═╡ 9da1b7e9-a906-4972-8764-c8a33579102a
begin
	MICE_IDS_FULL = String[]
	for i in 1:190
		if i != 126
			push!(MICE_IDS_FULL, string(i))
		end
	end
end

# ╔═╡ c6ddbeb7-d3cc-4ab2-a4b5-3767faeb52d5
mice = process_mice(MICE_IDS_FULL);

# ╔═╡ 1a91c8ff-458a-45fe-8df3-45b90e9969a7
begin
	max_epochs = 12
	M = length(mice)
	B = NUM_MOSEQ_STATES
	
	sylls_list = []
	for K in 4:4:max_epochs
		sylls = syllable_distribution_by_epoch.(mice, K, NUM_MOSEQ_STATES)
		sylls_stack = zeros(M,B,K)
		for i in 1:M
			sylls_stack[i,:,:] = sylls[i] 
		end
		push!(sylls_list,sylls_stack)
	end
end;

# ╔═╡ 06a68f62-e6bb-44ad-81bd-2bd980d3aa16
typeof(mice[1].syllables)

# ╔═╡ 0ea99b40-c61c-4152-ad49-9e803b207f00
begin
	# Save to NPZ file format
	npzwrite("tensor_list_4k.npy", sylls_list[1])
end

# ╔═╡ 32367da0-3f24-4374-85c7-b861c7722392
begin
	drugs = drug.(mice)
	npzwrite("drugs.npy", drugs)
end

# ╔═╡ 025db5f2-bf99-48d6-9eff-d20ef21437cc
heatmap(sylls_list[1][mouse,:,:])

# ╔═╡ 29c205e5-d687-485a-b45e-ed5156a19712
heatmap(sylls_list[3][mouse,:,:])

# ╔═╡ c4023f18-408a-443f-ab91-f4ebfbc989b2
all_sylls = syllables.(mice)

# ╔═╡ 672dfd1f-e652-4100-9357-5ce105fb41e5
sylls_flat = vcat(all_sylls...)

# ╔═╡ 7dd361dc-77c0-4c89-8b38-5a70eefc080c
begin
	h = fit(Histogram, sylls_flat, 1:(NUM_MOSEQ_STATES+1))
	syll_usage = h.weights
	#npzwrite("syllable_usage.npy", syll_usage)
end

# ╔═╡ 0c5b6efc-2f96-4b2e-ad3b-596cd63a6689
# Sorting scalar behaviour by epoch and syllable usage
# We fix mouse and behaviour epoch
# We iterate through each frame
# Get the position of the mouse (as a bin: 1, 2, or 3)
# Get the velocity of the mouse (as a bin: 1, 2, or 3)
# Get the syllable of the mouse (as a bin: 1, 2, ... 50)


# We have a tensor of size M x B x P x K
# X[m,b,p,v,k] = [......]



# ╔═╡ 2ddf892c-97b3-497c-8d88-329d4a165ff4
begin
	PATH_DATA = "../data"
	PATH_MOSEQ = joinpath(PATH_DATA, "behaviour/")
	fname = joinpath(PATH_MOSEQ, "mouse_scalars.h5")
	fid = h5open(fname, "r")
	position_x = Dict()
	position_y = Dict()
	velocity = Dict()
	for key in keys(fid)
		position_x[key]= filter(!isnan, read(fid[key]["centroid_x_mm"]))
		position_y[key]= filter(!isnan, read(fid[key]["centroid_y_mm"]))
		velocity[key]= filter(!isnan, read(fid[key]["velocity_2d_mm"]))
	end
	close(fid)
end

# ╔═╡ 1ae0cf57-4adf-49a7-9177-be31481886a0
velocity

# ╔═╡ 85e10de5-903a-4168-b855-bc3858309d45
function get_radii(num_bins)
	num_bins = num_bins+1
	
	all_x = vcat([position_x[key] for key in keys(position_x)]...)
	all_y = vcat([position_y[key] for key in keys(position_y)]...)
	x̄ = mean(all_x)
	ȳ = mean(all_y)
	xmax = maximum(all_x)
	ymax = maximum(all_y)
	xmin = minimum(all_x)
	ymin = minimum(all_y)
	
	rx = (xmin-xmax)/2
	ry = (ymin-ymax)/2
	r = maximum([rx,ry])
	
	for key in keys(position_x)
		position_x[key] .-= x̄ #recenter
		position_y[key] .-= ȳ #recenter
	end
	
	rs = abs.([r*sqrt(1-x*(1/num_bins)) for x in num_bins-1:-1:1])
	
	return position_x, position_y, rs
end

# ╔═╡ 4ef68536-8f6c-4948-9fda-06b5d73993d0
mice[1].position

# ╔═╡ 6301bb3d-8224-4d6a-bfe8-40aac5b47db6
sqrt(110^2 + 110^2)

# ╔═╡ 47bdfd57-ec4a-4b36-a50e-05f5ae72bb73
_,_,rs = get_radii(3);

# ╔═╡ 5b498d58-17e0-484c-bddb-59557f59f17b
begin
	scatter(position_x["1"],position_y["1"],aspect_ratio=1)
	xₜ(t) = rs[3]*sin(t)
	yₜ(t) = rs[3]*cos(t)
	plot!(xₜ, yₜ, 0, 2π, leg=false, fill=(0,:blue),aspect_ratio=1,alpha=0.2)
	xₜ(t) = rs[2]*sin(t)
	yₜ(t) = rs[2]*cos(t)
	plot!(xₜ, yₜ, 0, 2π, leg=false, fill=(0,:red),aspect_ratio=1,alpha=0.2)
	xₜ(t) = rs[1]*sin(t)
	yₜ(t) = rs[1]*cos(t)
	plot!(xₜ, yₜ, 0, 2π, leg=false, fill=(0,:pink),aspect_ratio=1,alpha=0.2)
end

# ╔═╡ 335f23e4-1b3e-4f6b-b704-ac59500105c3
function get_position_bin(x,y)
	r = sqrt(x^2+y^2)
	for (i,ri) in enumerate(rs)
		if ri>r
			return i
		end
	end
	return (length(rs))
end

# ╔═╡ bd525a37-eda1-4c80-977b-ebe410afa029
get_position_bin(110,110)

# ╔═╡ 26f3f2fb-635e-4727-ba08-5d5fb89d2556
rs

# ╔═╡ 50ca0ac3-bf8a-479b-b63a-fae4acc805ca
begin
	xs = position_x["1"]
	ys = position_y["1"]
	pos_bin = get_position_bin.(xs,ys)
end;

# ╔═╡ 3da81f4a-adae-4daf-b1e4-d162a66e9571
begin
	hist = fit(Histogram, pos_bin, 1:4)
	plot(hist)
end

# ╔═╡ 16d20d7a-4183-40f5-a94a-4a03e3d17820
begin
	plot(1:1000,pos_bin[1:1000])
end

# ╔═╡ 255e85d5-e729-43ef-a5c3-1dcd831a6b1b
begin
	plot(1:1000,sqrt.(xs[1:1000].^2 .+ ys[1:1000].^2))
	hline!(rs)
end

# ╔═╡ 58371709-adbb-48f3-a412-412db0bc1c47
binindices(edges, data) = searchsortedlast.(Ref(edges), data)

# ╔═╡ 912a2c52-fbbd-478e-bc87-a188b03d3114
# begin
# 	m = 1
# 	num_v_bins = 2
	
# 	v_hist = fit(Histogram, mice[m].velocity, 1:(num_v_bins-1))
# 	v_binned = StatsBase.binindex.(Ref(v_hist), mice[m].velocity) 
# 	v_binned .+= 1

# 	covariates = [mice[m].syllables .+=1 , mice[m].position, v_binned]
	
# end

# ╔═╡ b0279c28-dc1d-4a53-8f52-ec9a1c189537
# begin
# 	T = zeros(50,3)
# 	for s in covariates[1]
# 		for p in covariates[2]
# 			T[s,p] += 1
# 		end
# 	end
#	heatmap(T)
# end;

# ╔═╡ 7bf6240d-b2df-4d94-9a58-d60a02dab9cf
# begin
# 	T = zeros(50,3)
# 	for s in covariates[1]
		
# end

# ╔═╡ ef86815f-6087-4c92-b5be-1eb0da37d0b8
# begin
# 	using DataFrames
# 	df = DataFrame(syllables = covariates[1][1:end-2], position = covariates[2][1:end-1], velocity=covariates[3])
# 	gdf = combine(groupby(df, [:syllables, :position, :velocity]), nrow => :count)
# end

# ╔═╡ e75b0731-d355-411b-885b-d7c85a8aca8d
# for row in eachrow(gdf)
# 	println(row)
# end

# ╔═╡ 4d99609e-5050-463a-9896-b16e715a14c6
unique(mice[4].syllables)

# ╔═╡ c06fe174-b23f-44b0-a26c-4f6acd2dd7b2
function label_epochs(m::MouseStruct.Mouse, num_epochs::Int)
	@assert num_epochs%4==0 #we have 3 base epochs; but the light-on occurs exactly halfway through and the light-off occurs 3/4 of the way through. Thus, we need at least 4 epochs
	
	ΔT = div(m.end_frame-m.start_frame,num_epochs)
	indices = collect(m.start_frame:ΔT:m.end_frame)
	
	indices[div(num_epochs,2)+1] = m.light_on_frame
	indices[end-div(num_epochs,4)] = m.light_off_frame
		
	syllables = copy(m.syllables)
	syllables .+= 1
	position = copy(m.position)
	velocity = floor.(Int64, copy(m.velocity))
	
	df = DataFrame([Int64,Int64,Int64,Int64,Int64], [:ID, :epoch, :syllables, :position, :velocity])
		
	for i in 1:num_epochs
		syllables_i = syllables[indices[i]:indices[i+1]]
		position_i = position[indices[i]:indices[i+1]]
		velocity_i = velocity[indices[i]:indices[i+1]]
		label_i = [m.ID for j in 1:length(syllables_i)]
		epoch_i = [i for j in 1:length(syllables_i)]
				
		# make a dataframe
		df_i = DataFrame(ID=label_i, epoch=epoch_i, syllables=syllables_i, position=position_i, velocity=velocity_i)
		
		append!(df,df_i)
		
	end
	return df
end

# ╔═╡ 7f3e5a2d-94bc-4eb8-b6c4-b260897eb38e
begin
	# What is the most general method? Have a single super long dataframe that just concatenates all of the information. Then, we can specify which dimensions we want to collapse over and which ones to keep. 
	using DataFrames
	dfs = vcat(label_epochs.(mice[2:end], 4)...)
	counts = combine(groupby(dfs, [:ID, :epoch, :syllables, :position, :velocity]), nrow => :count)
end

# ╔═╡ 1a02eb09-08a4-4159-b854-a610f59dd94e
function get_counts(mice, num_epochs::Int)
	dfs = vcat(label_epochs.(mice[2:end], 4)...)
	counts = combine(groupby(dfs, [:ID, :epoch, :syllables, :position, :velocity]), nrow => :count)
end

# ╔═╡ 125e6fc0-7991-4add-8bba-4ccaaea76ace
## NOTE: DEPENDING ON HOW MANY COVARIATES I PUT IN HERE, MATRIX HAS DIFF DIMS

function make_covariates(mice, num_epochs, covariates)
	counts = get_counts(mice, num_epochs)
	
	cols = ["ID", "epoch"]
	for cov in covariates
		push!(cols, cov)
	end
	
	subdf = combine(groupby(counts, cols), nrow => :count)
	M = maximum(unique(subdf.ID))
	B = maximum(unique(subdf.syllables))
	
	@assert B == NUM_MOSEQ_STATES
	
	# make a matrix out of this
	mat = zeros(Int64, (M,num_epochs,B))
	for row in eachrow(subdf)
		mat[row.ID, row.epoch, row.syllables] = row.count
	end
end

# ╔═╡ 96a2ce51-481d-458d-b343-f8fed61fb2bc
begin
	covariates = ["syllables", "position"]
	cols = ["ID", "epoch"]
	for cov in covariates
		push!(cols, cov)
	end
	subdf = combine(groupby(counts, cols), nrow => :count)
	mat = zeros(Int64, (M+1,4,NUM_MOSEQ_STATES))
	# make a matrix out of this
	for row in eachrow(subdf)
		mat[row.ID, row.epoch, row.syllables] = row.count
	end
end

# ╔═╡ 652858f6-990f-4669-b8fa-a354f8a5311c
mat

# ╔═╡ Cell order:
# ╠═f27e98a0-2d1c-11ec-1482-936d407ce535
# ╠═71521eca-eace-4cd8-ad07-9c0f056f19c6
# ╠═9da1b7e9-a906-4972-8764-c8a33579102a
# ╠═c6ddbeb7-d3cc-4ab2-a4b5-3767faeb52d5
# ╠═1a91c8ff-458a-45fe-8df3-45b90e9969a7
# ╠═06a68f62-e6bb-44ad-81bd-2bd980d3aa16
# ╠═0ea99b40-c61c-4152-ad49-9e803b207f00
# ╠═32367da0-3f24-4374-85c7-b861c7722392
# ╠═07e6d4b6-6b4e-4fae-906e-378fc8b788f1
# ╠═025db5f2-bf99-48d6-9eff-d20ef21437cc
# ╠═29c205e5-d687-485a-b45e-ed5156a19712
# ╠═c4023f18-408a-443f-ab91-f4ebfbc989b2
# ╠═672dfd1f-e652-4100-9357-5ce105fb41e5
# ╠═fd5fdb0d-7925-4916-ac49-c5fbfdae386b
# ╠═7dd361dc-77c0-4c89-8b38-5a70eefc080c
# ╠═0c5b6efc-2f96-4b2e-ad3b-596cd63a6689
# ╠═5b3c2593-585e-40f1-b247-c19f67d1d07c
# ╠═2ddf892c-97b3-497c-8d88-329d4a165ff4
# ╠═1ae0cf57-4adf-49a7-9177-be31481886a0
# ╠═85e10de5-903a-4168-b855-bc3858309d45
# ╠═5b498d58-17e0-484c-bddb-59557f59f17b
# ╠═4ef68536-8f6c-4948-9fda-06b5d73993d0
# ╠═335f23e4-1b3e-4f6b-b704-ac59500105c3
# ╠═bd525a37-eda1-4c80-977b-ebe410afa029
# ╠═6301bb3d-8224-4d6a-bfe8-40aac5b47db6
# ╠═47bdfd57-ec4a-4b36-a50e-05f5ae72bb73
# ╠═26f3f2fb-635e-4727-ba08-5d5fb89d2556
# ╠═50ca0ac3-bf8a-479b-b63a-fae4acc805ca
# ╠═3da81f4a-adae-4daf-b1e4-d162a66e9571
# ╠═16d20d7a-4183-40f5-a94a-4a03e3d17820
# ╠═255e85d5-e729-43ef-a5c3-1dcd831a6b1b
# ╠═58371709-adbb-48f3-a412-412db0bc1c47
# ╠═912a2c52-fbbd-478e-bc87-a188b03d3114
# ╠═b0279c28-dc1d-4a53-8f52-ec9a1c189537
# ╠═7bf6240d-b2df-4d94-9a58-d60a02dab9cf
# ╠═ef86815f-6087-4c92-b5be-1eb0da37d0b8
# ╠═e75b0731-d355-411b-885b-d7c85a8aca8d
# ╠═4d99609e-5050-463a-9896-b16e715a14c6
# ╠═c06fe174-b23f-44b0-a26c-4f6acd2dd7b2
# ╠═1a02eb09-08a4-4159-b854-a610f59dd94e
# ╠═7f3e5a2d-94bc-4eb8-b6c4-b260897eb38e
# ╠═125e6fc0-7991-4add-8bba-4ccaaea76ace
# ╠═96a2ce51-481d-458d-b343-f8fed61fb2bc
# ╠═652858f6-990f-4669-b8fa-a354f8a5311c
