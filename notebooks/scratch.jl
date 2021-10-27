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
	
	include("../src/utilsv2.jl")
	include("../src/MouseStruct.jl")
	using .MouseStruct
end;

# ╔═╡ 07e6d4b6-6b4e-4fae-906e-378fc8b788f1
begin
	using Plots
	mouse = 4
end

# ╔═╡ 71521eca-eace-4cd8-ad07-9c0f056f19c6
begin
	MICE_IDS = ["001", "004", "007", "012", "014", "019", "036", "038", "050", "060"]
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
	B = NUM_MOSEQ_STATES + 1
	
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

# ╔═╡ Cell order:
# ╠═f27e98a0-2d1c-11ec-1482-936d407ce535
# ╠═71521eca-eace-4cd8-ad07-9c0f056f19c6
# ╠═9da1b7e9-a906-4972-8764-c8a33579102a
# ╠═c6ddbeb7-d3cc-4ab2-a4b5-3767faeb52d5
# ╠═1a91c8ff-458a-45fe-8df3-45b90e9969a7
# ╠═0ea99b40-c61c-4152-ad49-9e803b207f00
# ╠═32367da0-3f24-4374-85c7-b861c7722392
# ╠═07e6d4b6-6b4e-4fae-906e-378fc8b788f1
# ╠═025db5f2-bf99-48d6-9eff-d20ef21437cc
# ╠═29c205e5-d687-485a-b45e-ed5156a19712
