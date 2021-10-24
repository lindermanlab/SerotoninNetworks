### A Pluto.jl notebook ###
# v0.16.1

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
	mouse = 10
end

# ╔═╡ 71521eca-eace-4cd8-ad07-9c0f056f19c6
begin
	MICE_IDS = ["001", "004", "007", "012", "014", "019", "036", "038", "050", "060"]
	NUM_MOSEQ_STATES = 59
end;

# ╔═╡ c6ddbeb7-d3cc-4ab2-a4b5-3767faeb52d5
mice = process_mice(MICE_IDS);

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
	#npzwrite("tensor_list_12k.npy", sylls_list[3])
end

# ╔═╡ 025db5f2-bf99-48d6-9eff-d20ef21437cc
heatmap(sylls_list[1][mouse,:,:])

# ╔═╡ 29c205e5-d687-485a-b45e-ed5156a19712
heatmap(sylls_list[3][mouse,:,:])

# ╔═╡ a806161f-ba82-417f-b928-a9bf0322f4f6
drug.(mice)

# ╔═╡ 4a1349ee-f2ff-4782-b0d9-72d3b9b05922


# ╔═╡ Cell order:
# ╠═f27e98a0-2d1c-11ec-1482-936d407ce535
# ╠═71521eca-eace-4cd8-ad07-9c0f056f19c6
# ╠═c6ddbeb7-d3cc-4ab2-a4b5-3767faeb52d5
# ╠═1a91c8ff-458a-45fe-8df3-45b90e9969a7
# ╠═0ea99b40-c61c-4152-ad49-9e803b207f00
# ╠═07e6d4b6-6b4e-4fae-906e-378fc8b788f1
# ╠═025db5f2-bf99-48d6-9eff-d20ef21437cc
# ╠═29c205e5-d687-485a-b45e-ed5156a19712
# ╠═a806161f-ba82-417f-b928-a9bf0322f4f6
# ╠═4a1349ee-f2ff-4782-b0d9-72d3b9b05922
