### A Pluto.jl notebook ###
# v0.18.4

using Markdown
using InteractiveUtils

# ╔═╡ 6a6e0124-cbf7-11ec-11e5-d1e8d2381360
using Pkg; Pkg.activate("../../dev")

# ╔═╡ e5f85fff-47f6-405b-9d4a-edd3200c2d5a
using BSON

# ╔═╡ 488787ff-4f7f-42b5-8462-11e36a473ce6
using Random

# ╔═╡ 38cc281c-124a-44b6-b2da-007f050e60c2
using SerotoninNetworks

# ╔═╡ 9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
using LinearAlgebra

# ╔═╡ f1c2dd91-6ef3-4f0a-b37e-e57b178db6b9
md"""
TODO

- [ ] Make preprocessing script that puts datasets into a folder
- [ ] Fit and run on behavioral factors
- [ ] Clean up experiments directory
- [ ] Random features model
"""

# ╔═╡ 385f5b84-cd21-435b-af9c-33676d4b5f70
import StatsBase

# ╔═╡ 1d5f6399-15a4-42ef-9207-1f8cab07290b
module tools include("./utils.jl") end

# ╔═╡ f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
md"""
## Score Features
"""

# ╔═╡ b0ff8477-f1d7-47fb-a376-30c81e97f83d
md"""
#### Behavioral Data (Raw)
"""

# ╔═╡ e6fee9cd-e489-4396-a12b-a9e9b4c7b526
md"""
#### Factor Models
"""

# ╔═╡ 716fce5b-bb4a-4acb-b171-16800d890740
md"""
## Random features model
"""

# ╔═╡ 497cd785-66a0-4aff-a0a0-489132f54446
rfm(X; n=100) = [X max.(0, X * randn(size(X, 2), n))]

# ╔═╡ fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
md"""
## Load Raw Behavioral Data
"""

# ╔═╡ 75cbd2d9-66a3-4878-b635-d5b48034a159
ids = get_all_ids()

# ╔═╡ b030272a-abe5-4bfd-bf19-c1ae5c8dc276
NUM_POS = 10

# ╔═╡ 454a5cec-f2e3-450d-96af-625ed4215887
NUM_VEL = 10

# ╔═╡ de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
NUM_EPOCH = 12

# ╔═╡ bd706862-a663-49d5-978b-425212943e56
mice = make_mice(
	ids; 
	num_position_bins=NUM_POS, 
	num_velocity_bins=NUM_VEL, 
	use_fos=false
)

# ╔═╡ ae3f1e96-9493-416f-90ff-16ee653e485d
num_mice = length(mice)

# ╔═╡ c2d787ab-d66a-4f1f-a639-7901b7238954
y = [m.drug for m in mice]

# ╔═╡ e2969ff4-d52f-41f1-b58d-7f44c1691ed0
get_score(X) = maximum(StatsBase.mean(tools.train_classifier(X, y)[2], dims=2)[:])

# ╔═╡ f09e6416-2916-4ddd-8d6a-ddccadbb375a
datadir(f) = joinpath("../../data/", f)

# ╔═╡ 081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

# ╔═╡ 4d293e55-1af0-4304-8bf6-64f33b9fc9b4
features = Dict(
	:position => make_data_matrix(m -> normalized_bincount(m.position, NUM_POS)),
	:velocity => make_data_matrix(m -> normalized_bincount(m.velocity, NUM_VEL)),
	:moseq => make_data_matrix(get_syllable_distribution),
	:moseq_epoch => make_data_matrix(m -> get_syllable_distribution(m, NUM_EPOCH))
);

# ╔═╡ e2459380-6756-49aa-bc80-13b5468d74bb
get_score(features[:position])

# ╔═╡ b069238e-6d33-4b0a-91e6-069f376e9613
get_score(features[:velocity])

# ╔═╡ 2cce9c2b-bc14-4a75-92f1-12d7ff2c46d5
get_score([features[:position] features[:velocity]])

# ╔═╡ 1ec25426-3013-40a7-9594-4517fce2cc5f
get_score(features[:moseq])

# ╔═╡ 796680e5-0ec8-4406-8777-ca0fcf6c2963
get_score(features[:moseq_epoch])

# ╔═╡ 3802d6dd-431c-411b-bc3e-787b5fb7c94a
function pc(X; k=5)
	u, s, v = svd(features[:position])
	return u[:, 1:k] * diagm(s[1:k]) * v[:, 1:k]'
end

# ╔═╡ 2d8dd1a4-50ff-4714-a5cf-e44bfb82a3d8
get_score(pc(features[:position], k=323))

# ╔═╡ 073e7c09-2541-4208-bf08-79dca6e24edb
md"""
## Factor Data
"""

# ╔═╡ 4e7d8bff-3115-4e66-9244-89f1d57fff09
joint_drug_sparse_factors = BSON.load("../../data/cfos_factor_results_joint_bd.bson")[:θ][1];

# ╔═╡ aa46bf30-9f33-49b9-8d0e-1cfda1d3747c
get_score(joint_drug_sparse_factors)

# ╔═╡ 8ff3f4dd-7e07-4d9c-8a0e-09e8c6e5a8a3
joint_brain_sparse_factors = BSON.load("../../data/cfos_factor_results_joint_brain_sparse.bson")[:θ][1];

# ╔═╡ b7ccc6c2-b8c4-4141-8256-339b00adae81
get_score(joint_brain_sparse_factors)

# ╔═╡ 9c5837cb-a60c-45f1-b53e-045fa7f965ea
# models = [
# 	LogisticRegression(; multi_class="ovr", solver="liblinear", max_iter=1000, 
# 		C=1e-7),
# 	RandomForestClassifier(max_depth=20, n_estimators=100, max_features=1),
# 	AdaBoostClassifier(),
# 	SVC(kernel="poly", C=1e1),
# 	MultinomialNB(),
# ];

# ╔═╡ Cell order:
# ╠═f1c2dd91-6ef3-4f0a-b37e-e57b178db6b9
# ╠═6a6e0124-cbf7-11ec-11e5-d1e8d2381360
# ╠═e5f85fff-47f6-405b-9d4a-edd3200c2d5a
# ╠═488787ff-4f7f-42b5-8462-11e36a473ce6
# ╠═38cc281c-124a-44b6-b2da-007f050e60c2
# ╠═385f5b84-cd21-435b-af9c-33676d4b5f70
# ╠═1d5f6399-15a4-42ef-9207-1f8cab07290b
# ╟─f629e5ff-1e3a-4fc6-af1f-1afcde58abf8
# ╠═e2969ff4-d52f-41f1-b58d-7f44c1691ed0
# ╟─b0ff8477-f1d7-47fb-a376-30c81e97f83d
# ╠═e2459380-6756-49aa-bc80-13b5468d74bb
# ╠═b069238e-6d33-4b0a-91e6-069f376e9613
# ╠═2cce9c2b-bc14-4a75-92f1-12d7ff2c46d5
# ╠═1ec25426-3013-40a7-9594-4517fce2cc5f
# ╠═796680e5-0ec8-4406-8777-ca0fcf6c2963
# ╟─e6fee9cd-e489-4396-a12b-a9e9b4c7b526
# ╠═aa46bf30-9f33-49b9-8d0e-1cfda1d3747c
# ╠═b7ccc6c2-b8c4-4141-8256-339b00adae81
# ╟─716fce5b-bb4a-4acb-b171-16800d890740
# ╠═9b5e5b59-759a-48a7-94f5-4c0c1bb726e4
# ╠═3802d6dd-431c-411b-bc3e-787b5fb7c94a
# ╠═497cd785-66a0-4aff-a0a0-489132f54446
# ╠═2d8dd1a4-50ff-4714-a5cf-e44bfb82a3d8
# ╟─fa9aa0a3-0ce4-4aff-bc5c-c7e0068b1426
# ╠═75cbd2d9-66a3-4878-b635-d5b48034a159
# ╠═b030272a-abe5-4bfd-bf19-c1ae5c8dc276
# ╠═454a5cec-f2e3-450d-96af-625ed4215887
# ╠═de62aa0e-4ee5-4629-8e8b-5e0a24d6dc6e
# ╠═bd706862-a663-49d5-978b-425212943e56
# ╠═ae3f1e96-9493-416f-90ff-16ee653e485d
# ╠═c2d787ab-d66a-4f1f-a639-7901b7238954
# ╠═f09e6416-2916-4ddd-8d6a-ddccadbb375a
# ╠═081a3409-ba1e-4d9d-ba6b-898dd1c8e88a
# ╠═4d293e55-1af0-4304-8bf6-64f33b9fc9b4
# ╟─073e7c09-2541-4208-bf08-79dca6e24edb
# ╠═4e7d8bff-3115-4e66-9244-89f1d57fff09
# ╠═8ff3f4dd-7e07-4d9c-8a0e-09e8c6e5a8a3
# ╠═9c5837cb-a60c-45f1-b53e-045fa7f965ea
