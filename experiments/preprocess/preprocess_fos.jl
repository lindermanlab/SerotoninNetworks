using Pkg 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))

using BSON
using Revise
using SerotoninNetworks

DATAPATH = joinpath(@__DIR__, "../../data/")
FOS_DATA = joinpath(DATAPATH, "cfos_data.bson")
FOS_FACTOR_RESULTS = joinpath(DATAPATH, "cfos_factorization_results.bson")

fos_factor_results_path(id) = joinpath(DATAPATH, "cfos_factor_results_$(id).bson")


# Load mouse data
ids = get_all_ids()
mice = make_mice(ids)
m = length(mice)


# Make matrix
fos = reduce(vcat, [reshape(m.cfos, 1, :) for m in mice])
fos_dims = size(mice[1].cfos)
drugs = [m.drug for m in mice]
ids = [m.id for m in mice]


# Save
bson(FOS_DATA, X=fos, drugs=drugs, dims=fos_dims, ids=ids)
