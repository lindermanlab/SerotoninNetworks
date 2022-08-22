# this script finishes the preprocessing of the data
# ie the data files we use in our analyses are outputted by this script

using Pkg 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))

using BSON
using Revise
using SerotoninNetworks

DATAPATH = joinpath(@__DIR__, "../../data/")
 
FOS_FACTOR_RESULTS = joinpath(DATAPATH, "cfos_factorization_results.bson")

fos_factor_results_path(id) = joinpath(DATAPATH, "cfos_factor_results_$(id).bson")

FOS_DATA = joinpath(DATAPATH, "fos_data_update.bson")

R_pth = joinpath(DATAPATH, "fos_regions.bson")

# Load mouse data
# ids = get_all_ids()
ids = [1,2,4,5,6]
mice, R = make_mice(ids)
m = length(mice)


# Make matrix
fos = reduce(vcat, [reshape(m.cfos, 1, :) for m in mice])
fos_dims = size(mice[1].cfos)
drugs = [m.drug for m in mice]
ids = [m.id for m in mice]


bson(R_pth, R=R)
# Save
bson(FOS_DATA, X=fos, drugs=drugs, dims=fos_dims, ids=ids)
