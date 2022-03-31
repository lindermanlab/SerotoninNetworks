using Pkg 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))

using BSON
using Revise
using SerotoninNetworks

DATAPATH = joinpath(@__DIR__, "../../data/")
FOS_DATA = joinpath(DATAPATH, "cfos_data.bson")
FOS_FACTOR_RESULTS = joinpath(DATAPATH, "cfos_factorization_results.bson")

fos_factor_results_path(id) = joinpath(DATAPATH, "cfos_factor_results_$(id).bson")