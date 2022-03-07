using Pkg 
Pkg.activate(joinpath(@__DIR__, "../../dev/"))
# Pkg.instantiate()

using BSON
using Revise
using SerotoninNetworks

DATAPATH = joinpath(@__DIR__, "../../data/")
FOS_DATA = joinpath(DATAPATH, "cfos_data.bson")