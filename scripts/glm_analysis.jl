using Pkg
using Revise
Pkg.activate(joinpath(@__DIR__, "../dev"))
Pkg.instantiate()
include(joinpath(@__DIR__,"../src/glm.jl"))

using SerotoninNetworks

mice = make_mice.(collect(10:15))
