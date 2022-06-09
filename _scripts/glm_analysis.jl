using Pkg
using Revise
Pkg.activate(joinpath(@__DIR__, "../dev"))
Pkg.instantiate()
include(joinpath(@__DIR__,"../src/glm.jl"))

using SerotoninNetworks
using GLM 

## PARAMETERS ## 
MOUSE_IDS = collect(1:190)
MODEL_FAMILY = "Normal"
θ = 1 # only for negative binomial 

mice = make_mice.(MOUSE_IDS)
filter!(x -> !isnothing(x), mice)
glm_model = model(mice, family=MODEL_FAMILY, θ=θ)
fit_glm!(glm_model)
