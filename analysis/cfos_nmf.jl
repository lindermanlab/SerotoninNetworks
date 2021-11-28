using Pkg; Pkg.activate(joinpath(@__DIR__, "../dev"))
using SerotoninNetworks
using LowRankModels
using Random
using LinearAlgebra: norm
using NPZ

# Load data 
mice_ids = collect(1:190)
println("Loading mouse data...")
mice = SerotoninNetworks.make_mice(mice_ids)
filter!(x -> x != nothing, mice)
coords = [m.cfos_points for m in mice]
println("Voxelizing cfos data...")
cfos_voxelized = voxelize.(coords, voxel_size=3)
voxel_dims = size(first(cfos_voxelized))
cfos_data = hcat(reshape.(cfos_voxelized, :)...);

# Fit parameters
Random.seed!(5)
K = 10

# Regularization
λ = 1e-2
M = length(mice)
V = size(cfos_data, 1)
λH = λ * (M*V / (K*M))
λW = λ * (M*V / (K*V))

# Fit the GLM
glrm = GLRM(cfos_data, L1Loss(), NonNegOneReg(λW), NonNegOneReg(λH), K)
W_lr, H_lr, glrm_history = fit!(glrm)

# Print fitting results
println("Relative abs deviation: $(norm(cfos_data - W_lr'H_lr, 1) / norm(cfos_data, 1))")