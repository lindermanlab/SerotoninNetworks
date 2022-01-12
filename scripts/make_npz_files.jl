using Pkg
Pkg.activate(joinpath(@__DIR__, "../dev"))
Pkg.instantiate()

using NPZ
using Revise
using SerotoninNetworks




# Make ids
DIR = joinpath(@__DIR__, "../")

fs = filter(x -> contains(x, "cfos.csv"), readdir(joinpath(DIR, "data/cfos")))
ids = [parse(Int, f[1:3]) for f in fs]

npzwrite(joinpath(DIR, "notebooks/IDs.npz"), ids)

# Make mice
mice = make_mice(ids)

# Make drugs
drugs = get_drug.(mice)
npzwrite(joinpath(DIR, "notebooks/drugs.npz"), drugs)

idx_ord = sortperm(drugs) # Sort everything by drug condition
drugs = drugs[idx_ord]

# Make cfos file
voxel_size = 3

## NOTE: the cfos data in the mouse struct is already voxelized
# voxel_data = zeros(
#     length(voxelize(mice[1].cfos, voxel_size=voxel_size)), 
#     length(mice)
# )
# for (i, m) in enumerate(mice)
#     voxel_data[:, i] = reshape(voxelize(m.cfos_points, voxel_size=3), :)
# end

voxel_data = get_cfos.(mice)
voxel_data = cat(voxel_data..., dims=4)
voxel_data = permutedims(voxel_data, [4,1,2,3])
voxel_data = voxel_data[idx_ord,:,:,:]


npzwrite(joinpath(DIR, "notebooks/cfos.npz"), voxel_data)

# Make behaviour 

behaviour_data = summarize_behaviour.(mice)
behaviour_data = cat(behaviour_data..., dims=5)
behaviour_data = permutedims(behaviour_data, [5,1,2,3,4])
behaviour_data = behaviour_data[idx_ord,:,:,:,:]

npzwrite(joinpath(DIR, "notebooks/behaviour.npz"), behaviour_data)


# Make atlas
atlas = load_atlas(voxel_size=voxel_size)

npzwrite(joinpath(DIR, "notebooks/atlas.npz"), atlas)