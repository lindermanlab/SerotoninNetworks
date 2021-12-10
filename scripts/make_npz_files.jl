using Pkg
Pkg.activate(joinpath(@__DIR__, "../dev"))
Pkg.instantiate()

using NPZ
using SerotoninNetworks




# Make ids
DIR = joinpath(@__DIR__, "../")

fs = filter(x -> contains(x, "cfos.csv"), readdir(joinpath(DIR, "data/cfos")))
ids = [parse(Int, f[1:3]) for f in fs]

npzwrite(joinpath(DIR, "notebooks/IDs.npz"), ids)







# Make cfos file
voxel_size = 3
mice = make_mice(ids)

voxel_data = zeros(
    length(voxelize(mice[1].cfos_points, voxel_size=voxel_size)), 
    length(mice)
)
for (i, m) in enumerate(mice)
    voxel_data[:, i] = reshape(voxelize(m.cfos_points, voxel_size=3), :)
end

npzwrite(joinpath(DIR, "notebooks/cfos.npz"), voxel_data)






# Make atlas
atlas = load_atlas(voxel_size=voxel_size)

npzwrite(joinpath(DIR, "notebooks/atlas.npz"), atlas)