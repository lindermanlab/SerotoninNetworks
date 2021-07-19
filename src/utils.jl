using Base: String
using CSV
using DataFrames
using SparseArrays




# ===
# CONSTANTS
# ===

PATH_DATA = "../data/"
PATH_RAW = joinpath(PATH_DATA, "raw/")
CFOS_DIMS = (1770, 1890, 1600)
MICE_IDS = ["009", "021", "034", "045", "047", "070", "084", "089"]




# ===
# LOADING DATA
# ===

"""
    load_cfos_data(mouse_id::String)
"""
function load_cfos_data(mouse_id::String)
    # Load dataframe
    path = joinpath(PATH_RAW, mouse_id, "pts.csv")
    cfos = DataFrame(CSV.File(path, header=0))
    cfos = cfos[:, 1]

    # Convert to cartesian coordinates
    cartesian_coords = CartesianIndices(CFOS_DIMS)[cfos]
    x, y, z = Tuple([c[i] for c in cartesian_coords] for i in 1:3)

    return x, y, z
end



# ===
# PREPROCESSING
# ===

"""
    voxelize(coords, voxel_size; cfos_dims=CFOS_DIMS)
"""
function voxelize(coords, voxel_size; cfos_dims=CFOS_DIMS)
    get_voxel = c -> ceil.(Int, c ./ voxel_size)
    dims = get_voxel(cfos_dims)

    counts = zeros(dims...)
    for c in zip(coords...)
        counts[get_voxel(c)...] += 1
    end

    return counts
end