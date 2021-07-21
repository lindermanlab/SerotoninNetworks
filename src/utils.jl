import Pkg
Pkg.add("CSV")
Pkg.add("DataFrames")
Pkg.add("Parquet")
using Base: String
using CSV
using Parquet
using DataFrames
using SparseArrays




# ===
# CONSTANTS
# ===

PATH_DATA = "../data"
PATH_RAW = joinpath(PATH_DATA, "raw/")
PATH_MOSEQ = joinpath(PATH_DATA, "behaviour/")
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

function load_moseq_data()
    moseq_path = joinpath(PATH_MOSEQ, "moseq_dataframe.parquet")
    syll_path = joinpath(PATH_MOSEQ, "syll_df.parquet")
    moseq_df = DataFrame(read_parquet(moseq_path))
    syll_df = DataFrame(read_parquet(syll_path))

    #process the moseq dataframe
    labels = Dict()
    mouse_names = unique(moseq_df.SubjectName)

    #process the syllable summary dataframe
    K = maximum(syll_df.syllable)+1
    usage = zeros(K,length(mouse_names))

	for m in 1:length(mouse_names)
        name = "mouse"*string(m)
		sub_df = moseq_df[moseq_df.SubjectName .== name,:]

        #moseq labels
		labels[name] = sub_df[!,"labels (original)"]

        #syll summary
        sub_syll = syll_df[syll_df.SubjectName .== name,:]
        for k in 1:K
            try
                usage[k,m] = sub_syll[sub_syll.syllable .== k,:].usage[1] # May throw error for unused syllables
            catch y
                usage[k,m] = 0 # If syllable is unused
            end
        end
        
	end

    return labels,usage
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