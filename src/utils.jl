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
# TRANSLATING BRAINS
# ===

function translate_brains(map, session, subject)
    row = (map.DATE .== session) .& (map[:,"mouse#"] .== subject)
    brain_idx = nothing
    drug_idx = nothing
    
    try 
        brain_idx = map[row,:][:,"brain#"][1]
        drug_idx = map[row,:][:,"drug#"][1]
    catch y
        brain_idx = nothing
        drug_idx = nothing
    end

    return brain_idx,drug_idx
end

function get_drug_condition(mouse_id::String)
    map = read_translator()
    ID = lstrip(mouse_id,'0')
    return map[map[:,"brain#"] .== ID,:][:,"drug#"][1]
end

function read_translator()
    path = joinpath(PATH_DATA,"mouse-brain-translator.csv")
    map = DataFrame(CSV.File(path, header=1))

    #modify dates
    dates = map[:,"DATE"]
    mod_dates = [replace(string(d)[3:end],"-" => "" ) for d in dates]
    map[!,"DATE"] = mod_dates

    #modify mouse names 
    names = map[:,"mouse#"]
    mod_names = ["mouse"*string(n) for n in names]
    map[!,"mouse#"] = mod_names

    brains = map[:,"brain#"]
    mod_brains = [string(b) for b in brains]
    map[!,"brain#"] = mod_brains
    return map
end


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

    return moseq_df, syll_df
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

function process_moseq_data(syll_df)
    #do translation
    map = read_translator()
    mouse_names = unique(syll_df.SubjectName)
    session_names = unique(syll_df.SessionName)

    #process the syllable summary dataframe
    K = maximum(syll_df.syllable)+1
    summary = Dict()

    for m in 1:length(mouse_names)
        name = "mouse"*string(m)
        for session in session_names
            #extract only the info for this mouse
            mouse_ID,_ = translate_brains(map, session, name)
            mouse_ID = lstrip(mouse_ID,'0') #remove leading zeros

            indices = (syll_df.SessionName .== session) .& (syll_df.SubjectName .== name)
            sub_syll = syll_df[indices,:]

            usage = zeros(K)
            for k in 0:K-1
                try
                    usage[k+1] = sub_syll[sub_syll.syllable .== k,:].usage[1] # May throw error for unused syllables
                catch y
                    usage[k+1] = 0 # If syllable is unused
                end
            end

            summary[mouse_ID] = usage
        end
        
    end

    return summary
end
