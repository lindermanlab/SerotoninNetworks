# ===
# CONSTANTS
# ===

PATH_DATA = "../data"
PATH_RAW = joinpath(PATH_DATA, "raw/")
PATH_MOSEQ = joinpath(PATH_DATA, "behaviour/")
PATH_ATLAS = joinpath(PATH_RAW, "5um_ABA_annotations.nrrd")
CFOS_DIMS = (1770, 1890, 1600)
MICE_IDS = ["004", "007", "014", "060", "036", "038", "050", "001", "012", "019"]
# MICE_IDS = ["009", "021", "034", "045", "047", "070", "084", "089"]
# MICE_IDS = ["32", "1", "81", "2", "41", "65", "42", "33", "50", "63", "88", "10", "87", "24", 
# "58", "25", "23", "49", "59", "31", "89", "5", "62", "43", "90", "39", "44", "34", "86", "17", 
# "47", "37", "9", "82", "12", "20", "6", "84", "70", "14", "7", "57", "8", "64", "19", "69", "60", 
# "4", "22", "11", "35", "13", "61", "67", "15", "16", "40", "46", "21", "38", "83", "45", "68", 
# "56", "36", "66", "85", "48", "18", "3"]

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
    catch _
        brain_idx = nothing
        drug_idx = nothing
    end

    return brain_idx, drug_idx
end

function get_drug_condition(mouse_id::AbstractString)
    map = read_translator()
    id = lstrip(mouse_id,'0')
    return Int(map[map[:, "brain#"] .== id, :][:, "drug#"][1])
end

function read_translator()
    path = joinpath(PATH_DATA, "mouse-brain-translator.csv")
    map = DataFrame(CSV.File(path, header=1))

    #modify dates
    dates = map[:, "DATE"]
    mod_dates = [replace(string(d)[3:end],"-" => "" ) for d in dates]
    map[!, "DATE"] = mod_dates

    #modify mouse names 
    names = map[:, "mouse#"]
    mod_names = ["mouse"*string(n) for n in names]
    map[!, "mouse#"] = mod_names

    brains = map[:, "brain#"]
    mod_brains = [string(b) for b in brains]
    map[!, "brain#"] = mod_brains
    return map
end


# ===
# LOADING DATA
# ===

"""
    load_cfos_data(brain_id::String)
"""
function load_cfos_data(brain_id::String)
    # Load dataframe
    path = joinpath(PATH_RAW, brain_id * "-pts.csv")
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

    moseq_df = process_moseq_dataframe(moseq_df)

    return moseq_df, syll_df
end

function load_atlas()
    return load(PATH_ATLAS)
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

function get_atlas(resolution=10)
    full_atlas = load(PATH_ATLAS).data
    return full_atlas[1:resolution:end, 1:resolution:end, 1:resolution:end]
end

function process_moseq_dataframe(moseq_df)
    # Do translation
    map = read_translator()
    mouse_names = unique(moseq_df.SubjectName)
    session_names = unique(moseq_df.SessionName)

    # Process the syllable summary dataframe
    moseq_df[!,"name"] .= ""

    for m in 1:length(mouse_names)
        name = "mouse"*string(m)
        for session in session_names
            #extract only the info for this mouse
            mouse_ID,_ = translate_brains(map, session, name)
            mouse_ID = lstrip(mouse_ID,'0') #remove leading zeros

            indices = (moseq_df.SessionName .== session) .& (moseq_df.SubjectName .== name)
            moseq_df[indices, "name"] .= mouse_ID
        end
    end
    return moseq_df
end

function get_syllable_summary(syll_df)
    # Do translation
    map = read_translator()
    mouse_names = unique(syll_df.SubjectName)
    session_names = unique(syll_df.SessionName)

    # Process the syllable summary dataframe
    K = maximum(syll_df.syllable)+1
    summary = Dict()
    syll_df[!,"name"] .= ""

    for m in 1:length(mouse_names)
        name = "mouse"*string(m)
        for session in session_names
            #extract only the info for this mouse
            mouse_ID,_ = translate_brains(map, session, name)
            mouse_ID = lstrip(mouse_ID,'0') #remove leading zeros

            indices = (syll_df.SessionName .== session) .& (syll_df.SubjectName .== name)
            sub_syll = syll_df[indices,:]
            syll_df[indices, "name"] .= mouse_ID

            usage = zeros(K)
            for k in 0:K-1
                try
                    # May throw error for unused syllables
                    usage[k+1] = sub_syll[sub_syll.syllable .== k,:].usage[1] 
                catch _
                    # If syllable is unused
                    usage[k+1] = 0 
                end
            end

            summary[mouse_ID] = usage
        end
        
    end

    return summary
end
