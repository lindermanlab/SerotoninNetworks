# Code for loading files


DIR_DATA = joinpath(@__DIR__, "../data/")

# Drug
PATH_TRANSLATOR = joinpath(DIR_DATA, "translator.csv")

# Fos
PATH_CFOS = joinpath(DIR_DATA, "cfos")
PATH_ATLAS = joinpath(DIR_DATA, "5um_ABA_annotations.nrrd")

# Behavior
PATH_FRAMESTAMP = joinpath(DIR_DATA, "framestamps.csv")
PATH_SYLLABLE = joinpath(DIR_DATA, "syllables.h5")
PATH_SCALARS = joinpath(DIR_DATA, "mouse_scalars.h5")




"""
"""
function get_all_ids()
    files = filter(f -> endswith(f, "_cat_pts.csv"), readdir(PATH_CFOS))
    return map(f -> parse(Int, f[1:3]), files)
end


"""
    load_timestamp_data()

Returns a vector `τ` where `τ[i]` is a named tuple `(first, on, off, last)` containing the 
timestamps for mouse `i`.
"""
function load_timestamp_data()
    timestamps = DataFrame(CSV.File(PATH_FRAMESTAMP, header=["on", "off"]))

    f = r -> (first=r.on - START_OFFSET, on=r.on, off=r.off, last=r.off + STOP_OFFSET)
    return map(f, eachrow(timestamps))
end

"""
    load_syllable_data()

Returns a dictionary `S` where `S[i]` is a vector of behavioral syllables for mouse `i`
and `S[:num_syllables]` is the number of syllables.
"""
function load_syllable_data()
    syllables = h5open(PATH_SYLLABLE) do f
        mice = parse.(Int, keys(f))

        S = Dict()
        for m in mice
            # The offset `.+ 1` here handles the translation from Python to Julia
            S[m] = read(f[string(m)]) .+ 1  
        end
        S[:num_syllables] = maximum([maximum(S[i]) for i in mice])

        S
    end
    return syllables
end

"""
    load_scalar_data()

Returns dictionaries `R, V` where `R[i]` is a vector of positions (distances from center) 
and `V[i]` is a vector of velocities.
"""
function load_scalar_data()
    X = Dict()
    Y = Dict()
    V = Dict()

    h5open(PATH_SCALARS, "r") do f
        for m_string in keys(f)
            m = parse(Int, m_string)

            X[m]= filter(!isnan, read(f[m_string]["centroid_x_mm"]))
            Y[m]= filter(!isnan, read(f[m_string]["centroid_y_mm"]))
            V[m]= filter(!isnan, read(f[m_string]["velocity_2d_mm"]))
        end
    end

    R = _center(X, Y)

    return R, V
end

"""
    load_drug_data()

Returns a vector `d`  where `d[i]` is the drug of mouse `i`.
"""
function load_drug_data()
    translator = DataFrame(CSV.File(PATH_TRANSLATOR, header=1))

    P = all([r == row["brain#"] for (r, row) in enumerate(eachrow(translator))])
    @assert(P, "Translator table is broken.")

    return translator[:, "drug#"]
end

"""
    load_cfos_data(mice=:all; verbose=false)

Returns a dictionary `C` where `C[m]` is a list of cfos points (position and intensity) for
mouse `m`. The optional argument `mice` can either be `:all`, in which case every mouse's
cfos data will be loaded, or a collection of integers specifying which mice to load.
"""
# function load_cfos(mice=:all; verbose=false)
#     C = Dict()

#     # Filter filenames, just in case another file is lurking around in that folder
#     cfos_files = filter(f -> endswith(f, "_cfos.csv"), readdir(PATH_CFOS))
#     if mice != :all
#         cfos_files = filter(f -> parse(Int, f[1:3]) in mice, cfos_files)
#     end

#     for f in cfos_files
#         verbose && println("Loading mouse $(f[1:3])")
#         m = parse(Int, f[1:3])
#         C[m] = DataFrame(CSV.File(joinpath(PATH_CFOS, f), header=[:x, :y, :z, :i]))
#     end

#     return C
# end

function load_cfos(mice=:all; verbose=false)
    C = Dict()
    R = Dict()

    # Filter filenames, just in case another file is lurking around in that folder
    cfos_files = filter(f -> endswith(f, "_cat_pts.csv"), readdir(PATH_CFOS))
    if mice != :all
        cfos_files = filter(f -> parse(Int, f[1:3]) in mice, cfos_files)
    end

    for f in cfos_files
        verbose && println("Loading mouse $(f[1:3])")
        m = parse(Int, f[1:3])
        df = DataFrame(CSV.File(joinpath(PATH_CFOS, f), header=[:x, :y, :z, :i, :r]))
        gdf = groupby(df, :r)
        C[m] = df
        R[m] = combine(gdf, :i => sum) # take the sum of the i column for all r of the same
    end 

    return C, R
end

"""
    load_atlas(cfos_dims=CFOS_DIMS)

Load the Allen Brain Atlas and subsample it to have resolution `cfos_dims`.
"""
function load_atlas(cfos_dims=CFOS_DIMS; voxel_size=1)
    atlas = load(PATH_ATLAS).data

    a1, a2, a3 = size(atlas)
    c2, c1, c3 = cfos_dims

    d1 = round.(Int, LinRange(1, a1, c1))
    d2 = round.(Int, LinRange(1, a2, c2))
    d3 = round.(Int, LinRange(1, a3, c3))

    # First subsample atlas at CFOS resolution
    atlas = atlas[d1, d2, d3]

    # Then subsample at voxel resoltuion
    atlas = atlas[1:voxel_size:end, 1:voxel_size:end, 1:voxel_size:end]

    atlas_ids = unique(atlas)
    atlas_labels = Dict(i => ind for (ind, i) in enumerate(atlas_ids))
    
    return map(atlas_labels, atlas)
end


# ===
# Utility functions
# ===

Base.map(d::Dict, keys::AbstractArray) = map(i -> d[i], keys)

"""
    recenter(position_x, position_y)

Translate coordinates so that `(0, 0)` is the center of the bucket.
"""
function _center(mice_x, mice_y)
    # Get center
    x̄ = mean(reduce(vcat, values(mice_x)))
    ȳ = mean(reduce(vcat, values(mice_y)))

    # Compute distances to center
    R = Dict()
    for m in keys(mice_x)
        x̃ = mice_x[m] .- x̄
        ỹ = mice_y[m] .- ȳ

        R[m] = sqrt.(x̃ .^ 2 + ỹ .^ 2)
    end

    return R
end