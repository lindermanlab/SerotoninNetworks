
DIR_DATA = joinpath(@__DIR__, "../data/")
PATH_TIMESTAMP = joinpath(DIR_DATA, "frameStamps.csv")
PATH_SYLLABLE = joinpath(DIR_DATA, "syllables.h5")
PATH_TRANSLATOR = joinpath(DIR_DATA, "translator.csv")
PATH_CFOS = joinpath(DIR_DATA, "cfos")

START_OFFSET = 54000
STOP_OFFSET = 27000
CFOS_DIMS = (1770, 1890, 1600)


"""
    load_timestamp_data()

Returns a vector `τ` where `τ[i]` is a named tuple `(first, on, off, last)` containing the 
timestamps for mouse `i`.
"""
function load_timestamp_data()
    timestamps = DataFrame(CSV.File(PATH_TIMESTAMP, header=["on", "off"]))

    return map(
        r -> (first=r.on - START_OFFSET, on=r.on, off=r.off, last=r.off + STOP_OFFSET),
        eachrow(timestamps)
    )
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
    load_drug_data()

Returns a vector `d`  where `d[i]` is the drug of mouse `i`.
"""
function load_drug_data()
    translator = DataFrame(CSV.File(PATH_TRANSLATOR, header=1))

    @assert(
        all([r == row["brain#"] for (r, row) in enumerate(eachrow(translator))]),
        "Translator table is broken."
    )

    return translator[:, "drug#"]
end

"""
    load_cfos_data()

Returns a tuple (x,y,z) corresponding to the x, y, and z coordinates of the cfos points.
"""

function load_cfos_data(fname::String)#brain_id::String)
    # Load dataframe
    cfos = DataFrame(CSV.File(fname, header=0))
    cfos = cfos[:, 1]

    # Convert to cartesian coordinates
    cartesian_coords = CartesianIndices(CFOS_DIMS)[cfos]
    x, y, z = Tuple([c[i] for c in cartesian_coords] for i in 1:3)

    return x, y, z
end

function load_pts()
    P = Dict()
    path = joinpath(PATH_CFOS, "points")
    for fname in cd(readdir, joinpath(PATH_CFOS, path))
        m = parse(Int, split(fname,"_")[1])
        x,y,z = load_cfos_data(joinpath(path, fname))
        P[m] = (x,y,z)
        print(m, " does not have associated cfos points data")
    end
    return P
end

function load_intensities()
    I = Dict()
    path = joinpath(PATH_CFOS, "intensities")
    for fname in cd(readdir, path)
        m = parse(Int, split(fname,"_")[1])
        x,y,z = load_cfos_data(joinpath(path, fname))
        I[m] = (x,y,z)
        print(m, " does not have associated cfos intensity data")
    end
    return I
end
