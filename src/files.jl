
DIR_DATA = joinpath(@__DIR__, "../data/")
PATH_TIMESTAMP = joinpath(DIR_DATA, "frameStamps.csv")
PATH_SYLLABLE = joinpath(DIR_DATA, "syllables.h5")
PATH_TRANSLATOR = joinpath(DIR_DATA, "translator.csv")
PATH_CFOS = joinpath(DIR_DATA, "cfos")

START_OFFSET = 54000
STOP_OFFSET = 27000
CFOS_DIMS = (378, 354, 320)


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

function filter_cfos_data()
    ## We only need to run this once on all the data!
    
    # Do the points first
    path_points = joinpath(PATH_CFOS, "points")
    path_intensities = joinpath(PATH_CFOS, "intensities")
    println("Filtering the data")

    for fname in cd(readdir, joinpath(PATH_CFOS, path_points))
        try
            mstring = split(fname,"_")[1]
            m = parse(Int, mstring)
            
            print(m,"-")
            
            fpath_points = joinpath(path_points, fname)
            fpath_intensities = joinpath(path_intensities, mstring*"_intensity.csv")
            
            cfos = DataFrame(CSV.File(fpath_points, header=["x", "y", "z"]))
            cfos_intensities = DataFrame(CSV.File(fpath_intensities, header=["I"]))
            cfos.I = cfos_intensities.I

            filter!([:x, :y, :z] => (x, y, z) -> x > 0 && x < CFOS_DIMS[1]
                                                && y > 0 && y < CFOS_DIMS[2]
                                                && z > 0 && z < CFOS_DIMS[3], cfos)
            writepath = joinpath(PATH_CFOS, mstring*"_cfos.csv")
            CSV.write(writepath, cfos, writeheader=false)
        catch
            println(fname, " has no associated intensity")
        end
    end


end

function load_cfos_data(fname::String)#brain_id::String)
    # Load dataframe
    cfos = DataFrame(CSV.File(fname, header=0))

    # Keep only valid indices 
    #filter!(x -> x.Column1 > 0 && x.Column1 < CFOS_DIMS[1], cfos)
    #filter!(x -> x.Column2 > 0 && x.Column2 < CFOS_DIMS[2], cfos)
    #filter!(x -> x.Column3 > 0 && x.Column3 < CFOS_DIMS[3], cfos)

    return cfos.Column1, cfos.Column2, cfos.Column3
end

function load_pts()
    println("Loading cfos points")
    P = Dict()
    path = joinpath(PATH_CFOS, "points")
    for fname in cd(readdir, joinpath(PATH_CFOS, path))
        m = parse(Int, split(fname,"_")[1])
        print(m,"-")
        x,y,z = load_cfos_data(joinpath(path, fname))
        P[m] = (x,y,z)
    end
    return P
end

function load_intensities()
    println("Loading cfos intensities")
    I = Dict()
    path = joinpath(PATH_CFOS, "intensities")
    for fname in cd(readdir, path)
        m = parse(Int, split(fname,"_")[1])
        print(m,"-")
        x,y,z = load_cfos_data(joinpath(path, fname))
        I[m] = (x,y,z)
    end
    return I
end
