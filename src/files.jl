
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

Returns two dictionaries, indexed by m, the ID of the mouse:
    XYZ:: tuple (x,y,z) corresponding to the x, y, and z coordinates of the cfos points.
    I:: real # corresponding to the intensity at that point 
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

function load_cfos()
    XYZ = Dict()
    I = Dict()
    println("Loading cfos data")
    for fname in cd(readdir, PATH_CFOS)
        m = parse(Int, split(fname,"_")[1])
        print(m,"-")
        cfos = DataFrame(CSV.File(joinpath(PATH_CFOS, fname), header=0))
        XYZ[m] = (cfos.Column1, cfos.Column2, cfos.Column3)
        I[m] = cfos.Column4
    end
    return XYZ, I
end

function label_brain_areas()
    # load the brain atlas
    path_atlas = joinpath(DIR_DATA, "5um_ABA_annotations.nrrd")
    atlas = load(path_atlas)
    data = atlas.data

    # Iterate through all of the cfos data
    for fname in cd(readdir, PATH_CFOS)
        println("hi")

    end

end
