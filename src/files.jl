# Code for loading files


DIR_DATA = joinpath(@__DIR__, "../data/")
PATH_TRANSLATOR = joinpath(DIR_DATA, "translator.csv")
PATH_CFOS = joinpath(DIR_DATA, "cfos")
PATH_FRAMESTAMP = joinpath(DIR_DATA, "framestamps.csv")
PATH_SYLLABLE = joinpath(DIR_DATA, "syllables.h5")
PATH_SCALARS = joinpath(DIR_DATA, "mouse_scalars.h5")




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

function recenter(position_x, position_y)
	all_x = vcat([position_x[key] for key in keys(position_x)]...)
	all_y = vcat([position_y[key] for key in keys(position_y)]...)
	
    # Summary statistics for computing shape of box 
    x̄ = mean(all_x)
	ȳ = mean(all_y)
	xmax = maximum(all_x)
	ymax = maximum(all_y)
	xmin = minimum(all_x)
	ymin = minimum(all_y)
	
    # Get maximum and minimum
	rx = (xmin-xmax)/2
	ry = (ymin-ymax)/2
	r = maximum([rx,ry])
	
	for key in keys(position_x)
		position_x[key] .-= x̄ #recenter
		position_y[key] .-= ȳ #recenter
	end
	return position_x, position_y, r
end

function load_scalars()
	fname = joinpath(DIR_DATA, "behaviour", "mouse_scalars.h5")
	fid = h5open(fname, "r")
	position_x = Dict()
	position_y = Dict()
	velocity = Dict()
	for key in keys(fid)
		position_x[key]= filter(!isnan, read(fid[key]["centroid_x_mm"]))
		position_y[key]= filter(!isnan, read(fid[key]["centroid_y_mm"]))
		velocity[key]= filter(!isnan, read(fid[key]["velocity_2d_mm"]))
	end
	close(fid)
    position_x, position_y, r = recenter(position_x, position_y)
    return position_x, position_y, r, velocity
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

function load_atlas(cfos_dims=CFOS_DIMS)
    # note: the resolution should be at the same resolution as the voxels 
    # load the brain atlas
    path_atlas = joinpath(DIR_DATA, "5um_ABA_annotations.nrrd")
    atlas = load(path_atlas)
    data = atlas.data

    if !isnothing(cfos_dims)
        a1, a2, a3 = size(data)
        c2, c1, c3 = cfos_dims

        d1 = round.(Int, LinRange(1, a1, c1))
        d2 = round.(Int, LinRange(1, a2, c2))
        d3 = round.(Int, LinRange(1, a3, c3))

        data = data[d1, d2, d3]
    end

    atlas_ids = unique(data)
    atlas_labels = Dict(i => ind for (ind, i) in enumerate(atlas_ids))
    labeled_atlas = map(x -> atlas_labels[x], data);

    return labeled_atlas
end
