# ===
# MOUSE ID PROCESSING
# ===

PATH_DATA = "../data"
PATH_RAW = joinpath(PATH_DATA, "raw/")
PATH_MOSEQ = joinpath(PATH_DATA, "behaviour/")
PATH_ATLAS = joinpath(PATH_RAW, "5um_ABA_annotations.nrrd")
PATH_TIMESTAMPS = joinpath(PATH_DATA, "behaviour")
CFOS_DIMS = (1770, 1890, 1600)
START_OFFSET = -54000
END_OFFSET = 27000


using Parquet
using DataFrames
using CSV
using HDF5
using Statistics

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

function make_mouse_map(moseq_df::DataFrame)
	brain_map = read_translator()
	mouse_names = unique(moseq_df.SubjectName)
	session_names = unique(moseq_df.SessionName)
	
	mouse_map = Dict()
	
	for mouse_name in 1:length(mouse_names)
        name = "mouse"*string(mouse_name)
        for session in session_names
            # Extract info for this mouse
            mouse_ID,_ = translate_brains(brain_map, session, name)
            mouse_ID = lstrip(mouse_ID, '0')
			
			mouse_map[mouse_ID] = (name, session)
		end
	end
	
	return mouse_map
end

# ===
# LOADING DATA
# ===

"""
    load_cfos_data(brain_id::String)
"""

function load_syllables()
    fname = joinpath(PATH_MOSEQ, "twarhmm_results.h5")
	fid = h5open(fname, "r")
	vals = Dict()
	for key in keys(fid)
		vals[key] = read(fid[key])
	end
	close(fid)
	return vals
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
    PATH_DATA = "../data"
	PATH_MOSEQ = joinpath(PATH_DATA, "behaviour/")
	fname = joinpath(PATH_MOSEQ, "mouse_scalars.h5")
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

function load_timestamp_data()
    path = joinpath(PATH_TIMESTAMPS, "frameStamps.csv")
    timestamps = DataFrame(CSV.File(path, header=0))
    
    frames = zeros(4,length(timestamps[:,1]))
    frames[1,:] = timestamps[:,1] .+ START_OFFSET
    frames[2,:] = timestamps[:,1] 
    frames[3,:] = timestamps[:,2] 
    frames[4,:] = timestamps[:,2] .+ END_OFFSET
    return convert(Array{Int,2},frames)
end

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

    return moseq_df, syll_df
end

