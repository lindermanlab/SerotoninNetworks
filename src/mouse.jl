using StatsBase: percentile
# Code for storing all the data in a mouse

Base.@kwdef mutable struct Mouse
    # Labels etc.
    id::Int  # Unique!
    
    # Behaviour data
    num_syllables::Int
    num_position_bins::Int
    num_velocity_bins::Int
    syllables
    position::Vector{Int64}
    velocity::Vector{Int64}

    # Drug data
    drug::Int

    # Cfos data
    voxel_size::Int
    cfos
    cfos_by_region

    # Epoch data
    first_frame
    on_frame
    off_frame
    last_frame
end




# ===
# Interface
# ===

get_id(m::Mouse) = m.id

get_drug(m::Mouse) = m.drug

get_num_syllables(m::Mouse) = m.num_syllables

get_syllables(m::Mouse) = m.syllables

get_position(m::Mouse) = m.position

get_velocity(m::Mouse) = m.velocity

get_cfos(m::Mouse) = m.cfos

get_cfos_regions(m::Mouse) = m.cfos_by_region

summarize_behaviour(m::Mouse; num_epochs=4) = label_epochs(m, num_epochs)

# """
#     get_syllable_distribution(m::Mouse, num_epochs::Int=1)

# Return the distribution across syllables during each of the `num_epochs` epochs.
# Each epoch spans the same duration in time.
# """
# function get_syllable_distribution(m::Mouse, num_epochs::Int=1)
#     K = get_num_syllables(m)

#     ΔT = (m.last_frame - m.first_frame) ÷ num_epochs
#     indices = collect((m.first_frame - 1):ΔT:m.last_frame)
#     @assert length(indices) == (num_epochs + 1)
#     slices = [(indices[e]+1):indices[e+1] for e in 1:num_epochs]

#     syllable_distribution = zeros(K, num_epochs)
#     for (e, slice) in enumerate(slices)
#         syllable_distribution[:, e] = _normalized_bincount(get_syllables(m)[slice], K)
#     end

#     return syllable_distribution
# end

function label_epochs(m::Mouse, num_epochs::Int)
	@assert num_epochs%4==0 #we have 3 base epochs; but the light-on occurs exactly halfway through and the light-off occurs 3/4 of the way through. Thus, we need at least 4 epochs

	ΔT = div(m.last_frame-m.first_frame,num_epochs)
	indices = collect(m.first_frame:ΔT:m.last_frame)

	indices[div(num_epochs,2)+1] = m.on_frame
	indices[end-div(num_epochs,4)] = m.off_frame

	syllables = copy(m.syllables)
	position = copy(m.position)
	velocity = copy(m.velocity)

	df = DataFrame([Int64,Int64,Int64,Int64,Int64,Int64], [:ID, :epoch, :syllables, :position, :velocity, :count])

	for i in 1:num_epochs
		syllables_i = syllables[indices[i]:indices[i+1]]
		position_i = position[indices[i]:indices[i+1]]
		velocity_i = velocity[indices[i]:indices[i+1]]
		label_i = [m.id for j in 1:length(syllables_i)]
		epoch_i = [i for j in 1:length(syllables_i)]
        count_i = [1 for j in 1:length(syllables_i)]

		# make a dataframe
		df_i = DataFrame(ID=label_i, epoch=epoch_i, syllables=syllables_i, 
                        position=position_i, velocity=velocity_i,count=count_i)

		append!(df,df_i)

	end
    gdf = groupby(df, [:ID,:epoch,:syllables,:position,:velocity])
    cdf = combine(gdf, :count => sum)

    mat = zeros(num_epochs, m.num_syllables, m.num_position_bins, m.num_velocity_bins)
    for row in eachrow(cdf)
        mat[row.epoch, row.syllables, row.position, row.velocity] = row.count_sum
    end
	return mat
end




# ===
# Constructors
# ===

make_mice(id::Int) = first(make_mice([id]))

function make_mice(
    ids::Vector{Int}; 
    num_position_bins=3, 
    num_velocity_bins=5, 
    voxel_size=3,
    verbose=true
)
    drugs = load_drug_data()
    fos, fos_R = load_cfos(ids, verbose=verbose)

    timestamps = load_timestamp_data()
    syllables = load_syllable_data()
    radii, velocities = load_scalar_data()

    radii = _put_in_bins(radii, _make_radii_bins(radii, num_position_bins))
    velocities = _put_in_bins(velocities, num_velocity_bins)

    f = i -> Mouse(i, drugs, fos, fos_R, timestamps, syllables, radii, velocities, voxel_size, num_position_bins, num_velocity_bins)
    return map(f, ids) 
end

function Mouse(
    id::Int, 
    drug_data,
    cfos_data,
    cfos_region_data,
    timestamp_data, 
    syllable_data, 
    radii_data, 
    velocity_data, 
    voxel_size,
    num_position_bins,
    num_velocity_bins
)
    tm = timestamp_data[id]

    try
        Mouse(
            id=id,
            num_syllables=syllable_data[:num_syllables],
            num_position_bins=num_position_bins, 
            num_velocity_bins=num_velocity_bins,
            syllables=syllable_data[id],
            position=radii_data[id],
            velocity=velocity_data[id],
            drug=drug_data[id],
            cfos=nothing,#voxelize(cfos_data[id]; voxel_size=voxel_size),
            cfos_by_region=cfos_region_data[id],
            voxel_size=voxel_size,
            first_frame=tm.first,
            on_frame=tm.on,
            off_frame=tm.off,
            last_frame=tm.last,
        )
    catch
        println("Mouse ", id, " does not have full data suite")
    end 
end




# ===
# Helpers
# ===

"""
    _make_radii_bins(radii, num_bins)

Compute the maximum radius for each bin so that each bin has equal area. Note that this is
given by the formula rk = √(k * a / π).
"""
function _make_radii_bins(radii, num_bins)
    R = reduce(maximum ∘ vcat, values(radii))
    area_per_bin = π*R^2 / num_bins
    return map(k -> sqrt(k * area_per_bin / π), 1:num_bins)
end

function _put_in_bins(data, num_bins::Int)
    full_dataset = reduce(vcat, values(data))
    data_max = percentile(full_dataset, 90)
    
    bins = nquantile(full_dataset, num_bins)[2:end]
    
    return _put_in_bins(data, bins)
end
function _put_in_bins(data, bins)
    discretize = x -> findfirst(>=(x), bins)

    binned_data = Dict()
    for (k, v) in data
        binned_data[k] = discretize.(v)
    end

    return binned_data
end