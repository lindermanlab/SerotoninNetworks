using StatsBase: percentile
# Code for storing all the data in a mouse

Base.@kwdef mutable struct Mouse
    # Labels etc.
    id::Int  # Unique!
    
    # Behaviour data
    num_syllables::Int
    num_position::Int
    num_velocity::Int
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

"""
    get_syllable_distribution(m::Mouse, num_epochs::Int=1)

Return the distribution across syllables during each of the `num_epochs` epochs.
Each epoch spans the same duration in time.
"""
get_syllable_distribution(m::Mouse, num_epochs::Int=1) = 
    get_behavior_distribution(m, num_epochs; keys=["syllables"])

"""
    get_behavior_distribution(m::Mouse, num_epochs::Int=1, keys=["syllables", "position", "velocity"])

Return the distribution across syllables during each of the `num_epochs` epochs.
Each epoch spans the same duration in time.
"""
function get_behavior_distribution(
    m::Mouse, 
    num_epochs::Int=1; 
    keys=["syllables", "position", "velocity"]
)
    # Split across epochs
    ΔT = (m.last_frame - m.first_frame) ÷ num_epochs
    indices = collect((m.first_frame - 1):ΔT:m.last_frame)
    @assert length(indices) == (num_epochs + 1)
    slices = [(indices[e]+1):indices[e+1] for e in 1:num_epochs]

    # Get bincounts
    dims = [getproperty(m, Symbol("num_" * k)) for k in keys]
    data_distribution = zeros(dims..., num_epochs) #tensor of num_syllables (50) x num_position (10) x num_velocity(?) x num_epochs (12)

    for (e, slice) in enumerate(slices)
        df = DataFrame(Dict(k => getproperty(m, Symbol(k))[slice] for k in keys))
        cdf = combine(groupby(df, Symbol.(keys)), nrow)

        for row in eachrow(cdf)
            # notice the last e after the splatted keys
            # this e is where the epoch (time) information comes in
            data_distribution[Tuple(getproperty(row, k) for k in keys)..., e] = row.nrow
        end
    end

    return data_distribution
end

get_cfos_regions(m::Mouse) = m.cfos_by_region




# ===
# Constructors
# ===

make_mice(id::Int) = first(make_mice([id]))

function make_mice(
    ids::Vector{Int}; 
    num_position_bins=3, 
    num_velocity_bins=5, 
    voxel_size=4,
    use_fos=true,
    verbose=true,
)
    drugs = load_drug_data()
    if use_fos
        fos, fos_R = load_cfos(ids, verbose=verbose)
    else
        fos, fos_R = nothing, nothing
    end

    timestamps = load_timestamp_data()
    syllables = load_syllable_data()
    radii, velocities = load_scalar_data() #this fxn from files.jl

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
    num_position,
    num_velocity
)
    try
        tm = timestamp_data[id]
        fos = isnothing(cfos_data) ? nothing : voxelize(cfos_data[id]; voxel_size=voxel_size)
        cfos_by_region = isnothing(cfos_region_data) ? nothing : cfos_region_data[id]

        Mouse(
            id=id,
            num_syllables=syllable_data[:num_syllables],
            num_position=num_position, 
            num_velocity=num_velocity,
            syllables=syllable_data[id],
            position=radii_data[id],
            velocity=velocity_data[id],
            drug=drug_data[id],
            cfos=fos,
            cfos_by_region=cfos_by_region,
            voxel_size=voxel_size,
            first_frame=tm.first,
            on_frame=tm.on,
            off_frame=tm.off,
            last_frame=tm.last,
        )
    catch
        @warn "Mouse $id does not have full data suite"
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