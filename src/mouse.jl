# Code for storing all the data in a mouse datatype

Base.@kwdef mutable struct Mouse
    # Labels etc.
    id::Int  # Unique!
    
    # Behaviour data
    num_syllables::Int
    syllables
    position::Vector{Int64}
    velocity::Vector{Int64}

    # Drug data
    drug::Int

    # Cfos data
    cfos_points
    cfos_intensities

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


"""
    get_syllable_distribution(m::Mouse, num_epochs::Int=1)

Return the distribution across syllables during each of the `num_epochs` epochs.
Each epoch spans the same duration in time.
"""
function get_syllable_distribution(m::Mouse, num_epochs::Int=1)
    K = get_num_syllables(m)

    ΔT = (m.last_frame - m.first_frame) ÷ num_epochs
    indices = collect((m.first_frame - 1) : ΔT : m.last_frame)
    @assert length(indices) == (num_epochs + 1)
    slices = [(indices[e]+1):indices[e+1] for e in 1:num_epochs]

    syllable_distribution = zeros(K, num_epochs)
    for (e, slice) in enumerate(slices)
        syllable_distribution[:, e] = _normalized_bincount(get_syllables(m)[slice], K)
    end

    return syllable_distribution
end

function get_radii(r, num_bins)
    num_bins = num_bins+1
    return abs.([r*sqrt(1-x*(1/num_bins)) for x in num_bins-1:-1:1])
end

function label_epochs(m::Mouse; num_epochs::Int=1)
	@assert num_epochs%4==0 #we have 3 base epochs; but the light-on occurs exactly halfway through and the light-off occurs 3/4 of the way through. Thus, we need at least 4 epochs
	
	ΔT = div(m.last_frame-m.first_frame,num_epochs)
	indices = collect(m.first_frame:ΔT:m.last_frame)
	
	indices[div(num_epochs,2)+1] = m.on_frame
	indices[end-div(num_epochs,4)] = m.off_frame
		
	syllables = copy(m.syllables)
	position = copy(m.position)
	velocity = copy(m.velocity)
	
	df = DataFrame([Int64,Int64,Int64,Int64,Int64], [:ID, :epoch, :syllables, :position, :velocity])
		
	for i in 1:num_epochs
		syllables_i = syllables[indices[i]:indices[i+1]]
		position_i = position[indices[i]:indices[i+1]]
		velocity_i = velocity[indices[i]:indices[i+1]]
		label_i = [m.ID for j in 1:length(syllables_i)]
		epoch_i = [i for j in 1:length(syllables_i)]
				
		# make a dataframe
		df_i = DataFrame(ID=label_i, epoch=epoch_i, syllables=syllables_i, position=position_i, velocity=velocity_i)
		
		append!(df,df_i)
		
	end
	return df
end

function _bincount(x, K) 
    counts = zeros(K)
    for xi in x
        counts[xi] += 1
    end
    return counts
end

_normalized_bincount(x, K) = _bincount(x, K) / length(x)




# ===
# Constructors
# ===

make_mice(id::Int) = first(make_mice([id]))

function make_mice(ids::Vector{Int}; num_position_bins=3, num_velocity_bins=5)
    timestamp_data = load_timestamp_data()
    syllable_data = load_syllable_data()
    drug_data = load_drug_data()
    XYZ, I = load_cfos()
    position_x, position_y, r, velocity = load_scalars()
    rs = get_radii(r, num_position_bins)

    return map(i -> Mouse(i, timestamp_data, syllable_data, position_x, position_y, rs, velocity, 
                                                       num_velocity_bins, drug_data, XYZ, I), ids) 
end

function Mouse(id::Int, timestamp_data, syllable_data, position_x, position_y, rs, velocity, 
                                    num_velocity_bins, drug_data, cfos_pts, cfos_intensities)
    tm = timestamp_data[id]

    println(rs)
    
    # position processing
    function get_position_bin(x,y)
        r = sqrt(x^2+y^2)
        for (i,ri) in enumerate(rs)
            if ri>r
                return i
            end
        end
        return (length(rs))
    end

    pos_x = position_x[string(id)]
    pos_y = position_y[string(id)]
    pos_bin = get_position_bin.(pos_x,pos_y) # these are indices

    # velocity processing 
    v = velocity[string(id)]
    v_hist = fit(Histogram, v, 1:(num_velocity_bins-1)) 
    v_binned = StatsBase.binindex.(Ref(v_hist), v)
    v_binned .+= 1 # turn these into indices

    try
        Mouse(
        id=id,
        num_syllables=syllable_data[:num_syllables],
        syllables=syllable_data[id],
        position = pos_bin,
        velocity = v_binned,
        drug=drug_data[id],
        cfos_points = cfos_pts[id],
        cfos_intensities = cfos_intensities[id],
        first_frame=tm.first,
        on_frame=tm.on,
        off_frame=tm.off,
        last_frame=tm.last,
    )
    catch
        println("Mouse ", id, " does not have full data suite")
    end 
end