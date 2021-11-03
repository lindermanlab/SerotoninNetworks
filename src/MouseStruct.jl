using DataFrames

module MouseStruct

include("utilsv2.jl")

mutable struct Mouse
    ## Labels etc.
    ID::Int # UNIQUE!
    
    ## Behaviour data
    syllables::Vector{Int64}
    position::Vector{Int64}
    velocity::Vector{Int64}

    ## Drug data
    drug::Int

    ## Epoch data
    start_frame::Int
    light_on_frame::Int
    light_off_frame::Int
    end_frame::Int
end

function drug(m::Mouse)
    return m.drug
end

function ID(m::Mouse)
    return m.ID
end

function syllables(m::Mouse)
    return m.syllables
end

function position(m::Mouse)
    return m.position
end

function velocity(m::Mouse)
    return m.velocity
end


"""
    process_mice(mice::Array{Int64,1})

    Valid keyword arguments

Array containing the indices of the mice to process 
    mice::Array{Int64,1}
"""

function state_distribution(syllable_list, num_states)
	counts = [count(x->(x==i), syllable_list) for i in 1:num_states]
	@assert sum(counts)>0
	return counts/sum(counts)
end

function syllable_distribution_by_epoch(m::MouseStruct.Mouse, num_epochs::Int, NUM_MOSEQ_STATES::Int)
	@assert num_epochs%4==0 #we have 3 base epochs; but the light-on occurs exactly halfway through and the light-off occurs 3/4 of the way through. Thus, we need at least 4 epochs
	
	ΔT = div(m.end_frame-m.start_frame,num_epochs)
	indices = collect(m.start_frame:ΔT:m.end_frame)
	
	indices[div(num_epochs,2)+1] = m.light_on_frame
	indices[end-div(num_epochs,4)] = m.light_off_frame
	
	syllables_by_epoch = zeros(NUM_MOSEQ_STATES,num_epochs)
	
	all_syllables = copy(m.syllables)
	replace!(all_syllables, -5=>NUM_MOSEQ_STATES+1)
	
	for i in 1:num_epochs
		syllables_by_epoch[:,i] = state_distribution(all_syllables[indices[i]:indices[i+1]], NUM_MOSEQ_STATES)
	end
	return syllables_by_epoch
end

function get_counts(mice, num_epochs::Int)
	dfs = vcat(label_epochs.(mice[2:end], 4)...)
	counts = combine(groupby(dfs, [:ID, :epoch, :syllables, :position, :velocity]), nrow => :count)
end

function label_epochs(m::MouseStruct.Mouse, num_epochs::Int)
	@assert num_epochs%4==0 #we have 3 base epochs; but the light-on occurs exactly halfway through and the light-off occurs 3/4 of the way through. Thus, we need at least 4 epochs
	
	ΔT = div(m.end_frame-m.start_frame,num_epochs)
	indices = collect(m.start_frame:ΔT:m.end_frame)
	
	indices[div(num_epochs,2)+1] = m.light_on_frame
	indices[end-div(num_epochs,4)] = m.light_off_frame
		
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

function get_radii(r, num_bins)
    num_bins = num_bins+1
    return abs.([r*sqrt(1-x*(1/num_bins)) for x in num_bins-1:-1:1])
end

function process_mice(MICE_IDS::Array{String,1}, num_position_bins=3, num_velocity_bins=5)
    mice_IDs = parse.(Int64,MICE_IDS)
    timestamps = load_timestamp_data()
    syllables = load_syllables()
    position_x, position_y, r, velocity = load_scalars()
    rs = get_radii(r, num_position_bins)

    function get_position_bin(x,y)
        r = sqrt(x^2+y^2)
        for (i,ri) in enumerate(rs)
            if ri>r
                return i
            end
        end
        return (length(rs))
    end
	
	function MakeMouse(m::Int)
        # Filter to include only the mice we want
        try
            m_syllables = syllables[string(m)]
            m_syllables .+= 1 # turn these into indices
			drug = get_drug_condition(string(m))
            
            # position
            pos_x = position_x[string(m)]
            pos_y = position_y[string(m)]
            pos_bin = get_position_bin.(pos_x,pos_y) # these are indices

            # velocity
            v = velocity[string(m)]
            v_hist = fit(Histogram, v, 1:(num_velocity_bins-1)) 
            v_binned = StatsBase.binindex.(Ref(v_hist), v)
            v_binned .+= 1 # turn these into indices

			return Mouse(m,m_syllables,pos_bin,v_binned,drug,timestamps[1,m],
			timestamps[2,m],timestamps[3,m],timestamps[4,m])
        catch
            println("Mouse ",m, " does not exist")
        end  
    
    end
    
    #we process each of the mice
    MakeMouse.(mice_IDs)
end

export process_mice, syllable_distribution_by_epoch, drug, ID, syllables, position, velocity

end





