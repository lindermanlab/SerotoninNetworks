module MouseStruct

include("utilsv2.jl")

mutable struct Mouse
    ## Labels etc.
    ID::Int # UNIQUE!
    # date # NOT UNIQUE!
    # name # NOT UNIQUE!
    
    ## Behaviour data
    # moseq
    syllables::Vector{Int64}
    # syllable_summary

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



"""
    process_mice(mice::Array{Int64,1})

    Valid keyword arguments

Array containing the indices of the mice to process 
    mice::Array{Int64,1}
"""

function extract_syllables(m_moseq_df)
    # Extracts the syllable list for each mouse 
    return m_moseq_df[!,"labels (usage sort)"]
end

# function process_mice(MICE_IDS::Array{String,1})
#     mice_IDs = parse.(Int64,MICE_IDS)
	
# 	moseq_df, syll_df = load_moseq_data()
# 	mouse_map = make_mouse_map(moseq_df)
#     timestamps = load_timestamp_data()
	
# 	function MakeMouse(m::Int)
#         name, date = mouse_map[string(m)]
#         # Filter moseq_df and syll_df to include only the mice we want
#         try
# 			m_moseq_df = moseq_df[(moseq_df.SessionName .== date) .& (moseq_df.SubjectName .== name), :]
# 			m_syll_df = syll_df[(syll_df.SessionName .== date) .& (syll_df.SubjectName .== name), :]
#             syllables = extract_syllables(m_moseq_df)
# 			drug = get_drug_condition(string(m))

# 			return Mouse(m,date,name,m_moseq_df,syllables,m_syll_df,drug,timestamps[1,m],
# 			timestamps[2,m],timestamps[3,m],timestamps[4,m])
#         catch
#             println("Mouse ",m, " does not exist")
#         end  
    
#     end
    
#     #we process each of the mice
#     MakeMouse.(mice_IDs)
# end

function process_mice(MICE_IDS::Array{String,1})
    mice_IDs = parse.(Int64,MICE_IDS)
    timestamps = load_timestamp_data()
    syllables = load_behaviour()
	
	function MakeMouse(m::Int)
        # Filter to include only the mice we want
        try
            m_syllables = syllables[string(m)]
			drug = get_drug_condition(string(m))

			return Mouse(m,m_syllables,drug,timestamps[1,m],
			timestamps[2,m],timestamps[3,m],timestamps[4,m])
        catch
            println("Mouse ",m, " does not exist")
        end  
    
    end
    
    #we process each of the mice
    MakeMouse.(mice_IDs)
end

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
	
	syllables_by_epoch = zeros(NUM_MOSEQ_STATES+1,num_epochs)
	
	all_syllables = copy(m.syllables)
	replace!(all_syllables, -5=>NUM_MOSEQ_STATES+1)
	
	for i in 1:num_epochs
		syllables_by_epoch[:,i] = state_distribution(all_syllables[indices[i]:indices[i+1]], NUM_MOSEQ_STATES+1)
	end
	return syllables_by_epoch
end

export process_mice, syllable_distribution_by_epoch, drug, ID, syllables

end





