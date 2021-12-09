CFOS_DIMS = (378, 354, 320)

"""
    voxelize(coords, voxel_size; cfos_dims=CFOS_DIMS)
"""
function voxelize(coords; voxel_size=10, cfos_dims=CFOS_DIMS)
    get_voxel = c -> ceil.(Int, c ./ voxel_size)
    dims = get_voxel(cfos_dims)

    counts = zeros(dims...)
    for c in zip(coords...)
        counts[get_voxel(c)...] += 1
    end

    return counts
end

function get_atlas(resolution=10)
    full_atlas = load(PATH_ATLAS).data
    return full_atlas[1:resolution:end, 1:resolution:end, 1:resolution:end]
end

function process_moseq_dataframe(moseq_df)
    # Do translation
    map = read_translator()
    mouse_names = unique(moseq_df.SubjectName)
    session_names = unique(moseq_df.SessionName)

    # Process the syllable summary dataframe
    moseq_df[!,"name"] .= ""

    for m in 1:length(mouse_names)
        name = "mouse"*string(m)
        for session in session_names
            #extract only the info for this mouse
            mouse_ID,_ = translate_brains(map, session, name)
            mouse_ID = lstrip(mouse_ID,'0') #remove leading zeros

            indices = (moseq_df.SessionName .== session) .& (moseq_df.SubjectName .== name)
            moseq_df[indices, "name"] .= mouse_ID
        end
    end
    return moseq_df
end

function get_syllable_summary(syll_df)
    # Do translation
    map = read_translator()
    mouse_names = unique(syll_df.SubjectName)
    session_names = unique(syll_df.SessionName)

    # Process the syllable summary dataframe
    K = maximum(syll_df.syllable)+1
    summary = Dict()
    syll_df[!,"name"] .= ""

    for m in 1:length(mouse_names)
        name = "mouse"*string(m)
        for session in session_names
            #extract only the info for this mouse
            mouse_ID,_ = translate_brains(map, session, name)
            mouse_ID = lstrip(mouse_ID,'0') #remove leading zeros

            indices = (syll_df.SessionName .== session) .& (syll_df.SubjectName .== name)
            sub_syll = syll_df[indices,:]
            syll_df[indices, "name"] .= mouse_ID

            usage = zeros(K)
            for k in 0:K-1
                try
                    # May throw error for unused syllables
                    usage[k+1] = sub_syll[sub_syll.syllable .== k,:].usage[1] 
                catch _
                    # If syllable is unused
                    usage[k+1] = 0 
                end
            end

            summary[mouse_ID] = usage
        end
        
    end

    return summary
end
