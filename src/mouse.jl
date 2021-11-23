Base.@kwdef mutable struct Mouse
    # Labels etc.
    id::Int  # Unique!
    
    # Behaviour data
    num_syllables::Int
    syllables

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

function make_mice(ids::Vector{Int})
    timestamp_data = load_timestamp_data()
    syllable_data = load_syllable_data()
    drug_data = load_drug_data()
    cfos_pts = load_pts()
    cfos_intensities = load_intensities()

    return map(i -> Mouse(i, timestamp_data, syllable_data, drug_data, cfos_pts, cfos_intensities), ids) 
end

function Mouse(id::Int, timestamp_data, syllable_data, drug_data, cfos_pts, cfos_intensities)
    tm = timestamp_data[id]
    try
        Mouse(
        id=id,
        num_syllables=syllable_data[:num_syllables],
        syllables=syllable_data[id],
        drug=drug_data[id],
        cfos_points = cfos_pts[id],
        cfos_intensities = cfos_intensities[id],
        first_frame=tm.first,
        on_frame=tm.on,
        off_frame=tm.off,
        last_frame=tm.last,
    )
    catch
        println("Mouse ", id, " does not full data suite")
    end 
end