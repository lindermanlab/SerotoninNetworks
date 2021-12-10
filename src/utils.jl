# Utility functions


"""
    voxelize(coords, voxel_size; cfos_dims=CFOS_DIMS)
"""
function voxelize(coords; voxel_size=1, cfos_dims=CFOS_DIMS)
    get_voxel = c -> ceil.(Int, c ./ voxel_size)
    dims = get_voxel(cfos_dims)

    counts = zeros(dims...)
    for c in zip(coords...)
        counts[get_voxel(c)...] += 1
    end

    return counts
end

function _bincount(x, K) 
    counts = zeros(K)
    for xi in x
        counts[xi] += 1
    end
    return counts
end

normalized_bincount(x, K) = _bincount(x, K) / length(x)

normalized_bincount(x) = normalized_bincount(x, maximum(x))