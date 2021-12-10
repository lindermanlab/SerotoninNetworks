# Utility functions


"""
    voxelize(fos, voxel_size; cfos_dims=CFOS_DIMS)
"""
function voxelize(fos; voxel_size=1, cfos_dims=CFOS_DIMS)
    fos = deepcopy(fos)

    fos.xx = get_voxel.(fos.x, voxel_size)
    fos.yy = get_voxel.(fos.y, voxel_size)
    fos.zz = get_voxel.(fos.z, voxel_size)

    gdf = groupby(fos, [:xx, :yy, :zz])
    fos_small = combine(gdf, :i => sum)

    dims = get_voxel.(cfos_dims, voxel_size)
    counts = zeros(dims...)

    for r in eachrow(fos_small)
        counts[r.xx, r.yy, r.zz] += r.i_sum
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

get_voxel(x, v) = ceil.(Int, x / v)