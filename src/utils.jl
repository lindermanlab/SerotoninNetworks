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