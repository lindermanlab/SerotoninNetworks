using Pkg 
Pkg.add("Flux") # not sure if this is the best way to do this.
Pkg.activate(joinpath(@__DIR__, "../../dev/"))

using BSON
using StatsBase: mean
using LinearAlgebra: norm
using Random

# addition of new opt algo
using Flux: ADAM #uncomment when using the ADAM algo

using Revise
using SerotoninNetworks


DATAPATH = joinpath(@__DIR__, "../../data/")

FOS_DATA = joinpath(DATAPATH, "cfos_data.bson")

FOS_FACTOR_RESULTS = joinpath(DATAPATH, "cfos_factorization_results.bson")

ALLEN_REGIONS = joinpath(DATAPATH, "atlas_89x95x80.bson")

FACTOR_NAMES = (
    "fos",
    "seq",
    "pos",
    "epoch",
    "mouse",
)


fos_factor_results_path(id; dir=DATAPATH) = joinpath(dir, "cfos_factor_results_$(id).bson")
factor_results_path(id; dir=DATAPATH) = joinpath(dir, "factor_results_$(id).bson")



function get_behavioral_data(; num_epoch, num_position, should_center, hidden_pc)
    ids = get_all_ids()
    # from mouse.jl
    mice = make_mice(ids; use_fos=false, num_position_bins=num_position)
    drugs = [m.drug for m in mice]
    
    # Get behavioral distribution for each mouse
    data = map(m -> get_behavior_distribution(m, num_epoch; keys=["syllables", "position"]), mice)
    # because the above gives keys of syllables,position
    # the output is a tensor (for each mouse) of num_syllables (50) x num_position (10) x num_epochs (12)

    # Concatenate them
    Xb = reduce((a, b) -> cat(a, b, dims=4), data)

    # Reorder dims so that mouse comes first
    Xb = permutedims(Xb, (4, 1, 2, 3))

    # Optionally center the data using the saline average
    if should_center
        saline_behavior = mean(Xb[drugs .== 10, :, :, :], dims=1)
        Xb .-= saline_behavior
    end    

    # # Optionally flatten
    # if should_flatten
    #     Xb = reshape(Xb, m, :)
    # end

    # Create mask
    Mb = rand(size(Xb)...) .> hidden_pc

    return Xb, Mb
end

function get_fos_data(; 
    log_transform,
    should_center,
    standardize_voxel_weights, 
    hidden_pc,
    count_thresh=25, 
    normalize_batches=true,
    weight_bias=0.10,
)
    # Load raw data
    _bson_file = BSON.load(FOS_DATA)
    X, dims, drugs, ids = [_bson_file[k] for k in [:X, :dims, :drugs, :ids]]

    # Drop dead voxels
    # num_voxels = size(X, 2)
    alive_voxels = (sum(X, dims=1) .> count_thresh)[1, :]
    X = X[:, alive_voxels]

    # Create mask
    M_train = rand(size(X)...) .> hidden_pc
    M_obs = (X .> 0)  # Include all empty voxels in the mask, since these were "unobserved"

    # Normalize by mouse total fos intensity
    # We do this because batch effects were much larger than drug group effects on total fos
    if normalize_batches
        X = 1f6 * (X ./ sum(X, dims=2))
    end

    # Transform to log space
    if log_transform
        X = log.(X .+ 1)
    end

    if should_center
        saline = mean(X[drugs .== 10, :], dims=1)
        X = X .- saline
    end

    if standardize_voxel_weights
        weights = sqrt.(sum(X .^ 2, dims=1) / size(X, 1))
        weights .+= weight_bias * mean(weights)
        X = X ./ weights
    end

    X = Float32.(X)

    return X, M_train, M_obs, drugs
end

function get_allen(count_thresh=25)
    # Load raw data
    _bson_file = BSON.load(FOS_DATA)
    X, dims, drugs, ids = [_bson_file[k] for k in [:X, :dims, :drugs, :ids]]

    # find dead voxels
    alive_voxels = (sum(X, dims=1) .> count_thresh)[1, :]

    #load atlas
    _atlas_bson = BSON.load(ALLEN_REGIONS)
    A = _atlas_bson[:atlas]
    A = A[alive_voxels]
    return(vec(A))
end


# # Save inputs
# params = (K_range=K_range, hidden_pc=hidden_pc, drugs=drugs, ids=ids, dims=dims, num_voxels=num_voxels)
# bson(fos_factor_results_path("inputs"), X=X, M=M_train, saline=saline, M0=M_obs, alive_voxels=alive_voxels, params=params)

