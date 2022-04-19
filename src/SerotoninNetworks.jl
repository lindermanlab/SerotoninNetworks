module SerotoninNetworks

# ===
# Imports
# ===

# Loading files
using DataFrames
using FileIO
using CSV, HDF5, NRRD

# Statistics
using StatsBase: mean, nquantile
using LinearAlgebra: norm, mul!

# Tensors
using Tullio: @tullio

# Algorithms
import Flux
import Flux: update!


# ===
# Exports
# ===

# Mouse API
export Mouse, make_mice
export get_id, get_drug, get_num_syllables, get_syllables
export get_cfos, get_cfos_regions, get_syllable_distribution, get_behavior_distribution

# Additional data
export load_atlas, get_all_ids

# Utilities
export voxelize, normalized_bincount

# Factorizations
export predict
export MatrixFactorization, TensorFactorization, CollectiveFactorization
export SquareLoss, AbsoluteLoss, MaskedLoss
export projected_gradient_descent, AdaptiveDescent
export Flux



# ===
# Constants
# ===

START_OFFSET = 54000
STOP_OFFSET = 27000
CFOS_DIMS = (354, 378, 320)




# ===
# Includes
# ===

include("utils.jl")
include("files.jl")
include("mouse.jl")
include("factorization.jl")

end
