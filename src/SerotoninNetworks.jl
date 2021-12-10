module SerotoninNetworks

# ===
# Imports
# ===

# Loading files
using DataFrames
using FileIO
using CSV, HDF5, NRRD

# Statistics
using StatsBase: mean




# ===
# Exports
# ===

# Mouse API
export Mouse, make_mice
export get_id, get_drug, get_num_syllables, get_syllables, get_syllable_distribution
export voxelize, label_epochs, load_atlas

# Additional data
export load_atlas




# ===
# Constants
# ===

START_OFFSET = 54000
STOP_OFFSET = 27000
CFOS_DIMS = (378, 354, 320)




# ===
# Includes
# ===

include("files.jl")
include("mouse.jl")
include("utils.jl")

end
