module SerotoninNetworks

# ===
# Imports
# ===

# Loading files
using DataFrames, CSV, HDF5

# ===
# Exports
# ===

# Mouse API
export make_mice
export get_id, get_drug, get_num_syllables, get_syllables, get_syllable_distribution
export filter_cfos_data


# ===
# Includes
# ===
include("files.jl")
include("mouse.jl")
include("utils.jl")

end
