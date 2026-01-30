# Join `points` and `intensities` tables into single tables `cfos`
#
# Example usage:
# ```
# julia scripts/join_cfos_tables.jl ~/Downloads/points ~/Downloads/intensities
# ```
using Pkg
Pkg.activate(joinpath(@__DIR__, "../dev"))
Pkg.instantiate()

using DataFrames, CSV
using SerotoninNetworks: CFOS_DIMS




# Load command line arguments
@assert length(ARGS) == 2
dir_points = ARGS[1]
dir_intensities = ARGS[2]




# Intialize results directory
dir_cfos = joinpath(@__DIR__, "../data/cfos")
if !isdir(dir_cfos)
    mkdir(dir_cfos)
end




# Iterate through points directory, and join with an intensity table if one exists
for f_point in readdir(dir_points)
    try
        id = f_point[1:3]
        f_intensity = id * "_intensity.csv"

        # Load tables
        cfos = DataFrame(CSV.File(joinpath(dir_points, f_point), header=["x", "y", "z"]))
        intensity = DataFrame(CSV.File(joinpath(dir_intensities, f_intensity, header=["i"])))

        # Join
        cfos.i = intensity.i

        # Filter points that are out of bounds
        f = c -> all(0 .<= x .<= CFOS_DIMS)
        filter!([:x, :y, :z] => f, cfos)

        CSV.write(dir_cfos, cfos, writeheader=false)
    catch
        println("$f_point has no associated intensity.")
    end
end
