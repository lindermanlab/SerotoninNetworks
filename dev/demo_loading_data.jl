using Pkg; 
Pkg.activate(@__DIR__)
Pkg.instantiate()

using Revise
using SerotoninNetworks

using SerotoninNetworks: normalized_bincount

IDS = [1, 151, 36, 59]




# Load mice

mice = make_mice(IDS)





# DEBUG
for m in mice
    @show length(m.velocity), length(m.position), length(m.syllables)
end