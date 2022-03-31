# Construct data matrix for factorization
include("util.jl")


# Load mouse data
ids = get_all_ids()
mice = make_mice(ids)
m = length(mice)


# Make matrix
fos = reduce(vcat, [reshape(m.cfos, 1, :) for m in mice])
fos_dims = size(mice[1].cfos)
drugs = [m.drug for m in mice]
ids = [m.id for m in mice]


# Save
bson(FOS_DATA, X=fos, drugs=drugs, dims=fos_dims, ids=ids)
