include("utils.jl")

# Construct mice
ids = get_all_ids()
mice = make_mice(ids; num_position_bins=NUM_SCALAR_BINS, num_velocity_bins=NUM_SCALAR_BINS, use_fos=false)
num_mice = length(mice)

# Make labels
y = [m.drug for m in mice]

# Make features
make_data_matrix = op -> mapreduce(m -> reshape(op(m), 1, :), vcat, mice)

Xs = Dict()
Xs["moseq"] = make_data_matrix(get_syllable_distribution)
Xs["epoch"] = make_data_matrix(m -> get_syllable_distribution(m, 4))
Xs["pos"] = make_data_matrix(m -> normalized_bincount(m.position, NUM_SCALAR_BINS))
Xs["vel"] = make_data_matrix(m -> normalized_bincount(m.velocity, NUM_SCALAR_BINS))
Xs["pv"] = [Xs["pos"] Xs["vel"]]


# Fit
results = Dict()

for (id, X) in Xs
    println("\nFitting $(id)...")
    @time results[id] = score_and_save("$(id).jld", X, y)
end
