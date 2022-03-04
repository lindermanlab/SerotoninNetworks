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
Xs["1pos"] = make_data_matrix(m -> normalized_bincount(m.position, NUM_SCALAR_BINS))
Xs["2vel"] = make_data_matrix(m -> normalized_bincount(m.velocity, NUM_SCALAR_BINS))
Xs["3pve"] = [Xs["1pos"] Xs["2vel"]]
Xs["4seq"] = make_data_matrix(get_syllable_distribution)
Xs["5epo"] = make_data_matrix(m -> get_syllable_distribution(m, 4))

# Construct low rank data
factors = JLD.load(joinpath(@__DIR__, "results/factorize_reduced.jld"))["results"]
k_range = 5:5:30
for ((d, a), Ws) in factors
    (a == "matrix") && continue  # Skip matrices, only use tensors
    for k in k_range
        Xs["factor_$(d)_$(k)"] = Ws[k][1]
    end
end


# Fit
results = Dict()

for id in sort(collect(keys(Xs)))
    X = Xs[id]
    println("\nFitting $(id)...")
    @time results[id] = score_and_save("regression_$(id).jld", X, y)
end
