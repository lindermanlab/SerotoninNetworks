CONFIG_BASE = (
    seed = 0,
    name = "joint_bd",
    id = "4",

    # Both datasets
    hidden_pc = 0.2,

    # Behavioral data
    num_epoch = 12,
    num_position = 10,
    # turn off**
    center_behavior = true,

    # Neural data
    log_neural = true,
    center_neural = true,
    standardize_neural = false,
    flatten = false,

    # Model
    K = 25,
    constr = (NonNeg(), nothing, nothing, NonNeg(), NonNeg()),
    λ1 = (1f5, 0, 5f1, 0, 0),
    λ2 = (0, 1f2, 0, 0, 0),
    wf = 1f2,
    wb = 1f-2,
    wa = 0,

    # Algorithm
    opt = RMSProp(1f-1),
    num_iters = 200
)

function make_config(; cfg...)
    f = k -> (k in keys(cfg)) ? cfg[k] : getfield(CONFIG_BASE, k)
    return NamedTuple(k => f(k) for k in keys(CONFIG_BASE))
end

CONFIG_LINEAR = make_config(
    name = "joint_linear",
    id = "5",
    log_neural = false,
)

CONFIG_BRAIN_SPARSE = make_config(
    name = "joint_brain_sparse",
    id = "6",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, 10f0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
)

CONFIG_BRAIN_SPARSE_SIMPLEX = make_config(
    name = "joint_brain_sparse_simplex",
    id = "7",
    constr = (nothing, ColumnSimplex(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0f0, 0, 0),
    λ2 = (0f0, 0, 0, 0, 0),
)

CONFIG_OPT_BEHAVIOR = make_config(
    flatten = true,
    name = "best_low_k",
    id = "10",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, 10000, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wf = 0,
    num_iters =  300,
    opt = ADAM(1f-1),
)

CONFIG_OPT_2 = make_config(
    flatten = true,
    name = "best_low_k_2",
    id = "10",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, 10000, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wf = 0,
    K = 30,
    num_iters =  50,
    opt = ADAM(1f-1),
)

CONFIG_OPT_3 = make_config(
    flatten = true,
    name = "best_low_k_3",
    id = "10",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, 10000, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wf = 0,
    K = 120,
    num_iters =  50,
    opt = ADAM(1f-1),
)

# Set the behavior params, this includes, k, λ, and the seed.
_behavior_params = [
    (λ1, seed, k)
    for λ1 in 10 .^ (1:1:1)
    for seed in 1:3
    for k in vcat(1:2:19, 20:10:300)
]
# This is an array of parameters, with the goal to find optimzed λ values.
CONFIG_BEHAVIOR = [ make_config(
    name = "behavior_run_$(ind)",
    id = "6",
    # change to non neg
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    # Dynamically change L1
    λ1 = (0, 10f0, 10000, 0, 0),
    λ2 = (1f2,0, 0, 0, 0),
    # set wf to zero to run only on the behaviors
    wf = 0,
    num_iters = 300,
    seed = seed,
    K = k,
    opt = ADAM(1f-1),
    flatten = true,

) for (ind, (λ, seed, k)) in enumerate(_behavior_params)]

CONFIG_TEST = make_config(
    flatten = true,
    name = "test",
    id = "10",
   constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 10f0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wb = 0,
    K = 10,
    num_iters =  3,
    opt = ADAM(1f-1),
)

CONFIG_OPT_CFOS_10 = make_config(
    flatten = true,
    name = "best_cfos_k_10",
    id = "10",
   constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 10f0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wb = 0,
    K = 10,
    num_iters =  250,
    opt = ADAM(1f-1),
)

CONFIG_OPT_CFOS_30 = make_config(
    flatten = true,
    name = "best_cfos_k_30",
    id = "30",
   constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 10f0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wb = 0,
    K = 30,
    num_iters =  250,
    opt = ADAM(1f-1),
)

# Set the behavior params, this includes, k, λ, and the seed.
_cofs_params = [
    (λ1, seed, k)
    for λ1 in 10 .^ (1:1)
    for seed in 1:1
    for k in vcat(1:1:30)
]

# This is an array of parameters, with the goal to find optimzed λ values.
CONFIG_CFOS = [ make_config(
    name = "cofs_run_$(ind)",
    id = "20",
    # change to non neg
    constr = (NonNeg(), nothing, nothing, NonNeg(), NonNeg()),
    # Dynamically change L1
    λ1 = (0, λ , 10f0, 0, 0),
    λ2 = (1f2,0, 0, 0, 0),
    # set wb to zero to run only on the cfos
    wb = 0,
    num_iters = 50,
    K = k,
    opt = ADAM(1f-1),

) for (ind, (λ, seed, k)) in enumerate(_cofs_params)]


# This is an array of parameters, with the goal to find optimzed λ values.
CONFIG_CFOS_NON_NEG = [ make_config(
    name = "cofs_run_$(ind)",
    id = "20",
    # change to non neg
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    # Dynamically change L1
    λ1 = (0, λ , 10f0, 0, 0),
    λ2 = (1f2,0, 0, 0, 0),
    # set wb to zero to run only on the cfos
    wb = 0,
    num_iters = 50,
    K = k,
    opt = ADAM(1f-1),

) for (ind, (λ, seed, k)) in enumerate(_cofs_params)]

#configuration for AllenFactorization
CONFIG_ALLEN = make_config(
    flatten = true,
    name = "allen",
    id = "10",
   constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 10f0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wb = 0,
    wa = 1f2, #how much weight to put on the allen factorization
    K = 10,
    num_iters = 50,
    # num_iters =  250,
    opt = ADAM(1f-1),
)