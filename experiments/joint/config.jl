
CONFIG_BASE = (
    seed = 0,
    name = "joint_bd",
    id = "4",

    # Both datasets
    hidden_pc = 0.2,

    # Behavioral data
    num_epoch = 12,
    num_position = 10,
    center_behavior = true,

    # Neural data
    log_neural = true,
    center_neural = true,
    standardize_neural = false,

    # Model
    K = 25,
    constr = (NonNeg(), nothing, nothing, NonNeg(), NonNeg()),
    λ1 = (1f5, 0, 5f1, 0, 0),
    λ2 = (0, 1f2, 0, 0, 0),
    wf = 1f2,
    wb = 1f-2,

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

_behavior_params [
    (λ1, seed)
    for λ1 in 10 .^ (-5.0 : 1.0 : 5.0),
    for seed in 1:3
]

CONFIG_BEHAVIOR = [make_config(
    name = "behavior_$(ind)",
    id = "6",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, λ, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wf = 0,
    num_iters = 20,
    seed = seed,
) for (ind, (λ, seed)) in enumerate(_behavior_params)]