CONFIG_BASE = (
    seed = 0,
    name = "joint_bd",
    history_name = "history",
    id = "4",

    # Both datasets
    hidden_pc = 0.2,

    # Behavioral data
    num_epoch = 12,
    num_position = 10,
    # turn off**
    center_behavior = true,

    # Neural data
    batch_norm = true,
    log_neural = true,
    center_neural = true,
    standardize_neural = false,
    flatten = true,

    # Model
    K = 25,
    constr = (NonNeg(), nothing, nothing, NonNeg(), NonNeg()),
    λ1 = (1f5, 0, 5f1, 0, 0),
    λ2 = (0, 1f2, 0, 0, 0),
    wf = 1f2,
    wb = 1f-2,
    wa = 0,
    wc = 0,

    # Algorithm
    opt = RMSProp(1f-1),
    num_iters = 200
)

function make_config(; cfg...)
    f = k -> (k in keys(cfg)) ? cfg[k] : getfield(CONFIG_BASE, k)
    return NamedTuple(k => f(k) for k in keys(CONFIG_BASE))
end

# joint (Anthony)
CONFIG_LINEAR = make_config(
    name = "joint_linear",
    id = "5",
    log_neural = false,
)

# joint (Anthony)
CONFIG_BRAIN_SPARSE = make_config(
    name = "joint_brain_sparse",
    id = "6",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, 10f0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
)

# joint (Anthony)
CONFIG_BRAIN_SPARSE_SIMPLEX = make_config(
    name = "joint_brain_sparse_simplex",
    id = "7",
    constr = (nothing, ColumnSimplex(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0f0, 0, 0),
    λ2 = (0f0, 0, 0, 0, 0),
)

#= 
below is Tanner
=#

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


#=
this went into figure 2 (probably)
=#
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

_test_params = [
    (log, center, norm)
    for log in [true,false]
    for center in [true,false]
    for norm in [true,false]
]

CONFIG_TESTS = [make_config(
    name = "test_run_$(ind)",
    history_name = "history_tests",
    id = "10",
    #pre-processing
    batch_norm = false,
    log_neural = log,
    center_neural = center,
    standardize_neural = norm,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 10,
    num_iters = 150,
    opt = ADAM(1f-1),
) for (ind, (log, center, norm)) in enumerate(_test_params)]

CONFIG_TEST = make_config(
    name = "test_run",
    history_name = "history_test",
    id = "97",
    #pre-processing
    log_neural = true,
    center_neural = true,
    standardize_neural = false,
    #model
    constr = (nothing, NonNeg(), nothing, nothing, nothing),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 10,
    num_iters = 200,
    opt = ADAM(1f-1),
) 

CONFIG_NMF_CFOS_RAW = make_config(
    name = "nmf_cfos_raw",
    history_name = "history_nmf_cfos_raw",
    id = "10",
    #pre-processing
    batch_norm = false,
    log_neural = false,
    center_neural = false,
    standardize_neural = false,
    #model
    constr = (NonNeg(), NonNeg(), nothing, nothing, nothing),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 10,
    num_iters = 200,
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
_cfos_params = [
    (λ1, seed, k)
    for λ1 in 10.0 .^ (-3:1:4)
    for seed in 1:1
    for k in vcat(10:1:30)
]

# This is an array of parameters, with the goal to find optimzed λ values.
CONFIG_CFOS_NON_NEG = [ make_config(
    name = "cfos_only_k_$(k)_l1_$(λ)",
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    # Dynamically change L1
    λ1 = (0, λ , 0, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    # set wb to zero to run only on the cfos
    wb = 0,
    num_iters = 10,
    K = k,
    opt = ADAM(1f-1),

) for (ind, (λ, seed, k)) in enumerate(_cfos_params)]

# This is an array of parameters, with the goal to find optimzed λ values.
CONFIG_CFOS = [ make_config(
    name = "cfos_run_$(ind)",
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

) for (ind, (λ, seed, k)) in enumerate(_cfos_params)]

# goal of this sweep is to compare pre-processing
_pre_process_params = [
    (k, log, stand)
    for k in 10:10:30
    for log in [true,false]
    for stand in [true,false]
]

CONFIG_FOS_PROCESS = [make_config(
    name = "fos_process_k_$(k)_log_$(log)_stand_$(stand)",
    history_name = "history_fos_process",
    id = "97",
    #pre-processing
    log_neural = log,
    standardize_neural = stand,
    #model
    constr = (nothing, NonNeg(), nothing, nothing, nothing),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind, (k, log, stand)) in enumerate(_pre_process_params)]

# goal of this sweep is to give a coarse pass through h1
# and hopefully settle on a k to focus on for further passes
_coarse_H1_params = [
    (k, log, h1)
    for k in 10:5:20
    for log in [true,false]
    for h1 in 0:1000:1000
]

CONFIG_FOS_COARSE_H1 = [make_config(
    name = "fos_coarse_h1_k_$(k)_log_$(log)_h1_$(h1)",
    history_name = "history_fos_coarse_h1",
    #pre-processing
    log_neural = log,
    #model
    constr = (nothing, NonNeg(), nothing, nothing, nothing),
    λ1 = (0, h1, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind, (k, log, h1)) in enumerate(_coarse_H1_params)]

# goal of this sweep is to give a coarse pass through w1
# and to see what happens if we release the nonnegativity constraint
_coarse_W1_params = [
    (h1, w1, cnstr)
    for h1 in 10.0 .^ (0:2)
    for w1 in [0,100]
    for cnstr = [nothing, NonNeg()]
]

CONFIG_FOS_COARSE_W1 = [make_config(
    name = "fos_coarse_w1_$(w1)_h1_$(h1)",
    history_name = "history_fos_coarse_w1",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, cnstr, nothing, nothing, nothing),
    λ1 = (w1, h1, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind, (h1, w1, cnstr)) in enumerate(_coarse_W1_params)]

# goal of this sweep is to give a coarse pass through w1
# and to see what happens if we release the nonnegativity constraint
_take_2_coarse_W1_params = [
    (h1, w1, cnstr)
    for h1 in 100:200:500
    for w1 in [0,100]
    for cnstr = [nothing, NonNeg()]
]

CONFIG_FOS_COARSE_W1_TAKE_TWO = [make_config(
    name = "fos_take_two_coarse_w1_$(w1)_h1_$(h1)_cons_$(cnstr)",
    history_name = "history_fos_coarse_w1_take_two",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, cnstr, nothing, nothing, nothing),
    λ1 = (w1, h1, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind, (h1, w1, cnstr)) in enumerate(_take_2_coarse_W1_params)]

CONFIG_FOS_K_15_H1_1000 = make_config(
    name = "fos_k_15_h1_1000",
    history_name = "history_fos_k_15_h1_1000",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), nothing, nothing, nothing),
    λ1 = (0, 1000, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
)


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

CONFIG_OPT_BEHAV_CLEAN = make_config(
    name = "behav_opt_clean",
    constr = (nothing, nothing, NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 10f0, 10000, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    wf = 0,
    K = 30,
    num_iters =  50,
    opt = ADAM(1f-1),
)

CONFIG_OPT_FOS_CLEAN = make_config(
    name = "fos_opt_clean",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), nothing, nothing, nothing),
    λ1 = (100, 100, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
) 

CONFIG_OPT_JOINT_CLEAN = make_config(
    name = "joint_opt_clean",
    log_neural = false,
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (100, 100, 10000, 0, 0),
    λ2 = (1f2, 0, 0, 0, 0),
    K = 30,
    num_iters = 200,
    opt = ADAM(1f-1),
)

_joint_sweep_params = [
    (k, WB)
    for k in [15,30]
    for WB in vcat([0], 10. .^ (-2:1:2))
]
CONFIG_JOINT_SWEEP = [make_config(
    name = "joint_sweep_k_$(k)_wb_$(round(WB; digits=2))",
    history = "joint_sweep",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = WB,
    K = k,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind,(k, WB)) in enumerate(_joint_sweep_params)]

CONFIG_BEHAV_REDUC = make_config(
    name = "only_behav_k_15_wb_10",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wf = 0,
    wb = 10,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
)

CONFIG_BEHAV_REDUC_30 = [make_config(
    name = "only_behav_k_30_wb_10_iters_$(iter)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wf = 0,
    wb = 10,
    K = 30,
    num_iters = iter,
    opt = ADAM(1f-1),
) for iter in [50, 200]]

CONFIG_FOS_REDUC = make_config(
    name = "only_fos_k_15",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
)

_joint_sweep_take_two_params = [
    (k, WF, H1)
    for k in [15,20]
    for WF in [10,100]
    for H1 in [0, 100, 300]
]
CONFIG_JOINT_SWEEP_TAKE_TWO = [make_config(
    name = "joint_sweep_take_two_k_$(k)_wb_10_wf_$(WF)_h1_$(H1)",
    history = "joint_sweep_take_two",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, H1, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 10,
    wf = WF,
    K = k,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind,(k, WF, H1)) in enumerate(_joint_sweep_take_two_params)]


CONFIG_CHECK_REPLICATION = [make_config(
    name = "checking_replication_k_15_run_$(seed)",
    history = "checking_replication",
    #pre-processing
    log_neural = false,
    seed = seed,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 10,
    wf = 100,
    K = 15,
    num_iters = 200,
    opt = ADAM(1f-1),
) for seed in 1:2]

CONFIG_LARGE_K = make_config(
    name = "k_50",
    history = "k_50",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 10,
    wf = 100,
    K = 50,
    num_iters = 200,
    opt = ADAM(1f-1),
)

_joint_k_sweep_params = [
    (k)
    for k in 13:1:31
]
CONFIG_K_SWEEP = [make_config(
    name = "joint_k_sweep_k_$(k)",
    history_name = "joint_sweep_k",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 10,
    wf = 100,
    K = k,
    num_iters = 200,
    opt = ADAM(1f-1),
) for (ind,(k)) in enumerate(_joint_k_sweep_params)]

CONFIG_SEMI_SUP = make_config(
    name = "semi_sup_test",
    history_name = "semi_sup_test",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 10,
    wf = 100,
    wc = 10,
    K = 15,
    num_iters = 2,
    opt = ADAM(1f-1),
)

CONFIG_FOS_SIM = [make_config(
    name = "only_fos_k_15_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 15,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for seed in 1:5 ]

_fos_acc_v_stab_params = [
    (k, seed)
    for k in [5,10]
    for seed in 1:5]

CONFIG_FOS_ACC_v_STAB = [make_config(
    name = "only_fos_k_$(k)_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(k, seed)) in enumerate(_fos_acc_v_stab_params) ]

_fos_pcs_params = [
    (k, seed)
    for k in [6,7,8,9]
    for seed in 1:5]

CONFIG_FOS_PCS = [make_config(
    name = "only_fos_k_$(k)_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(k, seed)) in enumerate(_fos_pcs_params) ]

_fos_pcs_many_seeds_params = [
    (k, seed)
    for k in [6,7,15]
    for seed in 6:25]

CONFIG_FOS_PCS_MANY_SEEDS = [make_config(
    name = "only_fos_k_$(k)_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(k, seed)) in enumerate(_fos_pcs_many_seeds_params) ]

_fos_pcs_reg_params = [
    (h1, k, seed)
    for h1 in 10 .^ (1:2)
    for k in [6,7,15]
    for seed in 1:5]

CONFIG_FOS_PCS_REG = [make_config(
    name = "only_fos_k_$(k)_seed_$(seed)_h1_$(h1)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, h1, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(h1, k, seed)) in enumerate(_fos_pcs_reg_params) ]

CONFIG_FOS_K_6_H1_1000 = [make_config(
    name = "only_fos_k_6_seed_$(seed)_h1_1000",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 1000, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 6,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for seed in 1:5 ]

_fos_higher_h1 = [
    (h1, k, seed)
    for h1 in 100 * (2:4)
    for k in [6,15]
    for seed in 1:5]

CONFIG_FOS_HIGHER_H1 = [make_config(
    name = "only_fos_k_$(k)_seed_$(seed)_h1_$(h1)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, h1, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(h1, k, seed)) in enumerate(_fos_higher_h1) ]

_fos_sweep_1 = [
    (k, h1, h2, seed)
    for k in 5:6
    for h1 in 0:0
    for h2 in 0:0
    for seed in 1:5]

CONFIG_FOS_SWEEP_1 = [make_config(
    name = "fos_sweep_k_$(k)_h1_$(h1)_h2_$(h2)_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, h1, 0, 0, 0),
    λ2 = (0, h2, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(k, h1, h2, seed)) in enumerate(_fos_sweep_1) ]


_fos_sweep_2 = [
    (k, h1, h2, seed)
    for k in [5,6,13,15]
    for h1 in [0,10,200]
    for h2 in [0,10,200]
    for seed in 1:5]

CONFIG_FOS_SWEEP_2 = [make_config(
    name = "fos_sweep_k_$(k)_h1_$(h1)_h2_$(h2)_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, h1, 0, 0, 0),
    λ2 = (0, h2, 0, 0, 0),
    wb = 0,
    K = k,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(k, h1, h2, seed)) in enumerate(_fos_sweep_2) ]

_fos_k_6_100_seeds = [
    (seed)
    for seed in 26:100]

CONFIG_FOS_k_6_100_seeds = [make_config(
    name = "only_fos_k_6_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 6,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(seed)) in enumerate(_fos_k_6_100_seeds) ]

_fos_k_6_200_seeds = [
    (seed)
    for seed in 101:200]

CONFIG_FOS_k_6_200_seeds = [make_config(
    name = "only_fos_k_6_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 6,
    num_iters = 200,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(seed)) in enumerate(_fos_k_6_200_seeds) ]

_fos_k_6_10000_iters = [
    (seed)
    for seed in 1:2]

CONFIG_FOS_k_6_10000_iters = [make_config(
    name = "only_fos_k_6_10000_iters_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 6,
    num_iters = 10000,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(seed)) in enumerate(_fos_k_6_10000_iters) ]

_fos_k_6_10000_iters_10_seeds = [
    (seed)
    for seed in 3:10]

CONFIG_FOS_k_6_10000_iters_10_seeds = [make_config(
    name = "only_fos_k_6_10000_iters_seed_$(seed)",
    #pre-processing
    log_neural = false,
    #model
    constr = (nothing, NonNeg(), NonNeg(), NonNeg(), NonNeg()),
    λ1 = (0, 0, 0, 0, 0),
    λ2 = (0, 0, 0, 0, 0),
    wb = 0,
    K = 6,
    num_iters = 10000,
    seed = seed,
    opt = ADAM(1f-1),
) for (ind,(seed)) in enumerate(_fos_k_6_10000_iters_10_seeds) ]