from enum import StrEnum


O_epsilon = 1e-7
EQUI_DEPTH_0_epsilon = 1e-7
INFINITE_FLOW_RATE = 1e9
EXPONENTIAL_DECAY = 0
EXPONENTIAL_DECAY_LEN = 1
EXPONENTIAL_LEN = 1
RANDOM = 2
UNIFORM = 3

# class ApproximateWaterfillingSolvers(StrEnum):
#     APPROX = "approx"
#     APPROX_BET = "heuristic"
#     APPROX_MCF = "approx_bet_mcf"
#     APPROX_BET_MCF = "Equi-depth binner"
#     APPROX_BET_MCF_BIASED = "Equi-depth binner biased"


class MMFSolvers(StrEnum):
    SWAN = "SWAN"
    DANNA = "Danna"
    NEW_APPROX = "Geometric Binner"
    ONE_WATERFILLING = "1-waterfilling"
    APPROX = "approx"
    APPROX_BET = "heuristic"
    APPROX_MCF = "approx_bet_mcf"
    APPROX_BET_MCF = "Equi-depth binner"
    APPROX_BET_MCF_BIASED = "Equi-depth binner biased"


GUROBI_VERBOSITY = 0
"Verbose "
GUROBI_METHOD = 2
"Default to Barrier solver"
# NOTE: This was changed from original submission. It used to be
#       set to `3`, but I was not able to find any case where it
#       was truely necessary.
GUROBI_NUMERIC_FOCUS = 1
"Default to being somewhat careful"
GUROBI_FEASIBILITY_TOL = 1e-9
"Tight feasibility requirements"
GUROBI_CROSSOVER_BASIS = -1
"Prefer automatic choice. `1` can take very long ..."

approach_to_valid_for_run_time = {
    MMFSolvers.ONE_WATERFILLING: [
        # "model",
        ("computation", False),
        # "extract_rate",
    ],
    MMFSolvers.APPROX: [
        # "model",
        ("computation", False),
        # "extract_rate",
    ],
    MMFSolvers.DANNA: [
        # "model",
        ("feasibility_total", False),
        # "feasibility_solver",
        ("mcf_total", False),
        # "mcf_solver",
        # 'extract_rate',
    ],
    MMFSolvers.SWAN: [
        # 'model',
        ('mcf_total', False),
        # 'mcf_solver',
        # 'freeze_time'
    ],
    MMFSolvers.NEW_APPROX: [
        # 'model',
        # 'extract_rate',
        ('mcf_solver', False),
    ],
    MMFSolvers.APPROX_BET: [
        # "model",
        ("computation", False),
        # "extract_rate",
    ],
    MMFSolvers.APPROX_BET_MCF: [
        # "model_approx_bet_p_mcf",
        # "extract_rate_approx_bet_p_mcf",
        # "model",
        ("computation", False),
        # "extract_rate",
        # "model_equi_depth",
        ("solver_time_equi_depth", True),
        # "extract_rate_equi_depth",
    ]
}
TOPOLOGY_TO_APPROX_BET_MCF_PARAMS = {
    'Uninett2010.graphml': (4, 1e-2, 1e-2, 1, 1000, 1, 10, 0.9),
    'Cogentco.graphml': (15, 1e-2, 1e-2, 1, 1000, 1, 10, 0.9),
    'GtsCe.graphml': (12, 1e-2, 1e-2, 1, 1000, 1, 10, 0.9),
    'UsCarrier.graphml': (7, 1e-2, 1e-2, 1, 1000, 1, 20, 1.0),
    'Colt.graphml': (10, 1e-2, 1e-2, 1, 1000, 1, 10, 0.9),
    'TataNld.graphml': (15, 1e-2, 1e-2, 1, 1000, 1, 20, 1.0),
    # 'Kdl.graphml',
}
POP_TM_TYPE_TO_CLIENT_SPLIT_FRACTION = {
    'uniform': 0,
    'bimodal': 0,
    'gravity': 0,
    'poisson-high-inter': 0,
    'poisson-high-intra': 0.75,
}
