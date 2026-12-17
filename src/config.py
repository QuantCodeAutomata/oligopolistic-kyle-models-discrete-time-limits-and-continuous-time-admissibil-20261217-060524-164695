"""Experiment parameters for the oligopolistic Kyle model replication.

Every variable is a module-level constant with its meaning, unit and source.
The paper gives no numerical values for the illustration parameters (M, sigma_v,
sigma_u, N grids, Monte-Carlo sizes); those are marked "not specified in the paper".
"""

# ---------------------------------------------------------------- common model parameters
SIGMA_V = 1.0  # std of the terminal asset value v_tilde ~ N(0, sigma_v^2); not specified in the paper
SIGMA_U = 1.0  # volatility of the noise-trader order flow u over [0, 1]; not specified in the paper
M_BASE = 5  # number of market makers used in single-M illustrations (M >= 3); not specified in the paper
SEED = 20261217  # master seed of all random draws; not specified in the paper
RESULTS_DIR = "results"  # output directory for aggregate tables and static figures

# ---------------------------------------------------------------- exp_1 / exp_2: discrete-time equilibrium
EXP12_N_GRID = [10, 50, 100, 500]  # numbers of trading periods N; not specified in the paper
EXP12_M = 5  # number of market makers; not specified in the paper
EXP12_N_PATHS_PAPER = 20000  # Monte-Carlo paths for profit estimates (full configuration); not specified in the paper
EXP12_N_PATHS_RUN = 20000  # Monte-Carlo paths executed; equals the full configuration
EXP12_BATCH = 5000  # paths simulated at a time (memory chunking only)
EXP12_DIRECT_ROOT_N = 10  # N for which the coupled direct system is also solved by a root finder (uniqueness check)

# ---------------------------------------------------------------- exp_3 / exp_4: coefficient convergence rates
EXP34_K_MIN = 2  # smallest exponent k of the grid N = 2^k; not specified in the paper
EXP34_K_MAX = 18  # largest exponent k of the grid N = 2^k; not specified in the paper
EXP34_M_LIST = [3, 5, 10, 50]  # market-maker counts for the uniformity check in M; not specified in the paper
EXP34_C_LIST = [0.9, 0.99]  # cutoffs c of the interval [0, c]; c = 0.9 main case, c = 0.99 stress case
EXP34_RATE_N_MIN = 64  # smallest N used in the log-log rate regressions (asymptotic regime); not specified in the paper

# ---------------------------------------------------------------- exp_5 / exp_6: continuous-time equilibria
EXP56_M = 5  # number of market makers; not specified in the paper
EXP56_K_PAPER = 100000  # grid steps on [0, 1] (full configuration); not specified in the paper
EXP56_K_RUN = 100000  # grid steps on [0, 1] executed; equals the full configuration
EXP56_N_PATHS_PAPER = 20000  # Monte-Carlo paths (full configuration); not specified in the paper
EXP56_N_PATHS_RUN = 20000  # Monte-Carlo paths executed
EXP56_BATCH = 250  # paths simulated at a time (memory chunking only)
EXP56_K_CONVERGENCE = [100, 1000, 10000]  # grid sizes for the discretisation-convergence check of the profits

# ---------------------------------------------------------------- exp_7: process-level convergence
EXP7_N_GRID = [50, 100, 200, 500, 1000, 2000]  # numbers of trading periods N; not specified in the paper
EXP7_M_LIST = [3, 5, 10]  # market-maker counts; not specified in the paper
EXP7_SUBSTEPS = 100  # fine-grid sub-intervals per discrete period (fine grid has 100 * max N steps); not specified in the paper
EXP7_N_PATHS_PAPER = 1000  # Monte-Carlo paths (full configuration); not specified in the paper
EXP7_N_PATHS_RUN = 1000  # Monte-Carlo paths executed
EXP7_BATCH = 20  # paths simulated at a time (memory chunking only)

# ---------------------------------------------------------------- exp_8: economic properties
EXP8_N_GRID = [10, 50, 100, 500, 1000]  # numbers of trading periods N; not specified in the paper
EXP8_M_LIST = [3, 5, 10, 20, 50]  # market-maker counts; not specified in the paper
EXP8_M_MC = [3, 5, 10]  # subset of M for which price autocorrelation is also estimated by Monte Carlo
EXP8_N_PATHS_PAPER = 50000  # Monte-Carlo paths for the autocorrelation estimates (full configuration)
EXP8_N_PATHS_RUN = 50000  # Monte-Carlo paths executed
EXP8_BATCH = 5000  # paths simulated at a time (memory chunking only)
EXP8_N_DECOMP = 100  # N used in the price-impact decomposition check; not specified in the paper
EXP8_N_PATHS_DECOMP = 2000  # paths for the price-impact decomposition check; not specified in the paper
EXP8_N_PATHS_PROFIT = 20000  # Monte-Carlo paths for the profit estimates; not specified in the paper
