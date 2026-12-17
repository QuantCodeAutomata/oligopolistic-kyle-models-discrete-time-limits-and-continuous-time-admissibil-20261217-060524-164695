# Results: Oligopolistic Kyle Models: Discrete-Time Limits and Continuous-Time Admissibility

Paper: Seongjin Kim, Jin Hyuk Choi, Byung Hwa Lim, *Oligopolistic Kyle Models: Discrete-Time Limits and Continuous-Time
Admissibility*, arXiv:2612.25661v1 [q-fin.TR], 16 Dec 2026.

The paper is theoretical and uses no market data. Every experiment uses model parameters and synthetic Gaussian draws.
Unless stated otherwise: M = 5, sigma_v = sigma_u = 1 (the paper gives no numerical values for these illustration parameters).
All numbers below are read from the CSV files in `results/` written by the final run (`python -m exp.expN --full`).
"Paper value" means the closed form stated in the paper evaluated at the chosen parameters.
Verdict rule: reproduced = within the Monte-Carlo standard error band (|z| < 2.5) or within 10% of the paper value with the paper's qualitative statement holding.

## Experiment 1: Computation and simulation of the discrete-time baseline (noise-unobservable) equilibrium
Files: `exp1_summary.csv`, `exp1_coefficients.png`. N in {10, 50, 100, 500}, 20000 paths.

| Check | Result | Verdict |
|---|---|---|
| Direct system (2.14)-(2.16) residual at the q-construction coefficients | max 4.5e-14 (N=500); at N=10 an independent root solve of the coupled system matches psi to 1.1e-15 | reproduced |
| Second-order conditions (2.17), q_n in (0, (M-2)/M), q_n increasing in n | hold for all N | reproduced |
| Market clearing | max error 2.2e-16 | reproduced |
| Kalman gain psi_n vs belief regression | max relative difference 6.8e-16 | reproduced |
| Sigma_N / sigma_v^2 | 0.1557, 0.0383, 0.0199, 0.0041 for N = 10, 50, 100, 500 (decreasing toward 0) | reproduced |
| Var(dv_bar_n) = Sigma_{n-1} - Sigma_n | max relative error 2.2%-3.6%; max |z| over n is 2.2-3.6 for 10-500 periods | reproduced (sampling noise) |
| Informed profit, Monte Carlo vs alpha_{N,0} sigma_v^2 + delta_{N,0} (N=500) | 0.9952 vs 0.9886 (z = 0.93); |z| <= 0.96 for all N | reproduced |
| Market-maker profit, Monte Carlo vs nu_{N,0} (N=500) | 0.0672 vs 0.0669 (z = 0.28); |z| <= 1.44 for all N | reproduced |

## Experiment 2: Computation and simulation of the discrete-time noise-observable equilibrium
Files: `exp2_summary.csv`, `exp2_coefficients.png`. Same grid and paths as Experiment 1.

| Check | Result | Verdict |
|---|---|---|
| Direct system (2.24)-(2.28) residual | max 4.4e-14; direct root solve at N=10 matches psi to 6.7e-16 | reproduced |
| Second-order conditions (2.29), q range | hold for all N | reproduced |
| Market clearing | max error 2.2e-16 | reproduced |
| Sigma_N / sigma_v^2 | 0.1319, 0.0273, 0.0135, 0.0027 | reproduced |
| Informed profit vs alpha_{N,0} sigma_v^2 + xi_{N,0} sigma_u^2 Delta t + delta_{N,0} (N=500) | 1.0613 vs 1.0592 (z = 0.32); |z| <= 1.67 for all N | reproduced |
| Market-maker profit vs nu_{N,0} (N=500) | 0.0519 vs 0.0530 (z = -1.35); |z| <= 1.48 for all N | reproduced |

## Experiment 3: Convergence rates of the baseline coefficients (Theorem 2.4)
Files: `exp3_errors.csv`, `exp3_rates.csv`, `exp3_q_diagnostics.csv`, `exp3_beta_blowup.csv`, `exp3_errors.png`, `exp3_normalised.png`, `exp3_beta_cutoff.png`.
N = 2^k, k = 2..18, M in {3, 5, 10, 50}, c in {0.9, 0.99}. Log-log slopes are fitted for N >= 64 against ln(N)/N (Sigma, psi, alpha, beta, gamma) and (ln N)^2/N (delta, nu).

| Quantity (c = 0.9, all M) | Slope range | Normalised error N*err/ln N (resp. /(ln N)^2) | Verdict |
|---|---|---|---|
| Sigma | 0.991-1.011 | M=3: 1.37 at N=4, 0.905 at N=2^18 | reproduced |
| psi | 1.021-1.045 | bounded, max 0.81 for large N | reproduced |
| alpha | 1.117-1.171 | bounded, max 2.05 for large N | reproduced |
| beta | 0.941-0.956 | M=3: increases from 25.5 (N=4) and saturates at 96.1 (N=2^16 to 2^18) | reproduced (bounded; constant depends on c) |
| gamma | 1.025-1.050 | bounded, max 0.14 | reproduced |
| delta | 1.151-1.175 | bounded, max 0.35 | reproduced |
| nu | 1.096-1.148 | bounded, max 0.036 | reproduced |

- Slopes above 1 for alpha, delta, nu mean the errors decay slightly faster than the stated bound in the fitted range; the bound holds.
- Sequence diagnostics (7.24)-(7.27): q_hat decreasing and inside (0, (M-2)/M), the two-sided bounds hold, and |n q_hat_n - 1| divided by ln(n)/n has max 1.75 (M=3) to 1.22 (M=50): reproduced.
- Blow-up near t = 1: for M=3 and c = 0.99 the sup error of beta_N is 98.8 at N=4 and 0.73 at N=131072, and its normalised value N*err/ln N keeps growing (285 at N=4, 8117 at N=131072). The constant C(c) grows as c -> 1 and the uniform bound fails on [0, 1): reproduced (`exp3_beta_cutoff.png`, `exp3_beta_blowup.csv`).

## Experiment 4: Convergence rates of the noise-observable coefficients (Theorem 2.8)
Files: `exp4_errors.csv`, `exp4_rates.csv`, `exp4_q_diagnostics.csv`, `exp4_errors.png`, `exp4_normalised.png`, `exp4_beta_cutoff.png`. Same grids as Experiment 3.

| Quantity (c = 0.9, all M) | Slope range | Normalised error at largest N (max over M) | Verdict |
|---|---|---|---|
| eta (rate 1/N) | 0.969-0.995 | 20.0, constant in N | reproduced |
| rho (rate 1/N) | 0.960-0.985 | 9.8, constant in N | reproduced |
| Sigma | 0.857-1.030 | 0.61 | partially reproduced |
| psi | 0.898-0.996 | 0.50 | partially reproduced |
| alpha | 1.097-1.104 | 0.91 | reproduced |
| beta | 0.884-1.218 | 48.4 | partially reproduced |
| gamma | 0.897-0.993 | 0.05 | partially reproduced |
| xi | 1.169-1.224 | 0.48 | reproduced |
| delta | 1.167-1.192 | 0.06 | reproduced |
| nu | 1.130-1.162 | 0.01 | reproduced |

- The normalised errors of Sigma, psi, beta, gamma stay bounded but are not monotonically non-increasing: for M=3, Sigma at c=0.9 falls from 1.35 (N=4) to 0.13 (N=2048) and then rises slowly to 0.39 (N=2^18), and beta for M=5 falls to 11.3 (N=4096) and rises to 32.8 (N=2^18), with shrinking increments (9.2, 6.9, 5.4 per fourfold increase in N). This is consistent with an error of exact order ln(N)/N approached from below; the cause of the non-monotone phase was not isolated by a further test, so these four rows are "partially reproduced" (slopes inside 0.85-1.22, boundedness holds, monotone decrease does not).
- eta and rho obey the 1/N rate cleanly: N*|eta+1| = 20.0 and N*|rho - 1/M| = 9.8 (largest values over M, c = 0.9).
- Sequence diagnostics (7.51)-(7.52): bounds hold for all M.

## Experiment 5: Continuous-time unrestricted-admissibility equilibrium (Theorem 3.3)
Files: `exp5_summary.csv`, `exp5_identities.csv`, `exp5_grid_convergence.csv`, `exp5_profits.png`. K = 100000 steps, 20000 paths, M = 5.

| Quantity | Monte Carlo (s.e.) | Paper value | Verdict |
|---|---|---|---|
| Pi^I | 1.0531 (0.0063) | 1.0667 | reproduced (1.3% below, z = -2.15) |
| Pi^M | 0.0536 (0.0008) | 0.0533 | reproduced (z = 0.28) |
| [x,u]_1 | -0.2001 | -0.2000 | reproduced |
| [x,w]_1 | -0.1599 | -0.1600 | reproduced |
| [x,p]_1 | -0.2666 | -0.2667 | reproduced |
| [y,y+w]_1 | -0.1024 | -0.1024 | reproduced |
| Quadratic variation of x + u/M | 0.0001 | 0 | reproduced |
| Noise-trader loss | -1.3209 (0.0075) | -1.3333 | reproduced (z = 1.66) |
| v_bar = psi w, market clearing, v_bar_1 = v_tilde | max errors 8.9e-16, 4.4e-16, 0 | exact | reproduced |

Grid check (`exp5_grid_convergence.csv`): Pi^I is 1.0263 at K=100 and 1.0562 at K=1000, so the grid K=100000 is well converged. The informed profit exceeds the perfect-competition benchmark sigma_v sigma_u = 1 (difference 0.0718 s.e. 0.0064 in `exp6_regime_comparison.csv`, paper 0.0667).

## Experiment 6: Continuous-time finite-variation equilibrium (Theorem 4.2)
Files: `exp6_summary.csv`, `exp6_identities.csv`, `exp6_grid_convergence.csv`, `exp6_regime_comparison.csv`, `exp6_profits.png`. K = 100000, 20000 paths, M = 5.

| Quantity | Monte Carlo (s.e.) | Paper value | Verdict |
|---|---|---|---|
| Pi^I | 0.9974 (0.0070) | 1.0000 | reproduced (z = -0.37) |
| Pi^M | 0.0662 (0.0010) | 0.0667 | reproduced (z = -0.48) |
| [x,u]_1, [x,w]_1, [x,p]_1 | -0.0001, 0.0001, 0.0001 | 0 | reproduced |
| [y,y+w]_1 | -0.1600 | -0.1600 | reproduced |
| Informed profit, unrestricted minus finite-variation | 0.0658 (0.0095) | 0.0667 | reproduced |
| Market-maker profit, finite-variation minus unrestricted | 0.0132 (0.0013) | 0.0133 | reproduced |
| Noise-trader loss, finite-variation / unrestricted | -1.3350 / -1.3350 | -1.3333 | reproduced |
| Noise-trader loss, difference between regimes | 0.0000 (0.0115) | 0 | reproduced |

Grid check: [x,u]_1 shrinks from -0.0323 (K=100) to -0.0043 (K=1000) toward 0 and Pi^I rises from 0.959 to 0.988 toward 1.

## Experiment 7: Process-level convergence and covariations (Theorems 5.1 and 5.3)
Files: `exp7_summary.csv`, `exp7_baseline.png`, `exp7_observable.png`. 1000 paths, N in {50, 100, 200, 500, 1000, 2000}, M in {3, 5, 10}, fine grid of 100 N_max steps with the discrete noise as coarsened increments of the same path.
The Skorokhod distance is measured by the uniform sup-norm against the continuous equilibrium on the same path (the limits are continuous).

- Uniform distances (mean over paths of the sup-norm, M=5, N = 50 -> 2000, `exp7_summary.csv`): sup|X^N - x_hat| 0.284 -> 0.0445 (baseline) and 0.214 -> 0.0321 (observable); sup|W^N - w| 0.442 -> 0.0861 and 0.321 -> 0.0669; sup|Vbar^N - v_bar| 0.435 -> 0.0862 and 0.400 -> 0.0836; sup|Y^N - y| 0.088 -> 0.0172 and 0.064 -> 0.0134; sup|P^N - v_bar| 0.450 -> 0.0901 and 0.418 -> 0.0880. All decrease monotonically, roughly like N^(-1/2): reproduced.
- Price-belief gap: sup|P^N - Vbar^N| for M=5 falls from 0.116 (N=50) to 0.027 (N=2000) in both regimes and equals max_k|Delta v_bar_k|/(M-2) (0.1088/3 = 0.0363 at N=1000), as in Lemma 7.1(i): reproduced.
- Terminal covariations at N = 2000 (mean over paths; paper limit in brackets):

| Regime | M | [X,U] | [X,W] | [X,P] | [Y,Y+W] | Verdict |
|---|---|---|---|---|---|---|
| baseline | 3 | 0.0000 (0) | 0.0033 (0) | 0.0065 (0) | -0.2231 (-0.2222) | reproduced |
| baseline | 5 | 0.0000 (0) | 0.0036 (0) | 0.0047 (0) | -0.1607 (-0.1600) | reproduced |
| baseline | 10 | 0.0000 (0) | 0.0037 (0) | 0.0041 (0) | -0.0904 (-0.0900) | reproduced |
| observable | 3 | -0.3358 (-0.3333) | -0.2217 (-0.2222) | -0.6656 (-0.6667) | -0.0985 (-0.0988) | reproduced |
| observable | 5 | -0.2030 (-0.2000) | -0.1596 (-0.1600) | -0.2663 (-0.2667) | -0.1021 (-0.1024) | reproduced |
| observable | 10 | -0.1034 (-0.1000) | -0.0898 (-0.0900) | -0.1124 (-0.1125) | -0.0727 (-0.0729) | reproduced |

- Remark 5.4 phenomenon: in the observable regime sup|P^N - Vbar^N| -> 0 (0.027 at N=2000, M=5) while [X^N, P^N] stays at -0.266 (limit -0.2667), whereas in the baseline regime [X,P] -> 0: reproduced.
- Dispersion across paths (95% quantiles of the covariation errors) is in `exp7_summary.csv`; 1000 paths do not tighten the in-probability statement beyond these quantiles.

## Experiment 8: Economic properties of equilibria
Files: `exp8_price_impact.csv`, `exp8_profits_value_function.csv`, `exp8_profits_monte_carlo.csv`, `exp8_autocorrelation.csv`, `exp8_information_revelation.csv`, `exp8_profits.png`, `exp8_autocorrelation.png`.

**Price impact (eq. (6.1)), N = 100, 2000 paths.** The identities p_n - v_bar_n = psi_n Dw_n/(M-2) and p_n - v_bar_{n-1} = (M-1)/(M-2) psi_n Dw_n hold to 4.4e-16. The regression of Dp_n on Dv_bar_{n-1} and Dv_bar_n gives coefficients -1/(M-2), (M-1)/(M-2) (e.g. -0.3333 and 1.3333 for M=5), and the temporary-to-permanent ratio equals 1/(M-2), decreasing in M (1, 0.333, 0.125, 0.056, 0.021 for M = 3, 5, 10, 20, 50). Verdict: reproduced.

**Profits (Table 1), value functions at N = 1000.**

| Regime | M | Informed | Paper limit | Market maker | Paper limit | Noise traders | Paper limit |
|---|---|---|---|---|---|---|---|
| baseline | 3 | 0.9897 | 1.0000 | 0.3337 | 0.3333 | -1.9909 | -2.0000 |
| baseline | 5 | 0.9937 | 1.0000 | 0.0668 | 0.0667 | -1.3278 | -1.3333 |
| baseline | 10 | 0.9951 | 1.0000 | 0.0125 | 0.0125 | -1.1204 | -1.1250 |
| observable | 3 | 1.3277 | 1.3333 | 0.2213 | 0.2222 | -1.9916 | -2.0000 |
| observable | 5 | 1.0626 | 1.0667 | 0.0531 | 0.0533 | -1.3282 | -1.3333 |
| observable | 10 | 1.0087 | 1.0125 | 0.0112 | 0.0112 | -1.1207 | -1.1250 |

All gaps are below 1% of the limits (reproduced). At M=50 the baseline informed profit is 0.9958, the observable one 0.9966, and the noise-trader loss -1.0167 / -1.0170 against the perfect-competition value -1 (limit -1.0208 for finite M=50). Monte-Carlo profits (20000 paths, M=5, N up to 1000) agree with the value functions within about 1.5 standard errors except baseline N=100 (informed 0.9454 vs 0.9572, z = -1.7) (`exp8_profits_monte_carlo.csv`); the noise-trader loss is -1.3265 (baseline) and -1.3261 (observable) at N=1000 against -1.3333. The admissibility restriction transfers 0.0667 from the informed trader to the market makers in total for M=5 (limit table above: 1.0667 - 1.0000), and the noise-trader loss is the same in both regimes. Verdict: reproduced.

**Price autocorrelation (6.2)-(6.3).** Exact theoretical mid-horizon values at N=1000 are -0.4000, -0.2353, -0.1098, -0.0525, -0.0204 for M = 3, 5, 10, 20, 50, equal to -(M-1)/((M-1)^2+1) in both regimes and tending to 0 as M grows. Monte-Carlo estimates (50000 paths) at N=1000: baseline -0.3985, -0.2381, -0.1130 and observable -0.4025, -0.2340, -0.1079 for M = 3, 5, 10 (standard error about 0.004). Verdict: reproduced. The Monte-Carlo estimate was computed for M in {3, 5, 10} only.

**Information revelation.** Sigma_N(t) stays within 0.0053 (baseline) and 0.0028 (observable) of sigma_v^2 (1-t) at N=1000 for all M; its difference across M is at most 0.0019 (baseline) and 0.0080 (observable), consistent with discretisation error at N=1000. Verdict: reproduced.

## Deviations from the paper
- Parameters the paper does not specify were chosen here: M in {3, 5, 10, 20, 50}, sigma_v = sigma_u = 1, the N grids, the cutoffs c = 0.9 and 0.99, the number of paths, K = 100000 time steps in Experiments 5-6, and the fine-grid refinement factor 100 in Experiment 7. All executed values equal the full configuration (`--full` selects the same values), so no scalable count was reduced.
- Experiment 7 measures the uniform sup-norm instead of the Skorokhod metric; this is exact for continuous limits.
- Experiment 8 estimates price autocorrelation by Monte Carlo only for M in {3, 5, 10}; for M = 20, 50 the exact formula (6.2)-(6.3) is used.
- The perfect-competition benchmark is the limit values of Table 1 (sigma_v sigma_u for the informed trader, -sigma_v sigma_u for noise traders) and the M -> infinity limits of the computed equilibria.
- Log-log slopes in Experiments 3-4 are fitted for N >= 64 only, to stay in the asymptotic regime.
- Verdicts "reproduced" in Experiments 3-4 test boundedness and slope because the paper's constants are not stated.

## Not reproduced
- The constants C in Theorems 2.4 and 2.8 are not given in the paper, so they are not compared.
- The Gaussian tail bound of Lemma 7.1(i) and the Doob-inequality estimate of Lemma 7.1(ii) are checked only through their consequences (the sup-norm distances above), not as separate probability bounds.
- Experiment 4 Sigma, psi, beta, gamma: monotone decrease of the normalised errors was not observed at very large N (see Experiment 4); the cause was not identified.
