# transportation_system_Econometric

Two-patch coupled dynamic traffic / air-pollution model with private (road) and
public (rail) transportation, implemented in Julia with DifferentialEquations.jl.
The model couples vehicle stocks (patches + congested corridors), people stocks
(patches, station queues, trains) and a 24-h Hopf-oscillator clock; emissions are
a post-processing observable, and scenarios are compared with daily totals,
operational metrics, a Cobb–Douglas welfare index and log–log regression
elasticities.

## Repository layout

```
├── src/
│   ├── model.jl        state layout, baseline parameters, transfer functions, fluxes, rhs!, solver
│   ├── utils.jl        numerics, pinv regressions, Cobb–Douglas features, diagnostics(sol, p), CSV/report export
│   └── plots.jl        shared style, panel helpers, five 2×2 composite figures (PNG + PDF)
├── scripts/
│   └── scenarios.jl    entry point: scenario definitions (vector of NamedTuples), run_scenario, main()
├── test/
│   └── reference_metrics_scipy.csv   independent SciPy re-implementation of the same metrics (regression check)
└── results/            generated artifacts (git-ignored)
```

Dependency chain: `src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl`.
Only the driver knows about scenarios and output paths; the library files take
`(results, scen; outdir)` explicitly.

## Run

```bash
julia scripts/scenarios.jl
```

The first run installs `DifferentialEquations`, `Plots` and `DelimitedFiles` if
they are missing (opt out with `TWOPATCH_NO_INSTALL=1`), then solves the four
scenarios (`baseline`, `transit`, `disruption`, `demandmgmt`) and writes to `results/`:

| artifact | content |
|---|---|
| `fig1_occupancy.{png,pdf}` | patch populations and corridor densities |
| `fig2_speed_emissions.{png,pdf}` | corridor speeds, road CO₂ rate, daily CO₂ by mode |
| `fig3_rail_performance.{png,pdf}` | rail demand / boarding / seat capacity / arrivals per scenario |
| `fig4_forcing_conservation.{png,pdf}` | diurnal forcing, mode shares, invariant drift |
| `fig5_welfare_elasticity.{png,pdf}` | Cobb–Douglas indifference map, U, MRS, pooled elasticity fit |
| `scenario_comparison.csv` | one row per scenario: daily totals, operational, welfare and elasticity metrics |
| `timeseries_stats.csv`, `elasticities.csv`, `timeseries_<scenario>.csv` | statistics, regressions, full series |
| `model_report.txt` | model properties, parameter overrides, metrics, conservation check |

Interactive use:

```julia
julia> include("scripts/scenarios.jl")
julia> results = main()                       # Dict keyed by scenario name
julia> results["baseline"].diag.daily          # daily metrics NamedTuple
julia> main(scen = SCENARIOS[1:2], outdir = "results/quick")
```

## Validation

`test/reference_metrics_scipy.csv` was produced by an independent SciPy
implementation of the same equations at the same tolerances; the columns match
`results/scenario_comparison.csv`, so the two should agree to ~5 significant
digits after any change to the model.

## Model summary

Directed corridors k = 1 (1→2), 2 (2→1); vehicles as fleet fractions, people as
population fractions, ϑ_k = θ_k·Nveh/M converting between the two:

```
dP_o/dt = A_k' − D_k                 dC_k/dt = D_k − A_k
dX_o/dt = ϑ_k' A_k' − ϑ_k D_k + Arr_k' − Dem_k
dQ_k/dt = Dem_k − B_k                dT_k/dt = B_k − Arr_k
du/dt   = u(1 − r²) − Ωv             dv/dt   = v(1 − r²) + Ωu

D_k   = γroad_k(u,v) e^{−α_k β_k C_k} min(P_o, ρroad_k X_o/ϑ_k)
A_k   = μ_k C_k e^{−β_k C_k},  μ_k = Vf_k/L_k
Dem_k = γtrain_k(u,v) ρtrain_k X_o,   B_k = min(κ Q_k, n_k(u,v) K*_k/M),   Arr_k = μtr_k T_k
E_road,k = ε0 L μ Nveh C_k e^{−(1−η) β_k C_k},   E_rail,k = εrail Lrail n_k(u,v)
```

Both invariants, `P1+P2+C12+C21 = 1` and
`X1+X2+Q12+Q21+T12+T21+ϑ12 C12+ϑ21 C21 = 1`, hold exactly.
