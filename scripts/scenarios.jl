#!/usr/bin/env julia
# =============================================================================
#  scenarios.jl — scenario definitions and comparative workflow (entry point)
#  ---------------------------------------------------------------------------
#  Defines the four parameter scenarios as a vector of NamedTuples (name,
#  labels, palette entry, parameter overrides), the per-scenario runner and the
#  pipeline `main()` that solves every scenario, post-processes it, stores
#  `results[name]` and writes figures, CSV tables and the text report.
#
#  Usage (from the repository root, or anywhere — paths resolve via @__DIR__):
#           julia scripts/scenarios.jl                 # writes results/
#           julia> include("scripts/scenarios.jl"); results = main()
#
#  Layout:  src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl
# =============================================================================

# -----------------------------------------------------------------------------
# 0. Package bootstrap — installs missing registered packages on first run.
#    Opt out with  ENV["TWOPATCH_NO_INSTALL"] = "1".
# -----------------------------------------------------------------------------
import Pkg
const PKGS = ("DifferentialEquations", "Plots", "DelimitedFiles")
if get(ENV, "TWOPATCH_NO_INSTALL", "0") != "1"
    missing_pkgs = [pk for pk in PKGS if Base.find_package(pk) === nothing]
    isempty(missing_pkgs) || Pkg.add(missing_pkgs)
end

const ROOT = dirname(@__DIR__)                    # repository root (scripts/ is one level down)
include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(ROOT, "src", "utils.jl"))
include(joinpath(ROOT, "src", "plots.jl"))

const OUTDIR = joinpath(ROOT, "results")           # generated artifacts (git-ignored)

# -----------------------------------------------------------------------------
# 1. Scenario definitions
# -----------------------------------------------------------------------------
# Each entry: `name` (results key and file stem), `label` / `short` (figure
# text), `color` / `ls` (palette), `ovr` (overrides merged into `base_params()`).
#   baseline   — road-favouring weekday commute (reference)
#   transit    — rail-capacity investment shifting commuters off the road
#   disruption — rail service cut with demand explicitly reallocated to the road
#   demandmgmt — congestion pricing (α = (2, 4) vs baseline (3, 5); self-limiting regime α > 1), peak spreading
#                (m 8→4, amplitude rescaled to hold daily trips) and carpooling as in baseline (θ↑)
const SCENARIOS = [
    (name = "baseline",   label = "Baseline commute",  short = "Baseline",
     color = "#1f77b4",   ls = :solid,
     ovr   = NamedTuple()),
    (name = "transit",    label = "Transit-oriented",  short = "Transit",
     color = "#2ca02c",   ls = :dash,
     ovr   = (ρtrain = (0.60, 0.60), ρroad = (0.35, 0.35), n0 = (8.0, 8.0), Δn = (14.0, 14.0),
              Kstar = (260.0, 260.0), κ = 2.4, Δroad = (0.18, 0.18), β = (9.0, 8.0),
              θ = (1.35, 1.30), εrail = (6_000.0, 6_000.0))),
    (name = "disruption", label = "Rail disruption",   short = "Disruption",
     color = "#d62728",   ls = :dashdot,
     ovr   = (ρtrain = (0.05, 0.05), ρroad = (0.85, 0.85), n0 = (2.0, 2.0), Δn = (2.0, 2.0),
              κ = 1.2, Δroad = (0.45, 0.45), β = (18.0, 16.0), θ = (1.10, 1.10))),
    (name = "demandmgmt", label = "Demand management", short = "Demand mgmt",
     color = "#9467bd",   ls = :dot,
     ovr   = (α = (2.0, 4.0), mroad = 4.0, Δroad = (0.22, 0.22), θ = (1.45, 1.40))),
]

# -----------------------------------------------------------------------------
# 2. Workflow
# -----------------------------------------------------------------------------
"""
    run_scenario(sc; base = base_params(), alg = Tsit5()) -> NamedTuple

Merge the overrides of scenario `sc` into `base`, integrate with
`solve_scenario`, post-process with `diagnostics`, and return
`(; name, label, p, sol, diag, nf, naccept, retcode)` where `nf` / `naccept`
are the solver's function-evaluation and accepted-step counters.
"""
function run_scenario(sc; base = base_params(), alg = Tsit5())
    @assert issubset(keys(sc.ovr), keys(base)) "unknown override key(s) in scenario $(sc.name)"
    p    = merge(base, sc.ovr)
    sol  = solve_scenario(p; alg)
    diag = diagnostics(sol, p)
    st   = hasfield(typeof(sol), :stats) ? sol.stats :
           (hasfield(typeof(sol), :destats) ? sol.destats : nothing)
    nf   = st === nothing ? -1 : st.nf
    nacc = st === nothing ? -1 : st.naccept
    return (; name = sc.name, label = sc.label, p, sol, diag,
              nf, naccept = nacc, retcode = string(sol.retcode))
end

"""
    main(; scen = SCENARIOS, outdir = OUTDIR, alg = Tsit5()) -> Dict{String,Any}

Run the comparative pipeline: solve and post-process every scenario in `scen`,
store the result in `results[sc.name]`, then write the five composite figures,
the CSV tables and the text report into `outdir`.  Returns `results`.
"""
function main(; scen = SCENARIOS, outdir = OUTDIR, alg = Tsit5())
    mkpath(outdir)
    results = Dict{String, Any}()
    for sc in scen
        @info "Solving scenario '$(sc.name)' ($(sc.label))"
        r = run_scenario(sc; alg)
        results[sc.name] = r
        @info @sprintf("  done: retcode = %s, nf = %d, E_total = %.0f kg/day, Vmin = %.1f mi/h, drift = %.1e",
                       r.retcode, r.nf, r.diag.daily.Etot, minimum(r.diag.daily.Vmin),
                       max(r.diag.drift.max_people, r.diag.drift.max_vehicles))
    end
    plot_all(results, scen; outdir)
    export_csv(results, scen; outdir)
    write_report(results, scen; outdir)
    @info "All artifacts written to $(outdir)"
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
