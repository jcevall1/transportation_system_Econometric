#!/usr/bin/env julia
# =============================================================================
#  scenarios_classes.jl — the four scenarios with two income classes and
#  endogenous mode choice (entry point)
#  ---------------------------------------------------------------------------
#  Re-uses the scenario table of scenarios.jl (service levels, congestion
#  sensitivity, occupancy, emission factors) and adds, per scenario, the levers
#  of the choice model: transit fare, parking charge and the transit-quality
#  shift of the mode constant.  Mode shares by class are outcomes.
#
#  Usage:   julia scripts/scenarios_classes.jl          # writes results/
#           julia> include("scripts/scenarios_classes.jl"); results = main2()
#
#  Include order: scripts/scenarios.jl (model, utils, plots, SCENARIOS, OUTDIR)
#                 → src/choice.jl → src/classes.jl → src/plots_classes.jl
# =============================================================================

include(joinpath(@__DIR__, "scenarios.jl"))
include(joinpath(ROOT, "src", "choice.jl"))
include(joinpath(ROOT, "src", "classes.jl"))
include(joinpath(ROOT, "src", "plots_classes.jl"))

# Choice-model levers per scenario (merged after the table overrides).
#   transit    — fare subsidy and a service-quality gain (reliability, comfort)
#   disruption — unreliable service: transit constant lowered for both classes
#   demandmgmt — congestion pricing through the parking charge
const CHOICE_OVR = Dict(
    "baseline"   => NamedTuple(),
    "transit"    => (; fare = 2.5, dalpha = (0.5, 0.5)),
    "disruption" => (; dalpha = (-0.5, -0.5)),
    "demandmgmt" => (; park = 10.0),
)

"""
    run_scenario2(sc; base = base_params2(), alg = Tsit5()) -> NamedTuple

Merge the table overrides of scenario `sc` and its choice levers into `base`,
integrate the two-class system and post-process it with `diagnostics2`.
Returns `(; name, label, p, sol, diag, nf, naccept, retcode)`.
"""
function run_scenario2(sc; base = base_params2(), alg = Tsit5())
    ovr2 = get(CHOICE_OVR, sc.name, NamedTuple())
    @assert issubset(keys(sc.ovr), keys(base)) "unknown override key(s) in scenario $(sc.name)"
    @assert issubset(keys(ovr2), keys(base))   "unknown choice lever(s) in scenario $(sc.name)"
    p    = merge(base, sc.ovr, ovr2)
    sol  = solve_scenario2(p; alg)
    diag = diagnostics2(sol, p)
    st   = hasfield(typeof(sol), :stats) ? sol.stats :
           (hasfield(typeof(sol), :destats) ? sol.destats : nothing)
    nf   = st === nothing ? -1 : st.nf
    nacc = st === nothing ? -1 : st.naccept
    return (; name = sc.name, label = sc.label, p, sol, diag,
              nf, naccept = nacc, retcode = string(sol.retcode))
end

"""
    main2(; scen = SCENARIOS, outdir = OUTDIR, alg = Tsit5()) -> Dict{String,Any}

Run the two-class pipeline over `scen`: solve, post-process, store
`results[sc.name]`, then write Figures 7–8, `class_metrics.csv`,
`class_system.csv` and `class_report.txt` into `outdir`.
"""
function main2(; scen = SCENARIOS, outdir = OUTDIR, alg = Tsit5())
    mkpath(outdir)
    results = Dict{String, Any}()
    for sc in scen
        @info "Solving two-class scenario '$(sc.name)' ($(sc.label))"
        r = run_scenario2(sc; alg)
        results[sc.name] = r
        c = r.diag.cls;  sy = r.diag.sys
        @info @sprintf("  done: retcode = %s, E_total = %.0f kg/day, rail share H = %.2f, L = %.2f, CS = %.2f / %.2f \$/trip, drift = %.1e",
                       r.retcode, sy.Etot, c[1].rail_share, c[2].rail_share, c[1].cs, c[2].cs,
                       maximum(max(dr.people, dr.fleet) for dr in r.diag.drift))
    end
    plot_all2(results, scen; outdir)
    export_csv2(results, scen; outdir)
    write_report2(results, scen; outdir)
    @info "Two-class artifacts written to $(outdir)"
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    main2()
end
