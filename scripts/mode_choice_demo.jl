#!/usr/bin/env julia
# =============================================================================
#  mode_choice_demo.jl — demonstration of the mode-choice utility / cost model
#  ---------------------------------------------------------------------------
#  Builds a standalone mode-choice diagnostic (2 × 2) and three CSV tables
#  from src/choice.jl; the coupled-system Figure 6 is built by scenarios_classes.jl.
#    (a) generalised cost C + v T of car and transit by income class vs. car time
#    (b) car share by class, aggregate and mixed-logit vs. car time
#    (c) instantaneous equilibrium car share vs. demand with congestion feedback
#    (d) adaptive adjustment ṡ = λ(p − s) after a parking-charge increase
#
#  Usage:   julia scripts/mode_choice_demo.jl
#           julia> include("scripts/mode_choice_demo.jl"); demo_choice()
# =============================================================================

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(ROOT, "src", "utils.jl"))
include(joinpath(ROOT, "src", "plots.jl"))
include(joinpath(ROOT, "src", "choice.jl"))

const OUTDIR    = joinpath(ROOT, "results")
const CLS_COLOR = Dict("H" => "#1f77b4", "L" => "#d62728")   # class palette; aggregate in black

"""
    demo_choice(; classes = default_classes(), econ = default_econ(), outdir = OUTDIR,
                  D = 6_000.0, park2 = 10.0) -> NamedTuple

Run the standalone mode-choice demonstration: `fig6_mode_choice_demo`,
`mode_choice_classes.csv`
(class parameters, values of time, free-flow shares and logit elasticities),
`mode_choice_equilibrium.csv` (fixed point vs. demand) and
`mode_choice_rum.csv` (Monte-Carlo Gumbel check). `D` is the demand used for
the adaptive experiment and `park2` the parking charge after the shock.
"""
function demo_choice(; classes = default_classes(), econ = default_econ(), outdir = OUTDIR,
                       D = 6_000.0, park2 = 10.0)
    mkpath(outdir)
    C, Ttr, Tfree = costs(econ)
    nc = length(classes)

    # ---- (a) generalised cost by mode and class vs. car travel time ----------
    Tc  = collect(range(Tfree, 1.25; length = 200))              # [h]
    min_ = 60 .* Tc
    p1 = plot(; title = "(a) Generalised cost C + v·T by class", xlabel = "car travel time [min]",
                ylabel = "generalised cost [\$ / trip]", PLT_KW..., legend = :topleft)
    for g in classes
        v  = vot(g.βT, g.βC)
        gc = gencost.(C[1], Tc, v)                                 # car cost rises with time
        gt = gencost(C[2], Ttr, v)                                 # transit cost is flat
        plot!(p1, min_, gc; color = CLS_COLOR[g.name], lw = 1.8,
              label = @sprintf("car, %s (v = %.0f \$/h)", g.label, v))
        hline!(p1, [gt]; color = CLS_COLOR[g.name], lw = 1.4, ls = :dash,
               label = "transit, " * g.label)
        Tx = (gt - C[1]) / v                                       # indifference time
        Tfree ≤ Tx ≤ Tc[end] && scatter!(p1, [60Tx], [gt]; color = CLS_COLOR[g.name], ms = 6, msw = 0.5, label = "")
    end

    # ---- (b) car share vs. car travel time ---------------------------------
    p2 = plot(; title = "(b) Car share vs. car travel time", xlabel = "car travel time [min]",
                ylabel = "share choosing car", ylims = (0, 1), PLT_KW..., legend = :bottomleft)
    pa = [aggregate(classes, C, (T, Ttr)).p[1] for T in Tc]
    for (i, g) in enumerate(classes)
        pg = [shares(g, C, (T, Ttr))[1] for T in Tc]
        plot!(p2, min_, pg; color = CLS_COLOR[g.name], lw = 1.8, label = g.label)
    end
    plot!(p2, min_, pa; color = :black, lw = 2.2, label = "aggregate (latent class)")
    gL = classes[end]                                               # mixed logit over a lognormal v
    vs = exp.(log(vot(gL.βT, gL.βC)) .+ 0.5 .* (-sqrt(3), 0.0, sqrt(3)))
    ws = (1 / 6, 2 / 3, 1 / 6)
    pm = [mixed_shares(gL.α, gL.βC, vs, ws, C, (T, Ttr))[1] for T in Tc]
    plot!(p2, min_, pm; color = CLS_COLOR[gL.name], lw = 1.4, ls = :dot,
          label = gL.label * ", mixed logit (lognormal v)")

    # ---- (c) instantaneous equilibrium vs. demand ---------------------------
    Ds   = collect(range(500.0, 15_000.0; length = 60))
    eq   = [equilibrium(classes, econ, d) for d in Ds]
    pnf  = aggregate(classes, C, (Tfree, Ttr)).p[1]                 # no-feedback share
    p3 = plot(; title = "(c) Equilibrium car share vs. demand (congestion feedback)",
                xlabel = "travel demand D [person-trips / h]", ylabel = "share choosing car",
                ylims = (0, 1), PLT_KW..., legend = :bottomleft)
    for (i, g) in enumerate(classes)
        plot!(p3, Ds, [e.sg[i] for e in eq]; color = CLS_COLOR[g.name], lw = 1.8, label = g.label)
    end
    plot!(p3, Ds, [e.s for e in eq]; color = :black, lw = 2.2, label = "aggregate")
    hline!(p3, [pnf]; color = :gray, lw = 1.4, ls = :dash, label = "aggregate without feedback")

    # ---- (d) adaptive adjustment after a parking-charge shock ---------------
    econ2 = merge(econ, (park = park2,))
    s0    = equilibrium(classes, econ, D).sg                        # start at the old equilibrium
    eq2   = equilibrium(classes, econ2, D)
    p4 = plot(; title = @sprintf("(d) Adaptive choice after parking %.0f → %.0f \$ (D = %.0f /h)", econ.park, park2, D),
                xlabel = "time [h]", ylabel = "class car share", ylims = (0, 1), xticks = 0:4:24,
                PLT_KW..., legend = :topright)
    for (λ, ls, tag) in ((1.0, :solid, "λ = 1 /h"), (0.25, :dash, "λ = 0.25 /h"))
        prob = ODEProblem(dshares!, copy(s0), (0.0, 24.0), (; classes, econ = econ2, D, λ = fill(λ, nc)))
        sol  = solve(prob, Tsit5(); reltol = 1e-8, abstol = 1e-10, saveat = 0.1)
        for (i, g) in enumerate(classes)
            plot!(p4, sol.t, [u[i] for u in sol.u]; color = CLS_COLOR[g.name], lw = 1.8, ls,
                  label = g.label * ", " * tag)
        end
    end
    for (i, g) in enumerate(classes)
        hline!(p4, [eq2.sg[i]]; color = CLS_COLOR[g.name], lw = 1.0, ls = :dot, label = "")
    end

    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig6_mode_choice_demo", outdir)

    # ---- tables -------------------------------------------------------------
    hdr = ["class", "weight", "alpha_car", "alpha_transit", "betaC_per_usd", "betaT_per_h", "VOT_usd_h",
           "p_car_freeflow", "e_own_time", "e_cross_time", "e_own_cost", "e_cross_cost"]
    rows = Matrix{Any}(undef, nc, length(hdr))
    for (i, g) in enumerate(classes)
        pc = shares(g, C, (Tfree, Ttr))[1]
        eT = elasticity(pc, g.βT, Tfree);  eC = elasticity(pc, g.βC, C[1])
        rows[i, :] = Any[g.name, g.w, g.α[1], g.α[2], g.βC, g.βT, vot(g.βT, g.βC),
                         pc, eT.own, eT.cross, eC.own, eC.cross]
    end
    open(joinpath(outdir, "mode_choice_classes.csv"), "w") do io
        writedlm(io, permutedims(hdr), ',');  writedlm(io, rows, ',')
    end
    hdr2 = vcat(["D_trips_h", "s_car_aggregate", "s_car_nofeedback"], ["s_car_" * g.name for g in classes],
                ["T_car_min", "F_car_veh_h", "iterations"])
    mat2 = hcat(Ds, [e.s for e in eq], fill(pnf, length(Ds)),
                reduce(hcat, [[e.sg[i] for e in eq] for i in 1:nc]),
                [60 * e.Tcar for e in eq], [e.Fcar for e in eq], [e.iters for e in eq])
    open(joinpath(outdir, "mode_choice_equilibrium.csv"), "w") do io
        writedlm(io, permutedims(hdr2), ',');  writedlm(io, mat2, ',')
    end
    rng  = MersenneTwister(1)
    ΔVs  = collect(-3.0:0.5:3.0)
    rum  = [rum_shares((ΔV, 0.0), 20_000; rng)[1] for ΔV in ΔVs]
    open(joinpath(outdir, "mode_choice_rum.csv"), "w") do io
        writedlm(io, permutedims(["dV", "montecarlo_share", "logistic"]), ',')
        writedlm(io, hcat(ΔVs, rum, blogit.(ΔVs)), ',')
    end
    @info @sprintf("Mode-choice diagnostic and tables written to %s; max |MC − logistic| = %.4f", outdir,
                   maximum(abs.(rum .- blogit.(ΔVs))))
    return (; C, Ttr, Tfree, eq, eq2, classes, econ)
end

if abspath(PROGRAM_FILE) == @__FILE__
    demo_choice()
end
