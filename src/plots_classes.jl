# =============================================================================
#  plots_classes.jl — figures for the two-income-class scenario runs
#  ---------------------------------------------------------------------------
#  Figure 7: adaptive car share of each class over the day by scenario, the
#            endogenous rail wait, and the change in consumer surplus by class.
#  Figure 8: grouped class bars across scenarios — realised rail share,
#            door-to-door minutes per trip, money spent and attributable CO2.
#  Builders take `(results, scen; outdir)` as in plots.jl; scenario colours and
#  line styles come from `sc.color`, `sc.ls`; class colours from `CLS_COLOR`.
#
#  Dependencies : plots.jl (PLT_KW, panel, compose, savefig2), classes.jl (NG)
#  Include order: … → src/plots.jl → src/classes.jl → src/plots_classes.jl
# =============================================================================

@isdefined(compose)      || error("plots_classes.jl depends on plots.jl: include(\"plots.jl\") first")
@isdefined(diagnostics2) || error("plots_classes.jl depends on classes.jl: include(\"classes.jl\") first")

const CLS_COLOR = ("#1f77b4", "#d62728")            # class 1 (higher income), class 2 (lower income)

"""
    class_bars!(plt, scen, vals; labels, kw...)

Grouped bars: one group per scenario (x = 1:ns) with one bar per class, from
`vals[g][i]` (class `g`, scenario `i`). `labels` are the class labels.
"""
function class_bars!(plt, scen, vals; labels, kw...)
    ns = length(scen);  wd = 0.8 / NG
    for g in 1:NG
        x = (1:ns) .+ (g - (NG + 1) / 2) * wd
        bar!(plt, x, vals[g]; bar_width = wd, color = CLS_COLOR[g], label = labels[g], kw...)
    end
    plot!(plt; xticks = (1:ns, [sc.short for sc in scen]))
    return plt
end

"""
    plot_class_choice(results, scen; outdir) -> Plots.Plot

Figure 7: (a, b) adaptive car share s_g,12(t) of the higher- and lower-income
class by scenario, (c) endogenous rail wait Q/B in direction 1→2, (d) change in
the trip-weighted consumer surplus (logsum) of each class relative to the first
scenario.
"""
function plot_class_choice(results, scen; outdir)
    labels = [c.label for c in results[scen[1].name].diag.cls]
    p1 = panel("(a) Car share, " * labels[1] * " (1→2)"; ylabel = "adaptive car share s", ylims = (0, 1), legend = :bottomright)
    p2 = panel("(b) Car share, " * labels[2] * " (1→2)"; ylabel = "adaptive car share s", ylims = (0, 1), legend = false)
    p3 = panel("(c) Rail platform wait Q/B (1→2)";       ylabel = "minutes", legend = false)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.s[:, 1, 1])
        series!(p2, sc, d.hod, d.s[:, 1, 2])
        series!(p3, sc, d.hod, 60 .* d.wait[:, 1])
    end
    ref = results[scen[1].name].diag.cls
    dcs = [[results[sc.name].diag.cls[g].cs - ref[g].cs for sc in scen] for g in 1:NG]
    p4  = plot(; title = "(d) Change in consumer surplus vs. " * scen[1].short, ylabel = "\$ per trip (logsum)",
                 PLT_KW..., legend = :bottomleft)
    class_bars!(p4, scen, dcs; labels)
    hline!(p4, [0.0]; color = :black, lw = 0.8, label = "")
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig7_class_choice", outdir)
    return plt
end

"""
    plot_class_outcomes(results, scen; outdir) -> Plots.Plot

Figure 8: grouped class bars by scenario — (a) realised rail share of trips,
(b) door-to-door minutes per trip (driving + platform wait + ride),
(c) money spent on travel per capita per day, (d) attributable CO2 per capita
per day.
"""
function plot_class_outcomes(results, scen; outdir)
    labels = [c.label for c in results[scen[1].name].diag.cls]
    pick(f) = [[f(results[sc.name].diag.cls[g]) for sc in scen] for g in 1:NG]
    p1 = plot(; title = "(a) Realised rail share of trips", ylabel = "share", ylims = (0, 1), PLT_KW..., legend = :topright)
    p2 = plot(; title = "(b) Door-to-door time per trip",   ylabel = "minutes", PLT_KW..., legend = false)
    p3 = plot(; title = "(c) Money spent on travel",        ylabel = "\$ per capita per day", PLT_KW..., legend = false)
    p4 = plot(; title = "(d) Attributable CO₂",             ylabel = "kg CO₂ per capita per day", PLT_KW..., legend = false)
    class_bars!(p1, scen, pick(c -> c.rail_share); labels)
    class_bars!(p2, scen, pick(c -> c.minutes);    labels)
    class_bars!(p3, scen, pick(c -> c.money);      labels)
    class_bars!(p4, scen, pick(c -> c.co2);        labels)
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig8_class_outcomes", outdir)
    return plt
end

"""
    plot_all2(results, scen; outdir) -> NamedTuple

Build and save Figures 7 and 8; returns `(; choice, outcomes)`.
"""
function plot_all2(results, scen; outdir)
    return (; choice   = plot_class_choice(results, scen; outdir),
              outcomes = plot_class_outcomes(results, scen; outdir))
end
