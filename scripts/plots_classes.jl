# =============================================================================
#  plots_classes.jl — figures for the two-income-class scenario runs
#  ---------------------------------------------------------------------------
#  Figure 5: two-class system welfare and pooled road-emissions elasticity.
#  Figure 6: generalized costs, simulated mode shares, and the adaptive logit
#            response, all evaluated from the two-class system trajectories.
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
    plot_class_welfare(results, scen; outdir, alpha = 0.5) -> Plots.Plot

Figure 5 for the two-class system. The welfare points use population-weighted
completed trips per capita and system-wide inverse per-capita CO2; the pooled
elasticity is fit to the system's simulated road-emissions and occupancy series.
"""
function plot_class_welfare(results, scen; outdir, alpha = 0.5)
    ns = length(scen)
    shorts = [sc.short for sc in scen]
    weights = [c.w for c in results[scen[1].name].diag.cls]
    total_weight = sum(weights)
    trips = [sum(c.w * c.trips_pc for c in results[sc.name].diag.cls) / total_weight for sc in scen]
    clean_air = [1 / results[sc.name].diag.sys.epc for sc in scen]
    welfare = utility_features(trips, clean_air; alpha)

    xg = range(0.8 * minimum(trips), 1.15 * maximum(trips); length = 80)
    yg = range(0.8 * minimum(clean_air), 1.15 * maximum(clean_air); length = 80)
    Z = utility_features(xg', yg; alpha).u
    p1 = contour(xg, yg, Z; levels = 10, color = :grays, colorbar = false, lw = 1,
                 title = "(a) Cobb–Douglas welfare U = x^α y^(1−α), α = $(alpha)",
                 xlabel = "mobility x [person-trips / capita / day]",
                 ylabel = "clean air y [capita·day / kg CO₂]", PLT_KW..., legend = :topleft)
    for (i, sc) in enumerate(scen)
        scatter!(p1, [trips[i]], [clean_air[i]]; label = sc.label, color = sc.color, ms = 7, msw = 0.5)
    end

    p2 = plot(; title = "(b) Welfare index U", ylabel = "U", xticks = (1:ns, shorts),
              PLT_KW..., legend = false)
    p3 = plot(; title = "(c) MRS = (∂U/∂x) / (∂U/∂y)", ylabel = "clean air per unit mobility",
              xticks = (1:ns, shorts), PLT_KW..., legend = false)
    for (i, sc) in enumerate(scen)
        bar!(p2, [i], [welfare.u[i]]; color = sc.color, bar_width = 0.6, label = "")
        bar!(p3, [i], [welfare.mrs[i]]; color = sc.color, bar_width = 0.6, label = "")
    end

    p4 = plot(; title = "(d) Road CO₂ vs. corridor occupancy (pooled log–log fit)",
              xlabel = "C₁₂ + C₂₁ [fleet fraction]", ylabel = "road CO₂ [kg / h]",
              xscale = :log10, yscale = :log10, PLT_KW..., legend = :bottomright)
    lc = Float64[]
    lE = Float64[]
    for sc in scen
        d = results[sc.name].diag
        occupancy = vec(sum(d.Ctot, dims = 2))
        valid = (occupancy .> 0) .& (d.Ertot .> 0)
        append!(lc, log.(occupancy[valid]))
        append!(lE, log.(d.Ertot[valid]))
        scatter!(p4, occupancy[valid], d.Ertot[valid]; label = sc.label, color = sc.color,
                 ms = 2.5, msw = 0, alpha = 0.55)
    end
    @assert length(lc) >= 2 "at least two positive occupancy/emission samples are required"
    fit = elasticity(hcat(ones(length(lc)), lc), lE)
    cg = exp.(range(minimum(lc), maximum(lc); length = 50))
    plot!(p4, cg, exp(fit.b[1]) .* cg .^ fit.b[2]; color = :black, lw = 2, ls = :dash,
          label = @sprintf("pooled fit: elasticity = %.3f (R² = %.3f)", fit.b[2], fit.r2))

    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig5_welfare_elasticity", outdir)
    return plt
end

"""
    plot_class_mode_choice(results, scen; outdir) -> Plots.Plot

Figure 6 for the two-class system. Panels use the simulated 1→2 road time,
rail wait, adaptive shares, and logit targets rather than a separate static
mode-choice example.
"""
function plot_class_mode_choice(results, scen; outdir)
    ns = length(scen)
    labels = [c.label for c in results[scen[1].name].p.classes]

    p1 = plot(; title = "(a) Simulated generalized cost by mode and class",
              ylabel = "mean generalized cost [\$ / trip]", PLT_KW..., legend = :topleft)
    gc = zeros(4, ns)
    for (i, sc) in enumerate(scen)
        r = results[sc.name]
        p = r.p
        d = r.diag
        for g in 1:NG
            c = p.classes[g]
            v = vot(c.βT, c.βC)
            Troad = [ttime_road(p.L[1], p.Vf[1], p.β[1], occ) for occ in d.Ctot[:, 1]]
            Ttrain = [ttime_rail(wait, p.μtr[1]) for wait in d.wait[:, 1]]
            car_cost = cost_road(p.L[1], p.cpm, p.park, p.θ[1])
            rail_cost = cost_rail(p.fare)
            gc[2g - 1, i] = sum(car_cost .+ v .* Troad) / length(Troad)
            gc[2g, i] = sum(rail_cost .+ v .* Ttrain) / length(Ttrain)
        end
    end
    gc_labels = ("$(first(labels)) car", "$(first(labels)) transit",
                 "$(last(labels)) car", "$(last(labels)) transit")
    gc_colors = (CLS_COLOR[1], "#80b1d3", CLS_COLOR[2], "#ff9896")
    bar_width = 0.18
    for j in 1:4
        x = (1:ns) .+ (j - 2.5) * bar_width
        bar!(p1, x, gc[j, :]; bar_width, color = gc_colors[j], label = gc_labels[j])
    end
    plot!(p1; xticks = (1:ns, [sc.short for sc in scen]))

    p2 = plot(; title = "(b) Simulated adaptive car share, 1→2",
              ylabel = "mean adaptive car share", ylims = (0, 1), PLT_KW..., legend = :topright)
    class_shares = [[sum(results[sc.name].diag.s[:, 1, g]) /
                     length(results[sc.name].diag.hod) for sc in scen] for g in 1:NG]
    class_bars!(p2, scen, class_shares; labels)

    p3 = plot(; title = "(c) Car share vs. simulated road travel time, 1→2",
              xlabel = "road travel time [min]", ylabel = "adaptive car share s",
              ylims = (0, 1), PLT_KW..., legend = :bottomleft)
    for sc in scen, g in 1:NG
        r = results[sc.name]
        p = r.p
        d = r.diag
        road_minutes = 60 .* [ttime_road(p.L[1], p.Vf[1], p.β[1], occ) for occ in d.Ctot[:, 1]]
        scatter!(p3, road_minutes, d.s[:, 1, g]; label = "$(sc.short), $(p.classes[g].name)",
                 color = sc.color, marker = g == 1 ? :circle : :diamond, ms = 2.5, msw = 0, alpha = 0.55)
    end

    ref = results[scen[1].name].diag
    p4 = panel("(d) Adaptive share s and logit target p, 1→2";
               ylabel = "car share", ylims = (0, 1), legend = :bottomright)
    for g in 1:NG
        plot!(p4, ref.hod, ref.s[:, 1, g]; color = CLS_COLOR[g], lw = 1.8,
              label = "$(labels[g]) adaptive")
        plot!(p4, ref.hod, ref.pcar[:, 1, g]; color = CLS_COLOR[g], lw = 1.4, ls = :dash,
              label = "$(labels[g]) logit target")
    end

    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig6_mode_choice", outdir)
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

Build and save Figures 5–8; returns `(; welfare, mode_choice, choice, outcomes)`.
"""
function plot_all2(results, scen; outdir)
return (; welfare     = plot_class_welfare(results, scen; outdir),
          mode_choice = plot_class_mode_choice(results, scen; outdir),
          choice      = plot_class_choice(results, scen; outdir),
          outcomes = plot_class_outcomes(results, scen; outdir))
end
