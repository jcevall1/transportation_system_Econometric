# =============================================================================
#  plots.jl — publication figures for the two-patch traffic model (Plots.jl/GR)
#  ---------------------------------------------------------------------------
#  Shared style (`PLT_KW`), the panel / series / layout helpers and the five
#  2 × 2 composite figures.  Every builder takes `(results, scen; outdir)` and
#  returns the composed `Plots.Plot` after saving PNG + PDF into `outdir`.
#  Scenario colour and line style come from the scenario NamedTuple fields
#  `sc.color` and `sc.ls` (see scenarios.jl).
#
#  Dependencies : utils.jl (`utility_features`, `pooled_elasticity`), Plots, Printf
#  Include order: src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl
# =============================================================================

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # headless GR: no display required
using Plots, Printf
gr()

@isdefined(utility_features) || error("plots.jl depends on utils.jl: include(\"utils.jl\") first")

const PLT_KW   = (titlefontsize = 10, guidefontsize = 9, tickfontsize = 8, legendfontsize = 7,
                  framestyle = :box, grid = true, gridalpha = 0.25)
const COL_ROAD = "#7f7f7f"
const COL_RAIL = "#ff7f0e"

# -----------------------------------------------------------------------------
# 1. Helpers
# -----------------------------------------------------------------------------
"""
    panel(title; kw...) -> Plots.Plot

Empty hour-of-day panel (x ∈ [0, 24], ticks every 4 h) with the shared style
`PLT_KW`; additional keywords are forwarded to `plot`.
"""
panel(title; kw...) = plot(; title, xlabel = "hour of day", xticks = 0:4:24, xlims = (0, 24),
                             PLT_KW..., kw...)

"""
    series!(plt, sc, x, y; label = sc.label, ls = sc.ls, kw...)

Add one scenario series to `plt` using the scenario's colour and line style.
"""
function series!(plt, sc, x, y; label = sc.label, ls = sc.ls, kw...)
    plot!(plt, x, y; label, color = sc.color, ls, lw = 1.8, kw...)
    return plt
end

"""
    compose(p1, p2, p3, p4; figsize = (1250, 880)) -> Plots.Plot

Assemble four panels into an explicit 2 × 2 layout.
"""
function compose(p1, p2, p3, p4; figsize = (1250, 880))
    return plot(p1, p2, p3, p4; layout = @layout([a b; c d]), size = figsize,
                margin = 5Plots.mm, dpi = 180)
end

"""
    savefig2(plt, stem, outdir)

Save `plt` as `outdir/stem.png` and `outdir/stem.pdf`.
"""
function savefig2(plt, stem, outdir)
    savefig(plt, joinpath(outdir, stem * ".png"))
    savefig(plt, joinpath(outdir, stem * ".pdf"))
    return nothing
end

# -----------------------------------------------------------------------------
# 2. Figures
# -----------------------------------------------------------------------------
"""
    plot_occupancy(results, scen; outdir) -> Plots.Plot

Figure 1: patch populations X₁, X₂ and corridor densities C₁₂, C₂₁ over the
analysis day for every scenario.
"""
function plot_occupancy(results, scen; outdir)
    p1 = panel("(a) Residential patch population X₁";  ylabel = "fraction of population", legend = :topright)
    p2 = panel("(b) Commercial patch population X₂";   ylabel = "fraction of population", legend = false)
    p3 = panel("(c) Corridor 1→2 vehicle density C₁₂"; ylabel = "fraction of fleet",      legend = false)
    p4 = panel("(d) Corridor 2→1 vehicle density C₂₁"; ylabel = "fraction of fleet",      legend = false)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.X[:, 1])
        series!(p2, sc, d.hod, d.X[:, 2])
        series!(p3, sc, d.hod, d.C[:, 1])
        series!(p4, sc, d.hod, d.C[:, 2])
    end
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig1_occupancy", outdir)
    return plt
end

"""
    plot_speed_emissions(results, scen; outdir) -> Plots.Plot

Figure 2: corridor speeds against the free-flow limit, the road CO2 emission
rate (log scale) and daily CO2 totals stacked by mode.
"""
function plot_speed_emissions(results, scen; outdir)
    p1 = panel("(a) Mean speed, corridor 1→2"; ylabel = "mi/h", legend = :bottomright)
    p2 = panel("(b) Mean speed, corridor 2→1"; ylabel = "mi/h", legend = false)
    p3 = panel("(c) Road CO₂ emission rate (both corridors)"; ylabel = "kg CO₂ / h",
               yscale = :log10, legend = false)
    p4 = plot(; title = "(d) Daily CO₂ by mode", ylabel = "t CO₂ / day", PLT_KW..., legend = :topleft)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.V[:, 1])
        series!(p2, sc, d.hod, d.V[:, 2])
        series!(p3, sc, d.hod, d.Ertot)
    end
    Vf = results[scen[1].name].p.Vf
    hline!(p1, [Vf[1]]; ls = :dash, color = :gray, lw = 1.2, label = "free-flow speed")
    hline!(p2, [Vf[2]]; ls = :dash, color = :gray, lw = 1.2, label = "")
    # stacked bars: draw the total (rail colour) first, then overlay the road part
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    Er     = [results[sc.name].diag.daily.Eroad for sc in scen] ./ 1e3   # [t/day]
    Et     = [results[sc.name].diag.daily.Erail for sc in scen] ./ 1e3
    bar!(p4, 1:ns, Er .+ Et; label = "rail", color = COL_RAIL, bar_width = 0.6,
         xticks = (1:ns, shorts), xrotation = 12)
    bar!(p4, 1:ns, Er; label = "road", color = COL_ROAD, bar_width = 0.6)
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig2_speed_emissions", outdir)
    return plt
end

"""
    plot_rail(results, scen; outdir) -> Plots.Plot

Figure 3: one panel per scenario with rail demand, realised boarding, scheduled
seat capacity and arrivals for direction 1→2 on a common vertical axis; the
gap between demand and boarding is ridership left on the platform.
"""
function plot_rail(results, scen; outdir)
    ymax = 1.08 * maximum(max(maximum(results[sc.name].diag.Dem[:, 1]),
                              maximum(results[sc.name].diag.cap[:, 1])) * results[sc.name].p.M
                          for sc in scen)
    panels = map(enumerate(scen)) do (i, sc)
        d = results[sc.name].diag;  M = results[sc.name].p.M;  c = sc.color
        q = panel("($('a' + i - 1)) $(sc.label): rail 1→2"; ylabel = "people / h",
                  ylims = (0, ymax), legend = (i == 1 ? :topright : false))
        plot!(q, d.hod, d.Dem[:, 1] .* M; label = "demand",        color = :gray, lw = 1.6)
        plot!(q, d.hod, d.B[:, 1]   .* M; label = "boarding",      color = c,     lw = 1.8)
        plot!(q, d.hod, d.cap[:, 1] .* M; label = "seat capacity", color = c,     lw = 1.4, ls = :dash)
        plot!(q, d.hod, d.Arr[:, 1] .* M; label = "arrivals",      color = c,     lw = 1.4, ls = :dot)
        q
    end
    plt = compose(panels...)
    savefig2(plt, "fig3_rail_performance", outdir)
    return plt
end

"""
    plot_forcing(results, scen; outdir) -> Plots.Plot

Figure 4: scenario forcing (road trip-generation rate, train frequency,
mode-eligible shares) and the numerical conservation check of both invariants
over the full simulation.
"""
function plot_forcing(results, scen; outdir)
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    tend   = results[scen[1].name].diag.drift.tfull[end]
    p1 = panel("(a) Road trip-generation rate γroad,1→2"; ylabel = "1/h", legend = :topright)
    p2 = panel("(b) Scheduled train frequency n₁₂";       ylabel = "trains / h", legend = false)
    p3 = plot(; title = "(c) Mode-eligible population shares ρ", ylabel = "share",
                ylims = (0, 1.05), PLT_KW..., legend = :topright)
    p4 = plot(; title = "(d) Conservation drift |I(t) − I(0)| (solid: people, dotted: fleet)",
                xlabel = "time [h]", ylabel = "drift", yscale = :log10, xticks = 0:24:tend,
                PLT_KW..., legend = :topright)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.gro[:, 1])
        series!(p2, sc, d.hod, d.ntr[:, 1])
        series!(p4, sc, d.drift.tfull, max.(abs.(d.drift.people),   1e-18); ls = :solid)
        series!(p4, sc, d.drift.tfull, max.(abs.(d.drift.vehicles), 1e-18); label = "", ls = :dot)
    end
    ρt = [results[sc.name].p.ρtrain[1] for sc in scen]
    ρr = [results[sc.name].p.ρroad[1]  for sc in scen]
    bar!(p3, 1:ns, ones(ns);  label = "stay", color = :lightgray, bar_width = 0.6, xticks = (1:ns, shorts))
    bar!(p3, 1:ns, ρt .+ ρr;  label = "road", color = COL_ROAD,   bar_width = 0.6)
    bar!(p3, 1:ns, ρt;        label = "rail", color = COL_RAIL,   bar_width = 0.6)
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig4_forcing_conservation", outdir)
    return plt
end

"""
    plot_welfare(results, scen; outdir, alpha = 0.5) -> Plots.Plot

Figure 5: Cobb–Douglas indifference map with the scenario points
(x = trips per capita, y = inverse per-capita CO2), welfare index and MRS by
scenario, and the pooled emission–occupancy elasticity fit on log axes.
"""
function plot_welfare(results, scen; outdir, alpha = 0.5)
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    xs_ = [results[sc.name].diag.daily.trips   for sc in scen]
    ys_ = [1 / results[sc.name].diag.daily.epc for sc in scen]
    xg  = range(0.8 * minimum(xs_), 1.15 * maximum(xs_); length = 80)
    yg  = range(0.8 * minimum(ys_), 1.15 * maximum(ys_); length = 80)
    Z   = utility_features(xg', yg; alpha).u                 # rows ↔ y, columns ↔ x
    p1 = contour(xg, yg, Z; levels = 10, color = :grays, colorbar = false, lw = 1,
                 title = "(a) Cobb–Douglas welfare U = x^α y^(1−α), α = $(alpha)",
                 xlabel = "mobility x [person-trips / capita / day]",
                 ylabel = "clean air y [capita·day / kg CO₂]", PLT_KW..., legend = :topright)
    for sc in scen
        d = results[sc.name].diag
        scatter!(p1, [d.daily.trips], [1 / d.daily.epc]; label = sc.label,
                 color = sc.color, ms = 7, msw = 0.5)
    end
    p2 = plot(; title = "(b) Welfare index U", ylabel = "U", xticks = (1:ns, shorts),
                PLT_KW..., legend = false)
    p3 = plot(; title = "(c) MRS = (∂U/∂x) / (∂U/∂y)", ylabel = "clean air per unit mobility",
                xticks = (1:ns, shorts), PLT_KW..., legend = false)
    for (i, sc) in enumerate(scen)
        u = results[sc.name].diag.util
        bar!(p2, [i], [u.u];   color = sc.color, bar_width = 0.6, label = "")
        bar!(p3, [i], [u.mrs]; color = sc.color, bar_width = 0.6, label = "")
    end
    p4 = plot(; title = "(d) Road CO₂ vs. corridor occupancy (pooled log–log fit)",
                xlabel = "C₁₂ + C₂₁ [fleet fraction]", ylabel = "road CO₂ [kg / h]",
                xscale = :log10, yscale = :log10, PLT_KW..., legend = :bottomright)
    for sc in scen
        d = results[sc.name].diag
        scatter!(p4, d.Ctot, d.Ertot; label = sc.label, color = sc.color,
                 ms = 2.5, msw = 0, alpha = 0.55)
    end
    pe = pooled_elasticity(results, scen)
    cc = exp.(range(minimum(pe.lc), maximum(pe.lc); length = 50))
    plot!(p4, cc, exp(pe.b[1]) .* cc .^ pe.b[2]; color = :black, lw = 2, ls = :dash,
          label = @sprintf("pooled fit: elasticity = %.3f (R² = %.3f)", pe.b[2], pe.r2))
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig5_welfare_elasticity", outdir)
    return plt
end

"""
    plot_all(results, scen; outdir) -> NamedTuple

Build and save the five composite figures; returns them as
`(; occupancy, speed_emissions, rail, forcing, welfare)`.
"""
function plot_all(results, scen; outdir)
    return (; occupancy       = plot_occupancy(results, scen; outdir),
              speed_emissions = plot_speed_emissions(results, scen; outdir),
              rail            = plot_rail(results, scen; outdir),
              forcing         = plot_forcing(results, scen; outdir),
              welfare         = plot_welfare(results, scen; outdir))
end
