# =============================================================================
#  plots.jl — publication figures for the two-patch traffic model (Plots.jl/GR)
#  ---------------------------------------------------------------------------
#  Shared style (`PLT_KW`), the panel / series / layout helpers and the
#  composite figures.  Every builder takes `(results, scen; outdir)` and
#  returns the composed `Plots.Plot` after saving PNG + PDF into `outdir`.
#  Scenario colour and line style come from the scenario NamedTuple fields
#  `sc.color` and `sc.ls` (see scenarios.jl).
#
#  Dependencies : utils.jl (`utility_features`, `pooled_elasticity`, `trapz`), Plots, Printf
#  Include order: src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl
# =============================================================================

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # headless GR: no display required
using Plots, Printf
gr()

@isdefined(utility_features) || error("plots.jl depends on utils.jl: include(\"utils.jl\") first")

const PLT_KW   = (titlefontsize = 16, guidefontsize = 14, tickfontsize = 12, legendfontsize = 11,
                  framestyle = :box, grid = true, gridalpha = 0.25)
# Large style for wide figures that LaTeX scales down (PDF page = canvas px in pt, so a
# 2000-px-wide figure at 6.5 in is scaled by ~0.23): fonts and lines are enlarged to match.
const BIG_KW = (titlefontsize = 28, guidefontsize = 19, tickfontsize = 24, legendfontsize = 22)
const BIG_LW = 4.0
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
    compose_grid(ps...; ncol = 2, figsize = (625 * ncol, 440 * cld(length(ps), ncol)))

Assemble the panels `ps` row by row in a grid with `ncol` columns, with the same
margins and `dpi` as `compose`.
"""
function compose_grid(ps...; ncol = 2, figsize = (625 * ncol, 440 * cld(length(ps), ncol)))
    return plot(ps...; layout = (cld(length(ps), ncol), ncol), size = figsize,
                margin = 5Plots.mm, dpi = 180)
end

"""
    compose_row(ps...; figsize = (650 * length(ps), 620)) -> Plots.Plot

Assemble the panels `ps` in a single row (`1 × length(ps)`).
"""
function compose_row(ps...; figsize = (650 * length(ps), 620), kw...)
    return plot(ps...; layout = (1, length(ps)), size = figsize,
                left_margin = 12Plots.mm, bottom_margin = 12Plots.mm,
                top_margin = 4Plots.mm, right_margin = 6Plots.mm, dpi = 180, kw...)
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

Figure 2: patch populations X₁, X₂ (a, b), the public-transport population of each
direction (c, d) and the corridor vehicle densities C₁₂, C₂₁ (e, f) over the
analysis day for every scenario. The public-transport population is the people
waiting on the platform plus the people on the train, Q + T, as a fraction of the
total population.
"""
function plot_occupancy(results, scen; outdir)
    p1 = panel("(a) Residential patch population X₁";  ylabel = "fraction of population", legend = :topright)
    p2 = panel("(b) Commercial patch population X₂";   ylabel = "fraction of population", legend = false)
    p3 = panel("(c) Rail users 1→2 (queue + train)";   ylabel = "fraction of population", legend = false)
    p4 = panel("(d) Rail users 2→1 (queue + train)";   ylabel = "fraction of population", legend = false)
    p5 = panel("(e) Corridor 1→2 vehicle density C₁₂"; ylabel = "fraction of fleet",      legend = false)
    p6 = panel("(f) Corridor 2→1 vehicle density C₂₁"; ylabel = "fraction of fleet",      legend = false)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.X[:, 1])
        series!(p2, sc, d.hod, d.X[:, 2])
        series!(p3, sc, d.hod, d.Q[:, 1] .+ d.T[:, 1])
        series!(p4, sc, d.hod, d.Q[:, 2] .+ d.T[:, 2])
        series!(p5, sc, d.hod, d.C[:, 1])
        series!(p6, sc, d.hod, d.C[:, 2])
    end
    plt = compose_grid(p1, p2, p3, p4, p5, p6; ncol = 2, figsize = (1250, 1320))
    savefig2(plt, "fig2_occupancy", outdir)
    return plt
end

"""
    plot_speed_emissions(results, scen; outdir) -> Plots.Plot

Figure 3: corridor speeds against the free-flow limit, (a) 1→2 and (b) 2→1, and
(c) the road CO2 emission rate (log scale), in a single row. The daily CO2
totals by mode now live in `plot_mode_shares_co2` (fig1b).
"""
function plot_speed_emissions(results, scen; outdir)
    p1 = panel("(a) Mean speed, corridor 1→2"; ylabel = "mi/h", ylims = (55, 80), yticks = 55:5:80,
               legend = false, BIG_KW...)
    p2 = panel("(b) Mean speed, corridor 2→1"; ylabel = "mi/h", ylims = (55, 80), yticks = 55:5:80,
               legend = false, BIG_KW...)
    p3 = panel("(c) Road CO₂ rate"; ylabel = "kg CO₂ / h", yscale = :log10, legend = false, BIG_KW...)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.V[:, 1]; lw = BIG_LW)
        series!(p2, sc, d.hod, d.V[:, 2]; lw = BIG_LW)
        series!(p3, sc, d.hod, d.Ertot;   lw = BIG_LW)
    end
    Vf = results[scen[1].name].p.Vf
    hline!(p1, [Vf[1]]; ls = :dash, color = :gray, lw = 0.6 * BIG_LW, label = "")
    hline!(p2, [Vf[2]]; ls = :dash, color = :gray, lw = 0.6 * BIG_LW, label = "")
    # one shared legend row below the panels (dummy series, clipped out of the frame)
    leg = plot(; framestyle = :none, grid = false, xlims = (1, 2), ylims = (1, 2),
               legend = :top, legend_columns = 3,
               foreground_color_legend = nothing, legendfontsize = BIG_KW.legendfontsize)
    for sc in scen
        plot!(leg, [0.0], [0.0]; label = sc.label, color = sc.color, ls = sc.ls, lw = BIG_LW)
    end
    plot!(leg, [0.0], [0.0]; label = "free-flow speed", color = :gray, ls = :dash, lw = 0.6 * BIG_LW)
    plt = plot(p1, p2, p3, leg; layout = @layout([a b c; d{0.2h}]), size = (2000, 860),
               left_margin = 18Plots.mm, bottom_margin = 14Plots.mm,
               top_margin = 6Plots.mm, right_margin = 8Plots.mm, dpi = 180)
    savefig2(plt, "fig3_speed_emissions", outdir)
    return plt
end

"""
    plot_emissions(results, scen; outdir) -> Plots.Plot

Figure 3b, one row: (a) road CO2 emission rate and (b) rail CO2 emission rate
over the day [kg CO2 / h, both corridors summed; road on a log scale, rail linear], and (c) daily CO2
totals [t / day] for road and rail side by side, one pair of bars per scenario.
"""
function plot_emissions(results, scen; outdir)
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    Ymax = 1.55 * maximum(maximum(results[sc.name].diag.Ettot) for sc in scen)
    p1 = panel("(a) Road CO₂ emission rate"; ylabel = "kg CO₂ / h", yscale = :log10, legend = false)
    p2 = panel("(b) Rail CO₂ emission rate"; ylabel = "kg CO₂ / h", ylims = (0, Ymax),
               legend = :topright, legend_columns = 2)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.Ertot)
        series!(p2, sc, d.hod, d.Ettot)
    end
    Er = [results[sc.name].diag.daily.Eroad for sc in scen] ./ 1e3   # [t/day]
    Et = [results[sc.name].diag.daily.Erail for sc in scen] ./ 1e3
    p3 = plot(; title = "(c) Daily CO₂ by mode", ylabel = "t CO₂ / day",
                ylims = (0, 1.25 * maximum(vcat(Er, Et))), PLT_KW..., legend = :topright,
                legend_columns = 2)
    bar!(p3, (1:ns) .- 0.19, Er; label = "road", color = COL_ROAD, bar_width = 0.36,
         xticks = (1:ns, shorts), xrotation = 12)
    bar!(p3, (1:ns) .+ 0.19, Et; label = "rail", color = COL_RAIL, bar_width = 0.36)
    plt = compose_row(p1, p2, p3; figsize = (2000, 620))
    savefig2(plt, "fig3b_emissions", outdir)
    return plt
end

"""
    plot_mode_shares_co2(results, scen; outdir) -> Plots.Plot

Figure 1b: (a) mode-eligible population shares ρ (rail, road, stay) and
(b) daily CO2 by mode [t/day], one bar per scenario (rail stacked on road).
"""
function plot_mode_shares_co2(results, scen; outdir)
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    ρt = [results[sc.name].p.ρtrain[1] for sc in scen]
    ρr = [results[sc.name].p.ρroad[1]  for sc in scen]
    Er = [results[sc.name].diag.daily.Eroad for sc in scen] ./ 1e3   # [t/day]
    Et = [results[sc.name].diag.daily.Erail for sc in scen] ./ 1e3
    p1 = plot(; title = "(a) Mode-eligible population shares ρ", ylabel = "share",
                ylims = (0, 1.2), yticks = 0:0.25:1, PLT_KW..., legend = :topright,
                legend_columns = 3)
    bar!(p1, 1:ns, ones(ns);  label = "stay", color = :lightgray, bar_width = 0.6,
         xticks = (1:ns, shorts), xrotation = 12)
    bar!(p1, 1:ns, ρt .+ ρr;  label = "road", color = COL_ROAD, bar_width = 0.6)
    bar!(p1, 1:ns, ρt;        label = "rail", color = COL_RAIL, bar_width = 0.6)
    # stacked bars: draw the total (rail colour) first, then overlay the road part
    p2 = plot(; title = "(b) Daily CO₂ by mode", ylabel = "t CO₂ / day",
                ylims = (0, 1.25 * maximum(Er .+ Et)), PLT_KW..., legend = :topright,
                legend_columns = 2)
    bar!(p2, 1:ns, Er .+ Et; label = "rail", color = COL_RAIL, bar_width = 0.6,
         xticks = (1:ns, shorts), xrotation = 12)
    bar!(p2, 1:ns, Er; label = "road", color = COL_ROAD, bar_width = 0.6)
    plt = compose_row(p1, p2; figsize = (1400, 620))
    savefig2(plt, "fig1b_mode_shares_co2", outdir)
    return plt
end

"""
    plot_rail(results, scen; outdir) -> Plots.Plot

Figure 4: one panel per scenario with rail demand (grey), realised boarding
(solid), arrivals (dotted) and scheduled seat capacity (dashed) on a common
vertical axis, for both directions overlaid: 1→2 in full colour (morning peak)
and 2→1 in a lighter tone (evening peak). The seat capacity is drawn once
because the schedule is symmetric (n₁₂ = n₂₁, trains shuttle). The gap between
demand and boarding is ridership left on the platform.
"""
function plot_rail(results, scen; outdir)
    ymax = 1.08 * maximum(max(maximum(results[sc.name].diag.Dem), maximum(results[sc.name].diag.cap)) *
                          results[sc.name].p.M for sc in scen)
    panels = map(enumerate(scen)) do (i, sc)
        d = results[sc.name].diag;  M = results[sc.name].p.M;  c = sc.color
        q = panel("($('a' + i - 1)) $(sc.label): rail 1→2 and 2→1"; ylabel = "people / h",
                  ylims = (0, ymax), legend = (i == 1 ? :topright : false))
        for (k, tag, α) in ((1, "1→2", 1.0), (2, "2→1", 0.45))     # direction, label, opacity
            plot!(q, d.hod, d.Dem[:, k] .* M; label = "demand "   * tag, color = :gray, lw = 1.6, alpha = α)
            plot!(q, d.hod, d.B[:, k]   .* M; label = "boarding " * tag, color = c,     lw = 1.8, alpha = α)
            plot!(q, d.hod, d.Arr[:, k] .* M; label = "arrivals " * tag, color = c,     lw = 1.4, ls = :dot, alpha = α)
        end
        plot!(q, d.hod, d.cap[:, 1] .* M; label = "seat capacity (both)", color = c, lw = 1.4, ls = :dash)
        q
    end
    plt = compose_row(panels...; figsize = (2000, 620))      # one panel per scenario
    savefig2(plt, "fig4_rail_performance", outdir)
    return plt
end

"""
    plot_forcing(results, scen; outdir) -> Plots.Plot

Figure 1: scenario forcing. Top row: road trip-generation rate γroad(u,v) for
(a) patch 1→2 (morning-peaked) and (b) patch 2→1 (evening-peaked). Bottom row: scheduled train frequency n(u,v) for (c) patch 1→2
and (d) patch 2→1. The mode-eligible shares ρ are no longer drawn here; the
conservation check is reported in `model_report.txt` and in the `drift_*`
columns of `scenario_comparison.csv`.
"""
function plot_forcing(results, scen; outdir)
    p1 = panel("(a) Road trip-generation rate γroad,1→2"; ylabel = "1/h", legend = :topright)
    p2 = panel("(b) Road trip-generation rate γroad,2→1"; ylabel = "1/h", legend = false)
    p3 = panel("(c) Scheduled train frequency n₁₂";       ylabel = "trains / h", legend = false)
    p4 = panel("(d) Scheduled train frequency n₂₁";       ylabel = "trains / h", legend = false)
    for sc in scen
        d = results[sc.name].diag
        series!(p1, sc, d.hod, d.gro[:, 1])          # γroad,12(u,v): morning-peaked
        series!(p2, sc, d.hod, d.gro[:, 2])          # γroad,21(u,v): evening-peaked
        series!(p3, sc, d.hod, d.ntr[:, 1])          # n₁₂(u,v)
        series!(p4, sc, d.hod, d.ntr[:, 2])          # n₂₁(u,v)
    end
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig1_forcing", outdir)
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
                 ylabel = "clean air y [capita·day / kg CO₂]", PLT_KW..., legend = :topleft)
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
    savefig2(plt, "fig5_welfare_elasticity_singleclass", outdir)
    return plt
end


"""
    plot_demand(results, scen; outdir) -> Plots.Plot

Figure 9: demand functions by mode. (a) Per-capita trip-generation rates in
direction 1→2 — the road demand function γroad(u,v) by scenario and the rail
demand function γtrain(u,v) (black; common to all scenarios) — i.e. the
raised-cosine windows of §2.7 that drive departures; (b) the realised private
demand they generate, people departing by car per hour, ϑ₁₂ D₁₂ M; (c) the
realised public demand, people joining the station queue per hour, Dem₁₂ M;
(d) daily person-trips demanded per capita by mode and scenario (stacked).
Direction 2→1 mirrors 1→2 with the evening peak (AM/PM weights swapped).
"""
function plot_demand(results, scen; outdir)
    p1 = panel("(a) Per-capita demand functions, 1→2";        ylabel = "trip-generation rate [1/h]", legend = :topright)
    p2 = panel("(b) Private: people departing by car, 1→2";   ylabel = "people / h", legend = false)
    p3 = panel("(c) Public: people joining the rail queue, 1→2"; ylabel = "people / h", legend = false)
    p4 = plot(; title = "(d) Daily demand per capita by mode", ylabel = "person-trips / capita / day",
                PLT_KW..., legend = :topleft)
    for sc in scen
        r = results[sc.name];  d = r.diag;  p = r.p
        ϑ = p.θ .* (p.Nveh / p.M)
        series!(p1, sc, d.hod, d.gro[:, 1])                       # road demand function γroad,12
        series!(p2, sc, d.hod, ϑ[1] .* d.D[:, 1] .* p.M)          # people/h leaving by car
        series!(p3, sc, d.hod, d.Dem[:, 1] .* p.M)                # people/h entering the queue
    end
    d0 = results[scen[1].name].diag
    plot!(p1, d0.hod, d0.gtr[:, 1]; color = :black, lw = 1.6, label = "rail γtrain (all scenarios)")
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    road   = [begin r = results[sc.name];  ϑ = r.p.θ .* (r.p.Nveh / r.p.M);  d = r.diag
                    trapz(d.t, ϑ[1] .* d.D[:, 1] .+ ϑ[2] .* d.D[:, 2]) end for sc in scen]
    rail   = [begin d = results[sc.name].diag;  trapz(d.t, d.Dem[:, 1] .+ d.Dem[:, 2]) end for sc in scen]
    bar!(p4, 1:ns, road .+ rail; label = "rail", color = COL_RAIL, bar_width = 0.6,
         xticks = (1:ns, shorts), xrotation = 12)
    bar!(p4, 1:ns, road; label = "road", color = COL_ROAD, bar_width = 0.6)
    plt = compose(p1, p2, p3, p4)
    savefig2(plt, "fig9_demand", outdir)
    return plt
end

"""
    plot_all(results, scen; outdir) -> NamedTuple

Build and save the eight composite figures in their numbering order; returns them
as `(; forcing, mode_shares_co2, occupancy, speed_emissions, emissions, rail, welfare, demand)`.
"""
function plot_all(results, scen; outdir)
    return (; forcing         = plot_forcing(results, scen; outdir),
              mode_shares_co2 = plot_mode_shares_co2(results, scen; outdir),
              occupancy       = plot_occupancy(results, scen; outdir),
              speed_emissions = plot_speed_emissions(results, scen; outdir),
              emissions       = plot_emissions(results, scen; outdir),
              rail            = plot_rail(results, scen; outdir),
              welfare         = plot_welfare(results, scen; outdir),
              demand          = plot_demand(results, scen; outdir))
end
