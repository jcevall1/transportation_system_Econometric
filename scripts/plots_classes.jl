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
    class_travel_times(d, p) -> NamedTuple

Door-to-door travel times [min] over the analysis day for the two-class system
(n × 2 matrices, columns = directions 1→2, 2→1):

    road = 60 L / V                   in-vehicle time at the current corridor speed
    rail = 60 (wait + 1/μtr)          platform wait (Q/cap, floor 1/κ) + ride
    mean = (w_road road + w_rail rail) / (w_road + w_rail)

The weights are the hourly person-departures by road (ϑ Σ_g D_g) and by rail
(Σ_g Dem_g), so `mean` is the average time of a person who starts a trip in
that hour, whatever the class.

Worked example, baseline, 1→2 at 07:30: road 11.2 min (57 % of trips), rail
66.7 min (43 %), mean = 0.57·11.2 + 0.43·66.7 = 34.8 min. The curve is a mode-mix
average, so it moves when the mode shares move, not only when times change.
"""
function class_travel_times(d, p)
    ϑ = p.θ .* (p.Nveh / p.M)
    n = length(d.hod)
    road = zeros(n, 2);  rail = zeros(n, 2);  avg = zeros(n, 2)
    for k in 1:2
        road[:, k] = 60 .* ttime_road.(p.L[k], p.Vf[k], p.β[k], d.Ctot[:, k])
        rail[:, k] = 60 .* ttime_rail.(d.wait[:, k], p.μtr[k])
        wr = ϑ[k] .* vec(sum(d.D[:, k, :],   dims = 2))
        wt =         vec(sum(d.Dem[:, k, :], dims = 2))
        avg[:, k] = (wr .* road[:, k] .+ wt .* rail[:, k]) ./ max.(wr .+ wt, 1e-12)
    end
    return (; road, rail, mean = avg)
end

"""
    plot_class_travel_time(results, scen; outdir) -> Plots.Plot

Figure 8b: mean door-to-door travel time per person starting a trip in each hour,
(a) patch 1→2 and (b) patch 2→1, one line per scenario. The dashed grey line is
the free-flow road time L / Vf.
"""
function plot_class_travel_time(results, scen; outdir)
    p1 = panel("(a) Mean travel time per trip, 1→2"; ylabel = "travel time [min]", legend = :topright)
    p2 = panel("(b) Mean travel time per trip, 2→1"; ylabel = "travel time [min]", legend = false)
    for sc in scen
        r = results[sc.name];  tt = class_travel_times(r.diag, r.p)
        series!(p1, sc, r.diag.hod, tt.mean[:, 1])
        series!(p2, sc, r.diag.hod, tt.mean[:, 2])
    end
    p = results[scen[1].name].p
    hline!(p1, [60 * p.L[1] / p.Vf[1]]; ls = :dash, color = :gray, lw = 1.2, label = "free-flow road time")
    hline!(p2, [60 * p.L[2] / p.Vf[2]]; ls = :dash, color = :gray, lw = 1.2, label = "")
    plt = compose_row(p1, p2; figsize = (1400, 620))
    savefig2(plt, "fig8b_travel_time", outdir)
    return plt
end

# -----------------------------------------------------------------------------
# Travel-time alternatives to Figure 8b
# -----------------------------------------------------------------------------
"""
    headroom!(plt; frac = 0.4)

Extend the upper y-limit of `plt` by `frac` of its current range, so a top-right
legend does not cover the curves.
"""
function headroom!(plt; frac = 0.4)
    lo, hi = Plots.ylims(plt)
    ylims!(plt, (lo, hi + frac * (hi - lo)))
    return plt
end

"""
    departure_weights(d, p, k; g = nothing) -> (wr, wt)

Hourly person-departures in direction `k` by road (ϑ D) and by rail (Dem), summed
over both classes or, with `g`, for class `g` only.
"""
function departure_weights(d, p, k; g = nothing)
    ϑ  = p.θ .* (p.Nveh / p.M)
    gs = g === nothing ? (1:NG) : (g:g)
    return ϑ[k] .* vec(sum(d.D[:, k, gs], dims = 2)), vec(sum(d.Dem[:, k, gs], dims = 2))
end

"""
    plot_class_travel_time_modes(results, scen; outdir) -> Plots.Plot

Figure 8c: travel time by mode, so that the road / rail mix does not move the
curves. Top row: road time 60 L / V, with V the corridor speed set by total
road occupancy, for (a) 1→2 and (b) 2→1 (dashed grey = free flow L / Vf).
Bottom row: rail time = platform wait + ride for (c) 1→2 and (d) 2→1, where
wait = max(1/κ, Q/cap) (Little's law, floored at the mean boarding time 1/κ) and
ride = 1/μtr. The flat rail segments are that floor, 60 (1/κ + 1/μtr): the queue
is short, so the wait does not change over the day [min].
"""
function plot_class_travel_time_modes(results, scen; outdir)
    ps = [panel("(a) Road: 60·L/V, 1→2";  ylabel = "minutes", legend = :topright),
          panel("(b) Road: 60·L/V, 2→1";  ylabel = "minutes", legend = false),
          panel("(c) Rail: wait + ride, 1→2";  ylabel = "minutes", legend = false),
          panel("(d) Rail: wait + ride, 2→1";  ylabel = "minutes", legend = false)]
    for sc in scen
        r = results[sc.name];  tt = class_travel_times(r.diag, r.p)
        series!(ps[1], sc, r.diag.hod, tt.road[:, 1]);  series!(ps[2], sc, r.diag.hod, tt.road[:, 2])
        series!(ps[3], sc, r.diag.hod, tt.rail[:, 1]);  series!(ps[4], sc, r.diag.hod, tt.rail[:, 2])
    end
    p = results[scen[1].name].p
    hline!(ps[1], [60 * p.L[1] / p.Vf[1]]; ls = :dash, color = :gray, lw = 1.2, label = "free-flow")
    hline!(ps[2], [60 * p.L[2] / p.Vf[2]]; ls = :dash, color = :gray, lw = 1.2, label = "")
    plt = compose(ps...)
    savefig2(plt, "fig8c_travel_time_by_mode", outdir)
    return plt
end

"""
    plot_class_travel_time_classes(results, scen; outdir) -> Plots.Plot

Figure 8d: mean door-to-door time per person starting a trip, by income class
(rows) and direction (columns). The road and rail times are the same for both
classes; the curves differ through the mode each class chooses.
"""
function plot_class_travel_time_classes(results, scen; outdir)
    labels = [c.label for c in results[scen[1].name].p.classes]
    ps = [panel("($('a' + 2(g - 1) + k - 1)) $(uppercasefirst(labels[g])), $(k == 1 ? "1→2" : "2→1")";
                ylabel = "minutes", legend = (g == 1 && k == 1 ? :topright : false))
          for g in 1:NG for k in 1:2]
    for sc in scen
        r = results[sc.name];  d = r.diag;  tt = class_travel_times(d, r.p)
        for g in 1:NG, k in 1:2
            wr, wt = departure_weights(d, r.p, k; g)
            avg = (wr .* tt.road[:, k] .+ wt .* tt.rail[:, k]) ./ max.(wr .+ wt, 1e-12)
            series!(ps[2(g - 1) + k], sc, d.hod, avg)
        end
    end
    headroom!(ps[1])
    plt = compose(ps...)
    savefig2(plt, "fig8d_travel_time_by_class", outdir)
    return plt
end

"""
    plot_class_delay(results, scen; outdir) -> Plots.Plot

Figure 8e: mean delay per trip started in each hour, (a) 1→2, (b) 2→1 [min].
Each traveller's delay is the time of the mode used minus that mode's uncongested
time (road: 60 L / Vf; rail: 60 (1/κ + 1/μtr), i.e. the wait floor plus the ride).
Road and rail delays are averaged with the hourly departures as weights
(road ϑ ΣD_g, rail ΣDem_g), so the curve is a mode-mix average: a few rail riders
with a long queue can dominate it (Rail disruption at the AM peak: road 3.1 min x 78 %,
rail 60.8 min x 22 % -> 15.9 min). It does not charge anyone for switching mode.
"""
function plot_class_delay(results, scen; outdir)
    p1 = panel("(a) Mean delay per trip, 1→2"; ylabel = "delay [min]", legend = :topright)
    p2 = panel("(b) Mean delay per trip, 2→1"; ylabel = "delay [min]", legend = false)
    for sc in scen
        r = results[sc.name];  d = r.diag;  p = r.p;  tt = class_travel_times(d, p)
        for (k, pk) in ((1, p1), (2, p2))
            wr, wt = departure_weights(d, p, k)
            dr = tt.road[:, k] .- 60 * p.L[k] / p.Vf[k]
            dt = tt.rail[:, k] .- 60 * (1 / p.κ + 1 / p.μtr[k])
            series!(pk, sc, d.hod, (wr .* dr .+ wt .* dt) ./ max.(wr .+ wt, 1e-12))
        end
    end
    hline!(p1, [0.0]; color = :black, lw = 0.8, label = "")
    hline!(p2, [0.0]; color = :black, lw = 0.8, label = "")
    plt = compose_row(p1, p2; figsize = (1400, 620))
    savefig2(plt, "fig8e_delay", outdir)
    return plt
end

"""
    time_components(d, p) -> NamedTuple

Person-hours in the system, as people present at each hour (n × 1 series, count
of people): in vehicles `drive` = M Σ_k ϑ_k C_k, on platforms `wait` = M Σ_k Q_k
and on trains `ride` = M Σ_g Σ_k T_gk.
"""
function time_components(d, p)
    ϑ     = p.θ .* (p.Nveh / p.M)
    drive = p.M .* (ϑ[1] .* d.Ctot[:, 1] .+ ϑ[2] .* d.Ctot[:, 2])
    wait  = p.M .* vec(sum(d.Qtot, dims = 2))
    ride  = p.M .* vec(sum(d.Tg, dims = (2, 3)))
    return (; drive, wait, ride)
end

"""
    plot_class_time_budget(results, scen; outdir) -> Plots.Plot

Figure 8f: where the travel time goes. Stacked bars per scenario of driving,
platform wait and in-train time, (a) per capita per day [min] and (b) per trip
[min]. They extend Figure 8(b), the per-trip total, by its three components.
"""
function plot_class_time_budget(results, scen; outdir)
    ns     = length(scen)
    shorts = [sc.short for sc in scen]
    pc = zeros(ns, 3);  pt = zeros(ns, 3)
    for (i, sc) in enumerate(scen)
        r = results[sc.name];  d = r.diag;  p = r.p
        tc = time_components(d, p)
        hrs = [trapz(d.t, tc.drive), trapz(d.t, tc.wait), trapz(d.t, tc.ride)] ./ p.M   # person-h / capita / day
        trips = sum(c.trips_pc * c.w for c in d.cls)
        pc[i, :] = 60 .* hrs;  pt[i, :] = 60 .* hrs ./ trips
    end
    cols   = (COL_ROAD, "#9ecae1", COL_RAIL)
    names  = ("driving", "platform wait", "in train")
    mk(title, M, yl; legend) = begin
        q = plot(; title, ylabel = yl, ylims = (0, 1.25 * maximum(sum(M, dims = 2))), PLT_KW...,
                   legend, legend_columns = 3)
        cum = vec(sum(M, dims = 2))
        for j in 3:-1:1                       # draw the stack top-down so lower layers overlay
            bar!(q, 1:ns, cum; label = names[j], color = cols[j], bar_width = 0.6,
                 xticks = (1:ns, shorts), xrotation = 12)
            cum = cum .- M[:, j]
        end
        q
    end
    p1 = mk("(a) Travel time per capita per day", pc, "minutes / capita / day"; legend = :topright)
    p2 = mk("(b) Travel time per trip",           pt, "minutes / trip";         legend = false)
    plt = compose_row(p1, p2; figsize = (1500, 620))
    savefig2(plt, "fig8f_time_budget", outdir)
    return plt
end

"""
    plot_class_person_hours(results, scen; outdir) -> Plots.Plot

Figure 8g: people in the transport system at each hour (equivalently
person-hours of travel per hour): (a) total, (b) in vehicles, (c) waiting on
platforms, (d) on trains.
"""
function plot_class_person_hours(results, scen; outdir)
    yl = "people [thousands]"
    ps = [panel("(a) Total in the system"; ylabel = yl, legend = :topright),
          panel("(b) In vehicles";          ylabel = yl, legend = false),
          panel("(c) Waiting on platforms"; ylabel = yl, legend = false),
          panel("(d) On trains";            ylabel = yl, legend = false)]
    for sc in scen
        r = results[sc.name];  tc = time_components(r.diag, r.p)
        for (q, y) in zip(ps, (tc.drive .+ tc.wait .+ tc.ride, tc.drive, tc.wait, tc.ride))
            series!(q, sc, r.diag.hod, y ./ 1e3)
        end
    end
    headroom!(ps[1])
    plt = compose(ps...)
    savefig2(plt, "fig8g_person_hours", outdir)
    return plt
end

"""
    plot_all2(results, scen; outdir) -> NamedTuple

Build and save Figures 5–8 and the travel-time figures 8b–8g; returns
`(; welfare, mode_choice, choice, outcomes, travel_time, travel_time_modes,
  travel_time_classes, delay, time_budget, person_hours)`.
"""
function plot_all2(results, scen; outdir)
return (; welfare     = plot_class_welfare(results, scen; outdir),
          mode_choice = plot_class_mode_choice(results, scen; outdir),
          choice      = plot_class_choice(results, scen; outdir),
          outcomes = plot_class_outcomes(results, scen; outdir),
          travel_time = plot_class_travel_time(results, scen; outdir),
          travel_time_modes   = plot_class_travel_time_modes(results, scen; outdir),
          travel_time_classes = plot_class_travel_time_classes(results, scen; outdir),
          delay               = plot_class_delay(results, scen; outdir),
          time_budget         = plot_class_time_budget(results, scen; outdir),
          person_hours        = plot_class_person_hours(results, scen; outdir))
end
