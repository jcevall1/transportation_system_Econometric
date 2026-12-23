#!/usr/bin/env julia
# =============================================================================
#  bioeconomic_figures.jl — from travel behaviour to the pollutant stock
#  ---------------------------------------------------------------------------
#  Two overview figures that introduce the bioeconomic part.  They use the
#  two-class model (endogenous mode choice, platform waits of minutes) and all
#  three scenarios; nothing in the existing pipeline is modified.
#
#    Figure 9   "what travellers prefer and experience"  (2 × 2)
#       (a) share of trips made by car, by hour          (b) travel time per trip, by hour
#       (c) average congestion delay on the road         (d) average platform wait on rail
#
#    Figure 10  "what they emit and what stays in the air"  (2 × 2, legend in position (2,1))
#       (a) cumulative CO2 emitted during the day, by source (solid = road, dotted = rail)
#       (b) CO2 stock with a constant clearance rate of 7 days, first 30 days, by source
#       (c) long-run stock (7 days of emissions) by source, stacked (road + rail)
#
#  CO2 stock.  S(t) is the pollutant burden in the air, driven by the hourly
#  emissions E(t) (road + rail, kg/h) and removed at a constant per-capita
#  clearance rate 1/τ with τ = 7 days:
#                      dS/dt = E(t) − S/τ ,      S(0) = 0 .
#  For a daily-periodic E the stock converges to a periodic state whose mean is
#  S̄ = τ · E_day (here 7 days of emissions), reached with the time constant τ
#  (63 % after 7 days, 95 % after 21 days).  S is a burden in tonnes of CO2; it is
#  NOT a concentration (that would need the volume of the airshed).
#
#  Usage:   julia --project scripts/bioeconomic_figures.jl
#           julia> include("scripts/bioeconomic_figures.jl"); R = main_bio()
#  Output:  results/fig9_preferences_experience.{png,pdf}
#           results/fig10_co2_stock.{png,pdf}
#           results/bio_summary.csv
# =============================================================================
include(joinpath(@__DIR__, "scenarios_classes.jl"))

const TAU_CLEAR_DAYS = 7.0          # constant clearance time (1 / clearance rate) [days]
const NDAYS_STOCK    = 30           # days shown for the stock build-up

# -----------------------------------------------------------------------------
# 1. Computations
# -----------------------------------------------------------------------------
"""
    co2_stock(hod, E; τ_days = 7, ndays = 30) -> (t_days, S_tonnes)

Integrate dS/dt = E(t) − S/τ from S(0) = 0 for `ndays` repeats of the one-day
emission profile `E` [kg/h] sampled at `hod` (0 … 24 h, both ends included).
Exact exponential update per step with the trapezoid-mean emission.
"""
function co2_stock(hod, E; τ_days = TAU_CLEAR_DAYS, ndays = NDAYS_STOCK)
    τ  = 24 * τ_days
    dt = diff(hod)
    Em = (E[1:end-1] .+ E[2:end]) ./ 2
    t  = Float64[0.0];  S = Float64[0.0]
    for d in 0:ndays-1, i in eachindex(dt)
        a = exp(-dt[i] / τ)
        push!(S, S[end] * a + Em[i] * τ * (1 - a))
        push!(t, 24d + hod[i+1])
    end
    return t ./ 24, S ./ 1000
end

"""cumulative integral (trapezoid) of `f` over `x`, same length as `x`"""
function cumtrapz(x, f)
    c = zeros(length(x))
    for i in 2:length(x)
        c[i] = c[i-1] + (x[i] - x[i-1]) * (f[i] + f[i-1]) / 2
    end
    return c
end

"""
    bio_series(r) -> NamedTuple

Everything the two figures need for one scenario result `r`.

    carshare     share of departures by car, both directions, by hour
    tmean        mean door-to-door minutes per trip, by hour (both modes, both directions)
    delay_road   congestion delay 60 L/V − 60 L/Vf [min] averaged over road departures
    wait_rail    platform wait 60·max(1/κ, Q/cap) [min] averaged over rail departures
    cum_*        cumulative CO2 emitted since midnight [t]
"""
function bio_series(r)
    d, p = r.diag, r.p
    ϑ  = p.θ .* (p.Nveh / p.M)
    tt = class_travel_times(d, p)
    wr = [ϑ[k] .* vec(sum(d.D[:, k, :], dims = 2)) for k in 1:2]       # road departures [people/h]
    wt = [vec(sum(d.Dem[:, k, :], dims = 2)) for k in 1:2]             # rail departures [people/h]
    road_all = wr[1] .+ wr[2];  rail_all = wt[1] .+ wt[2]
    carshare = road_all ./ max.(road_all .+ rail_all, 1e-12)
    tmean    = (sum(wr[k] .* tt.road[:, k] .+ wt[k] .* tt.rail[:, k] for k in 1:2)) ./ max.(road_all .+ rail_all, 1e-12)
    delay = [tt.road[:, k] .- 60 * p.L[k] / p.Vf[k] for k in 1:2]       # minutes above free flow
    wait  = [60 .* d.wait[:, k] for k in 1:2]                           # minutes on the platform
    delay_road = trapz(d.hod, wr[1] .* delay[1] .+ wr[2] .* delay[2]) / trapz(d.hod, road_all)
    wait_rail  = trapz(d.hod, wt[1] .* wait[1]  .+ wt[2] .* wait[2])  / trapz(d.hod, rail_all)
    cum_road  = cumtrapz(d.hod, d.Ertot) ./ 1000
    cum_rail  = cumtrapz(d.hod, d.Ettot) ./ 1000
    stock_tot = co2_stock(d.hod, d.Ertot .+ d.Ettot)
    stock_rd  = co2_stock(d.hod, d.Ertot)
    stock_rl  = co2_stock(d.hod, d.Ettot)
    return (; carshare, tmean, delay_road, wait_rail, cum_road, cum_rail, stock_tot, stock_rd, stock_rl,
              E_road = trapz(d.hod, d.Ertot) / 1000, E_rail = trapz(d.hod, d.Ettot) / 1000)
end

# -----------------------------------------------------------------------------
# 2. Figures
# -----------------------------------------------------------------------------
"""bar chart with one bar per scenario in the scenario colours, value printed on top"""
function scen_bars!(plt, scen, vals; fmt = "%.1f", ymax = maximum(vals))
    ns = length(scen)
    bar!(plt, 1:ns, vals; color = [sc.color for sc in scen], bar_width = 0.62, label = "")
    for i in 1:ns
        annotate!(plt, i, vals[i] + 0.035 * ymax, text(Printf.format(Printf.Format(fmt), vals[i]), 11, :center, :black))
    end
    plot!(plt; xticks = (1:ns, [sc.short for sc in scen]), ylims = (0, 1.16 * ymax))
    return plt
end

"""
    plot_bio_experience(results, scen; outdir) -> Plots.Plot

Figure 9: (a) share of trips by car and (b) travel time per trip, by hour; (c) the
average congestion delay on the road and (d) the average platform wait on rail,
for all scenarios.
"""
function plot_bio_experience(results, scen; outdir)
    B  = Dict(sc.name => bio_series(results[sc.name]) for sc in scen)
    pa = panel("(a) Share of trips by car"; ylabel = "share of departures", legend = :bottomright, ylims = (0, 1.0))
    pb = panel("(b) Travel time per trip"; ylabel = "minutes per trip", legend = false)
    for sc in scen
        d = results[sc.name].diag
        series!(pa, sc, d.hod, B[sc.name].carshare)
        series!(pb, sc, d.hod, B[sc.name].tmean)
    end
    pc = plot(; title = "(c) Road: average congestion delay", ylabel = "minutes per trip", PLT_KW..., legend = false)
    scen_bars!(pc, scen, [B[sc.name].delay_road for sc in scen]; fmt = "%.1f")
    pd = plot(; title = "(d) Rail: average platform wait", ylabel = "minutes per trip", PLT_KW..., legend = false)
    scen_bars!(pd, scen, [B[sc.name].wait_rail for sc in scen]; fmt = "%.0f")
    plt = compose_grid(pa, pb, pc, pd; ncol = 2, figsize = (1250, 880))
    savefig2(plt, "fig9_preferences_experience", outdir)
    return plt
end

"""
    end_labels!(plt, x, vals, cols, fmt; gap, halign = :left)

Print the end value of each line at abscissa `x`. Values closer than `gap` are
merged into one grey "lo–hi" label so that near-identical lines stay readable.
"""
function end_labels!(plt, x, vals, cols, fmt; gap, halign = :left)
    o = sortperm(vals);  i = 1
    while i ≤ length(o)
        j = i
        while j < length(o) && vals[o[j+1]] - vals[o[j]] < gap
            j += 1
        end
        if j == i
            annotate!(plt, x, vals[o[i]], text(fmt(vals[o[i]]), 10, halign, cols[o[i]]))
        else
            lo, hi = vals[o[i]], vals[o[j]]
            annotate!(plt, x, (lo + hi) / 2, text(fmt(lo) * "–" * fmt(hi), 10, halign, :gray30))
        end
        i = j + 1
    end
    return plt
end

"""
    plot_bio_stock(results, scen; outdir) -> Plots.Plot

Figure 10, a 2 × 2 grid with the legend in position (2,1):
(a) cumulative CO2 emitted during the day and (b) the CO2 stock with a 7-day clearance,
(a) by source (solid = road, dotted = rail, colour = scenario), (b) road + rail total only; (c) the long-run
stock (7 days of emissions) by source, stacked (total on top).
"""
function plot_bio_stock(results, scen; outdir)
    B  = Dict(sc.name => bio_series(results[sc.name]) for sc in scen)
    ns = length(scen);  cols = [sc.color for sc in scen]
    pa = panel("(a) Cumulative CO₂ emitted during the day"; ylabel = "tonnes CO₂", legend = false,
               xlims = (0, 28.5))
    pb = plot(; title = "(b) CO₂ stock, $(Int(TAU_CLEAR_DAYS))-day clearance", xlabel = "day", ylabel = "tonnes CO₂ in the air",
              xlims = (0, NDAYS_STOCK + 8), xticks = 0:5:NDAYS_STOCK, PLT_KW..., legend = false)
    for sc in scen
        d = results[sc.name].diag;  b = B[sc.name]
        plot!(pa, d.hod, b.cum_road; color = sc.color, ls = :solid, lw = 2.4, label = "")
        plot!(pa, d.hod, b.cum_rail; color = sc.color, ls = :dot,   lw = 2.6, label = "")
        plot!(pb, b.stock_tot[1], b.stock_tot[2]; color = sc.color, ls = :solid, lw = 2.4, label = "")   # road + rail only
    end
    f0(v) = thou(v)
    end_labels!(pa, 24.2, [B[sc.name].cum_road[end] for sc in scen], cols, f0; gap = 9.0)
    end_labels!(pa, 24.2, [B[sc.name].cum_rail[end] for sc in scen], cols, f0; gap = 9.0)
    Sroad = [TAU_CLEAR_DAYS * B[sc.name].E_road for sc in scen]
    Srail = [TAU_CLEAR_DAYS * B[sc.name].E_rail for sc in scen]
    Stot = Sroad .+ Srail
    end_labels!(pb, NDAYS_STOCK + 0.4, Stot, cols, f0; gap = 70.0)
    plot!(pb; ylims = (0, 1.12 * maximum(Stot)))
    vline!(pb, [TAU_CLEAR_DAYS]; color = :gray, ls = :dash, lw = 1.2, label = "")
    annotate!(pb, TAU_CLEAR_DAYS + 0.5, 1.08 * maximum(Stot), text("7 d: 63 %", 11, :left, :gray30))
    pc = plot(; title = "(c) Long-run stock, by source", ylabel = "tonnes CO₂ in the air", PLT_KW..., legend = false)
    tot = Sroad .+ Srail
    bar!(pc, 1:ns, tot;   color = COL_RAIL, bar_width = 0.62, label = "")       # whole stock, road + rail (total on top)
    bar!(pc, 1:ns, Sroad; color = COL_ROAD, bar_width = 0.62, label = "")       # road part
    for i in 1:ns
        annotate!(pc, i, tot[i] + 0.03 * maximum(tot), text(thou(tot[i]), 11, :center))
    end
    plot!(pc; xticks = (1:ns, [sc.short for sc in scen]), ylims = (0, 1.14 * maximum(tot)), yformatter = thou)
    # legend panel at position (2,1), drawn by hand so that dashes and dots show at full length
    leg = plot(; framestyle = :none, grid = false, ticks = false, legend = false, xlims = (0, 1), ylims = (0, 1))
    entries = Any[(sc.label, sc.color, :solid, 4.5) for sc in scen]
    append!(entries, [("(a) solid line: road",           :gray40, :solid, 3.0),
                      ("(a) dotted line: rail",          :gray40, :dot,   3.0),
                      ("(b) solid line: road + rail",    :gray40, :solid, 3.0),
                      ("(c) road",                       COL_ROAD, :solid, 9.0),
                      ("(c) rail",                       COL_RAIL, :solid, 9.0)])
    ys = range(0.88, 0.12; length = length(entries))
    for ((lab, col, ls, lw), y) in zip(entries, ys)
        plot!(leg, [0.04, 0.30], [y, y]; color = col, ls = ls, lw = lw, label = "")
        annotate!(leg, 0.34, y, text(lab, 14, :left, :black))
    end
    plt = compose_grid(pa, pb, leg, pc; ncol = 2, figsize = (1250, 900))
    savefig2(plt, "fig10_co2_stock", outdir)
    return plt
end

# -----------------------------------------------------------------------------
# 3. Summary table and entry point
# -----------------------------------------------------------------------------
function write_bio_summary(results, scen, path)
    open(path, "w") do io
        println(io, "scenario,E_road_t_day,E_rail_t_day,E_total_t_day,stock_ss_road_t,stock_ss_rail_t,stock_ss_total_t,stock_ss_per_capita_kg," *
                    "stock_day30_total_t,car_share_daily,road_delay_min,rail_wait_min")
        for sc in scen
            r = results[sc.name];  b = bio_series(r)
            Sr, Sl = TAU_CLEAR_DAYS * b.E_road, TAU_CLEAR_DAYS * b.E_rail
            @printf(io, "%s,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f,%.2f,%.1f,%.4f,%.3f,%.2f\n",
                    sc.name, b.E_road, b.E_rail, b.E_road + b.E_rail, Sr, Sl, Sr + Sl, 1000 * (Sr + Sl) / r.p.M,
                    b.stock_tot[2][end], r.diag.sys.car_share, b.delay_road, b.wait_rail)
        end
    end
end

function main_bio(; scen = SCENARIOS, outdir = OUTDIR, alg = Tsit5())
    mkpath(outdir)
    results = Dict{String, Any}()
    for sc in scen
        @info "Solving two-class scenario '$(sc.name)'"
        results[sc.name] = run_scenario2(sc; alg)
    end
    plot_bio_experience(results, scen; outdir)
    plot_bio_stock(results, scen; outdir)
    write_bio_summary(results, scen, joinpath(outdir, "bio_summary.csv"))
    @info "bioeconomic figures written" outdir
    return results
end

@isdefined(thou) || (thou(x) = replace(@sprintf("%.0f", x), r"(?<=\d)(?=(\d{3})+$)" => ","))

if abspath(PROGRAM_FILE) == @__FILE__
    main_bio()
end
