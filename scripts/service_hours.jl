#!/usr/bin/env julia
# =============================================================================
#  service_hours.jl — forward simulations with rail service 04:00–23:00
#  ---------------------------------------------------------------------------
#  Baseline parameters only (no scenario comparison).  The trains run between
#  `hopen` and `hclose` with the same number of trains per day as the 24-h
#  baseline schedule; when the gate is closed, rail-eligible travellers either
#  wait for the opening (probability ψ(τ) = exp(−τ/τp), τ = hours to opening) or
#  are captive road users.  Model: src/service_hours.jl (nothing existing is
#  modified).
#
#  Usage (repository root or anywhere):
#      julia --project scripts/service_hours.jl
#      julia> include("scripts/service_hours.jl"); R = main_sh()
#
#  Output (results/service_hours/):
#      sh_fig1_service_and_demand   schedule and what happens to the rail demand
#      sh_fig2_queue_wait_traffic   queue, waiting time, speeds, CO2 rates
#      sh_fig3_patience             sensitivity to the one new parameter τp
#      service_hours_report.txt, service_hours_timeseries.csv
# =============================================================================
ENV["TWOPATCH_NO_INSTALL"] = get(ENV, "TWOPATCH_NO_INSTALL", "1")
const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "src", "model.jl"))
include(joinpath(ROOT, "src", "utils.jl"))
include(joinpath(ROOT, "src", "plots.jl"))              # panel(), savefig2(), PLT_KW (unchanged)
include(joinpath(ROOT, "src", "service_hours.jl"))

const OUT_SH = joinpath(ROOT, "results", "service_hours")
const COL_D1 = "#1f77b4"                                 # direction 1→2
const COL_D2 = "#d6247a"                                 # direction 2→1
const COL_NOW, COL_WAIT, COL_FORCED = "#1f77b4", "#ff7f0e", "#7f7f7f"

hhmm(t) = (m = round(Int, 60 * mod(t, 24)); @sprintf("%02d:%02d", m ÷ 60, m % 60))
thou(x) = replace(@sprintf("%.0f", x), r"(?<=\d)(?=(\d{3})+$)" => ",")

"""shade the hours without service (outside [hopen, hclose]) in a panel"""
function shade_closed!(pl, p)
    vspan!(pl, [0, p.hopen];  color = :gray, alpha = 0.13, label = "")
    vspan!(pl, [p.hclose, 24]; color = :gray, alpha = 0.13, label = "")
    return pl
end

# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
"""
Figure 1: (a, b) train frequency with service hours against the 24-h schedule that
has the same number of trains per day; (c, d) what the rail-eligible travellers do
(stacked): board through the queue while the service is open, wait at the gate for
the opening, or are forced onto the road.
"""
function plot_sh_service(d, p; outdir)
    h = d.hod
    pa = panel("(a) Train frequency 1→2"; ylabel = "trains / h", legend = :bottomright)
    pb = panel("(b) Train frequency 2→1"; ylabel = "trains / h", legend = false)
    for (pl, k, c) in ((pa, 1, COL_D1), (pb, 2, COL_D2))
        shade_closed!(pl, p)
        plot!(pl, h, d.n24[:, k]; color = :gray40, ls = :dash, lw = 1.8,
              label = "24-h schedule (same trains/day)")
        plot!(pl, h, d.n[:, k]; color = c, lw = 2.4, label = "service $(hhmm(p.hopen))–$(hhmm(p.hclose))")
    end
    pc = panel("(c) Rail-eligible travellers 1→2"; ylabel = "people / h", legend = :topright, yformatter = thou)
    pd = panel("(d) Rail-eligible travellers 2→1"; ylabel = "people / h", legend = false, yformatter = thou)
    for (pl, k) in ((pc, 1), (pd, 2))
        shade_closed!(pl, p)
        y1 = d.now[:, k];  y2 = y1 .+ d.wait[:, k];  y3 = y2 .+ d.forced[:, k] .+ d.held[:, k]
        plot!(pl, h, y3; fillrange = y2, fillcolor = COL_FORCED, fillalpha = 0.55, lw = 0, label = "forced onto the road")
        plot!(pl, h, y2; fillrange = y1, fillcolor = COL_WAIT,   fillalpha = 0.65, lw = 0, label = "wait for opening")
        plot!(pl, h, y1; fillrange = 0,  fillcolor = COL_NOW,    fillalpha = 0.55, lw = 0, label = "service open: join queue")
        plot!(pl, h, y3; color = :black, lw = 1.2, label = "")
    end
    plt = compose_grid(pa, pb, pc, pd; ncol = 2, figsize = (1250, 880))
    savefig2(plt, "sh_fig1_service_and_demand", outdir)
    return plt
end

"""
Figure 2: (a) people in the station queue, (b) FIFO waiting time of people who join
the queue against their arrival hour, (c) corridor speeds, (d) road and rail CO2 rates.
"""
function plot_sh_response(d, p; outdir)
    h = d.hod
    pa = panel("(a) People in the station queue"; ylabel = "people", legend = :topright, yformatter = thou)
    pb = panel("(b) Waiting time, by arrival hour"; ylabel = "minutes", legend = false, yformatter = thou)
    pc = panel("(c) Mean corridor speed"; ylabel = "mi/h", legend = false)
    pd = panel("(d) CO₂ emission rates"; ylabel = "kg CO₂ / h", legend = :topright, yformatter = thou)
    for pl in (pa, pb, pc, pd); shade_closed!(pl, p); end
    for (k, c, nm) in ((1, COL_D1, "1→2"), (2, COL_D2, "2→1"))
        plot!(pa, h, d.Q[:, k]; color = c, lw = 2.2, label = nm)
        plot!(pb, h, 60 .* d.waitFIFO[:, k]; color = c, lw = 2.2, label = nm)
        plot!(pc, h, d.V[:, k]; color = c, lw = 2.2, label = nm)
    end
    hline!(pc, [p.Vf[1]]; color = :gray, ls = :dash, lw = 1.2, label = "")
    plot!(pd, h, d.Er[:, 1] .+ d.Er[:, 2]; color = COL_ROAD, lw = 2.4, label = "road (both corridors)")
    plot!(pd, h, d.Et[:, 1] .+ d.Et[:, 2]; color = COL_RAIL, lw = 2.4, ls = :dash, label = "rail (both directions)")
    plt = compose_grid(pa, pb, pc, pd; ncol = 2, figsize = (1250, 880))
    savefig2(plt, "sh_fig2_queue_wait_traffic", outdir)
    return plt
end

"""
Figure 3: the one new behavioural parameter, the patience τp: (a) queue 1→2,
(b) waiting time by arrival hour 1→2, (c) daily rail-eligible trips 1→2 by outcome.
`runs` is a vector of `(τp, p, d)`.
"""
function plot_sh_patience(runs; outdir)
    cols = ["#9ecae1", "#3182bd", "#08306b"]
    pa = panel("(a) Station queue 1→2"; ylabel = "people", legend = :topright, yformatter = thou)
    pb = panel("(b) Waiting time 1→2, by arrival hour"; ylabel = "minutes", legend = false)
    shade_closed!(pa, runs[1].p);  shade_closed!(pb, runs[1].p)
    for (i, r) in enumerate(runs)
        plot!(pa, r.d.hod, r.d.Q[:, 1]; color = cols[i], lw = 2.2, label = "τp = $(r.τp) h")
        plot!(pb, r.d.hod, 60 .* r.d.waitFIFO[:, 1]; color = cols[i], lw = 2.2, label = "")
    end
    names = ["τp=$(r.τp) h" for r in runs]
    boarded = [r.d.daily.rail_pd[1] for r in runs]
    forced  = [r.d.daily.forced_pd[1] for r in runs]
    pc = bar(names, (boarded .+ forced) ./ 1000; color = COL_FORCED, label = "forced onto the road",
             title = "(c) Daily rail-eligible trips 1→2", ylabel = "thousand people / day",
             legend = :topright, bar_width = 0.6, ylims = (0, 1.3 * maximum(boarded .+ forced) / 1000), PLT_KW...)
    bar!(pc, names, boarded ./ 1000; color = COL_NOW, label = "boards the train", bar_width = 0.6)
    plt = compose_row(pa, pb, pc; figsize = (1900, 560))
    savefig2(plt, "sh_fig3_patience", outdir)
    return plt
end

# -----------------------------------------------------------------------------
# Report and data
# -----------------------------------------------------------------------------
function write_sh_report(path, p, d, runs)
    D = d.daily
    open(path, "w") do io
        println(io, "SERVICE-HOURS SIMULATION — baseline parameters, trains run ",
                hhmm(p.hopen), "–", hhmm(p.hclose))
        println(io, "generated: ", Dates.format(Dates.now(), "yyyy-mm-dd HH:MM"))
        println(io, "="^78)
        @printf(io, "gate edge (10–90 %%)      : %.2f h      patience τp : %.2f h      queue give-up νab : %.1f /h\n", p.edge, p.τp, p.νab)
        @printf(io, "train-frequency scale c  : %.3f (1→2)   %.3f (2→1)   [keeps the daily trains of the 24-h schedule]\n", p.cn[1], p.cn[2])
        @printf(io, "periodicity drift        : %.2e     conservation drift : %.2e\n\n", d.drift, d.cons)
        println(io, "DAILY TRAINS AND SEATS (per direction 1→2 / 2→1)")
        @printf(io, "  trains/day   service hours %.1f / %.1f    24-h schedule %.1f / %.1f\n",
                D.trains_pd[1], D.trains_pd[2], D.trains24_pd[1], D.trains24_pd[2])
        @printf(io, "  seats/day    %s / %s\n\n", thou(D.seats_pd[1]), thou(D.seats_pd[2]))
        println(io, "WHAT THE RAIL-ELIGIBLE TRAVELLERS DO (people/day, 1→2 / 2→1)")
        @printf(io, "  desire to travel by rail   %s / %s\n", thou(D.desire_pd[1]), thou(D.desire_pd[2]))
        @printf(io, "  boarded trains             %s / %s\n", thou(D.rail_pd[1]), thou(D.rail_pd[2]))
        @printf(io, "  forced onto the road       %s / %s   (%.1f %% / %.1f %% of the desire)\n",
                thou(D.forced_pd[1]), thou(D.forced_pd[2]),
                100 * D.forced_pd[1] / D.desire_pd[1], 100 * D.forced_pd[2] / D.desire_pd[2])
        @printf(io, "  decide to wait for opening %s / %s\n", thou(D.wait_pd[1]), thou(D.wait_pd[2]))
        @printf(io, "  gave up the queue (by vehicle) %s / %s\n\n", thou(D.gaveup_pd[1]), thou(D.gaveup_pd[2]))
        println(io, "QUEUE AND WAITING (1→2 / 2→1)")
        @printf(io, "  people at the gate at opening   %s / %s\n", thou(D.qopen[1]), thou(D.qopen[2]))
        @printf(io, "  max queue                       %s / %s\n", thou(D.qmax[1]), thou(D.qmax[2]))
        @printf(io, "  queue at midnight               %s / %s\n", thou(D.qmid[1]), thou(D.qmid[2]))
        @printf(io, "  mean wait (people joining queue) %.1f / %.1f min\n", 60 * d.wmean[1], 60 * d.wmean[2])
        @printf(io, "  max wait                         %.1f / %.1f min\n\n", 60 * d.wmax[1], 60 * d.wmax[2])
        println(io, "ROAD AND EMISSIONS")
        @printf(io, "  road person-trips/day   %s / %s\n", thou(D.road_pd[1]), thou(D.road_pd[2]))
        @printf(io, "  min mean speed          %.1f / %.1f mi/h\n", D.vmin[1], D.vmin[2])
        @printf(io, "  CO2 road %s kg/day   rail %s kg/day   total %s kg/day\n\n",
                thou(D.co2_road), thou(D.co2_rail), thou(D.co2_road + D.co2_rail))
        println(io, "PATIENCE SENSITIVITY (1→2): τp  | forced onto road | boarded | mean wait | queue at opening")
        for r in runs
            q = r.d.daily
            @printf(io, "  %4.2f h | %8s | %8s | %5.1f min | %8s\n", r.τp,
                    thou(q.forced_pd[1]), thou(q.rail_pd[1]), 60 * r.d.wmean[1], thou(q.qopen[1]))
        end
    end
end

function write_sh_csv(path, d)
    open(path, "w") do io
        println(io, "hour,G,psi,n12,n21,n24h_12,n24h_21,cap12,cap21,desire12,desire21,now12,now21,wait12,wait21,forced12,forced21,Q12,Q21,T12,T21,wait_fifo12_min,wait_fifo21_min,V12,V21,Eroad12_kgh,Eroad21_kgh,Erail12_kgh,Erail21_kgh")
        for i in eachindex(d.hod)
            @printf(io, "%.3f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%.2f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f\n",
                    d.hod[i], d.G[i], d.ψ[i], d.n[i,1], d.n[i,2], d.n24[i,1], d.n24[i,2], d.cap[i,1], d.cap[i,2],
                    d.desire[i,1], d.desire[i,2], d.now[i,1], d.now[i,2], d.wait[i,1], d.wait[i,2],
                    d.forced[i,1], d.forced[i,2], d.Q[i,1], d.Q[i,2], d.T[i,1], d.T[i,2],
                    60*d.waitFIFO[i,1], 60*d.waitFIFO[i,2], d.V[i,1], d.V[i,2],
                    d.Er[i,1], d.Er[i,2], d.Et[i,1], d.Et[i,2])
        end
    end
end

# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
using Dates
function main_sh(; outdir = OUT_SH, τps = (0.25, 1.0, 3.0))
    mkpath(outdir)
    p   = service_params()
    sol = solve_sh(p);  d = diagnostics_sh(sol, p)
    @printf("service %s–%s, c = (%.3f, %.3f)   wait 1→2 mean %.1f min   forced road %s/%s people/day\n",
            hhmm(p.hopen), hhmm(p.hclose), p.cn[1], p.cn[2], 60 * d.wmean[1],
            thou(d.daily.forced_pd[1]), thou(d.daily.forced_pd[2]))
    runs = map(τps) do τp
        pp = service_params(; τp);  ss = solve_sh(pp)
        (; τp, p = pp, d = diagnostics_sh(ss, pp))
    end
    plot_sh_service(d, p; outdir)
    plot_sh_response(d, p; outdir)
    plot_sh_patience(runs; outdir)
    write_sh_report(joinpath(outdir, "service_hours_report.txt"), p, d, runs)
    write_sh_csv(joinpath(outdir, "service_hours_timeseries.csv"), d)
    @info "service-hours artifacts written" outdir
    return (; p, sol, d, runs)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_sh()
end
