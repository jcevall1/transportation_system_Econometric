# =============================================================================
#  inconvenience.jl — the unmet-rail-demand functional and its two figures
#  ---------------------------------------------------------------------------
#  Adds one post-processing routine (`shortfall`) and one figure builder
#  (`plot_inconvenience`) to the two-patch model.  Nothing here changes the
#  dynamics: the metric is a post-processing map on the state, exactly like the
#  emission observables.
#
#  Metric
#  ------
#      I_k = ∫_T [ Dem_k(t) − K_k(t) ]_+ dt            [people (per day)]
#
#  where K_k(t) = n_k(t) K*_k / M is the SCHEDULED SEAT CAPACITY.  The metric is
#  therefore a property of the timetable against the demand it faces: the trips
#  demanded in excess of the seats the schedule offers at the moment they are
#  demanded.  It does not involve the platform process κ, the queue, or any
#  state variable other than X through Dem, so it is a supply-planning quantity
#  rather than a realised-service one.
#
#  Note that ∫[Dem − K]_+ dt ≠ ∫Dem dt − ∫K dt: the positive part discards the
#  off-peak hours in which seats go unused, which is exactly the point — seats
#  offered at 11:00 cannot carry a traveller who wants to leave at 05:38.  A
#  corridor can run a daily seat surplus and still show a large I.
#
#  The realised boarding B_k = min(κQ_k, K_k) is still drawn on every panel for
#  context, and the queue-time statistics remain available from `diagnostics`,
#  but the shaded area is demand against capacity.
#
#  Dependencies : model.jl (`fluxes`, `solve_scenario`, state indices, T_DAY),
#                 utils.jl (`trapz`), plots.jl (`panel`, `savefig2`, `PLT_KW`)
#  Include order: src/model.jl → src/utils.jl → src/plots.jl → src/inconvenience.jl
#
#  Usage:
#      include("scripts/scenarios.jl")          # defines SCENARIOS, main, …
#      include("src/inconvenience.jl")
#      results = main()
#      plot_inconvenience(results, SCENARIOS; name = "transit", outdir = OUTDIR)
# =============================================================================

@isdefined(fluxes)   || error("inconvenience.jl depends on model.jl")
@isdefined(trapz)    || error("inconvenience.jl depends on utils.jl")
@isdefined(savefig2) || error("inconvenience.jl depends on plots.jl")

const COL_LIGHT = "#74c476"      # lighter tone for the 2→1 direction

# -----------------------------------------------------------------------------
# 0. Clock-time formatting
# -----------------------------------------------------------------------------
"""
    hhmm(t) -> String

Clock time of `t` hours as `"HH:MM"`, rounded to the nearest minute and wrapped
into `[0, 24)`.

Decimal hours are unreadable as times — 22.76 h is 22:46, not "22 h 76" — and
the wrap matters because a window opening before midnight is carried on the
previous day with `t0 < 0` (see `shortfall`).  `mod` handles the negative case,
and the 23:59:30–24:00 band, which rounds to 1440 min, folds back to `00:00`.
"""
function hhmm(t)
    m = round(Int, mod(t, T_DAY) * 60)      # minutes since midnight
    m == 1440 && (m = 0)                     # 23:59:30+ rounds up to midnight
    return @sprintf("%02d:%02d", div(m, 60), mod(m, 60))
end

"""
    hmdur(d) -> String

Duration of `d` hours as `"Xh YYm"`, rounded to the nearest minute.  Used for
window widths `t1 − t0` and for mean waits, which are durations rather than
clock times and so must not be wrapped into the day.
"""
function hmdur(d)
    m = round(Int, d * 60)
    return @sprintf("%dh %02dm", div(m, 60), mod(m, 60))
end

# -----------------------------------------------------------------------------
# 1. The functional and its support
# -----------------------------------------------------------------------------
"""
    shortfall(h, dem, ref; tol = 1e-12) -> NamedTuple

Decompose `g(t) = dem(t) − ref(t)` into its maximal positive components and
measure each one.  Returns `(; win, area, g)` where `area = Σ win.area` is the
inconvenience functional `I` and `win` is a vector of NamedTuples.  `ref` is the
scheduled seat capacity `K(t)` for the metric of this module; the routine itself
is agnostic and will measure demand against any reference curve.

| field  | meaning                                                      |
|:-------|:-------------------------------------------------------------|
| `t0`   | opening crossing, `g(t0⁻) ≤ 0 < g(t0⁺)`                      |
| `t1`   | closing crossing, `g(t1⁻) > 0 ≥ g(t1⁺)`                      |
| `dur`  | `t1 − t0`, duration of unmet demand [h]                      |
| `area` | `∫_{t0}^{t1} g dt`, people deferred inside this window         |
| `tpk`  | `argmax g`, the instant of worst service                      |
| `dpk`  | `max g`, the worst instantaneous shortfall [people/h]         |
| `tbar` | `∫ t g dt / ∫ g dt`, the centroid of the shortfall            |

Crossings are located by linear interpolation between the two bracketing
samples, `t0 = h_{i−1} + Δh·(−g_{i−1})/(g_i − g_{i−1})`, which is second-order
accurate on a uniform grid.  Areas are trapezoidal on the augmented node set
`[t0, h_i … h_j, t1]` with the endpoint values pinned to zero, so the
triangular end caps are integrated exactly rather than truncated at the nearest
sample.

**Midnight wrap.**  The analysis day is one period of a 24-h limit cycle, so a
component touching both ends of the grid is a single window crossing midnight,
not two.  Such a pair is merged, its area and first moment summed, and `t0`
reported on the previous day (negative, i.e. `t0 mod 24` on the plotted axis);
the merged window carries `wrap = true`.

`tbar` is the better scalar for cross-scenario comparison: `tpk` jitters with
the shape of the peak, whereas the centroid moves smoothly under parameter
change.
"""
function shortfall(h::AbstractVector, dem::AbstractVector, ref::AbstractVector;
                   tol = 1e-12)
    g = dem .- ref
    n = length(h)
    W = NamedTuple[]
    i = 1
    while i ≤ n
        if g[i] > tol
            j = i
            while j < n && g[j+1] > tol                   # walk the positive run
                j += 1
            end
            ts = Float64[];  gs = Float64[]
            if i > 1                                       # interpolate the opening
                dg = g[i] - g[i-1]
                t0 = abs(dg) < 1e-300 ? h[i] : h[i-1] + (h[i] - h[i-1]) * (-g[i-1] / dg)
                push!(ts, t0);  push!(gs, 0.0)
            else
                t0 = h[i]
            end
            append!(ts, @view h[i:j]);  append!(gs, @view g[i:j])
            if j < n                                       # interpolate the closing
                dg = g[j] - g[j+1]
                t1 = abs(dg) < 1e-300 ? h[j] : h[j] + (h[j+1] - h[j]) * (g[j] / dg)
                push!(ts, t1);  push!(gs, 0.0)
            else
                t1 = h[j]
            end
            a  = trapz(ts, gs)                             # zeroth moment = area
            m1 = trapz(ts, ts .* gs)                       # first moment  = ∫ t g dt
            k  = argmax(gs)
            push!(W, (t0 = t0, t1 = t1, dur = t1 - t0, area = a,
                      tpk = ts[k], dpk = gs[k],
                      tbar = a > 0 ? m1 / a : (t0 + t1) / 2, wrap = false))
            i = j + 1
        else
            i += 1
        end
    end

    # --- merge the component that wraps midnight (the day is one period) ------
    if length(W) > 1 && W[1].t0 ≤ h[1] + 1e-12 && W[end].t1 ≥ h[end] - 1e-12
        a = W[1];  b = pop!(W)
        tot = a.area + b.area
        m1  = a.area * a.tbar + b.area * (b.tbar - T_DAY)   # shift b to the previous day
        pk  = a.dpk ≥ b.dpk ? (a.dpk, a.tpk) : (b.dpk, b.tpk - T_DAY)
        W[1] = (t0 = b.t0 - T_DAY, t1 = a.t1, dur = a.t1 - (b.t0 - T_DAY),
                area = tot, tpk = pk[2], dpk = pk[1],
                tbar = tot > 0 ? m1 / tot : a.tbar, wrap = true)
    end
    return (; win = W, area = sum(w.area for w in W; init = 0.0), g)
end

"""
    rail_series(p; dt = 0.005, alg = Tsit5()) -> NamedTuple

Re-integrate parameter set `p` and sample the rail block of the final
(post-transient) day on a grid of step `dt`, returning absolute people/h:

    (; hod, Dem, B, cap, Arr, Q)      # hod ∈ [0,24], the rest n × 2 matrices

The default production run uses `saveat = DT = 0.1 h`, which is plenty for the
composite figures but coarse for locating a crossing time; `dt = 0.005 h` (18 s)
puts the interpolation error on `t0`, `t1` at `O(dt²) ≈ 3·10⁻⁵ h`.  Re-solving
rather than interpolating the stored solution avoids relying on dense output,
which `solve_scenario` switches off when `saveat` is supplied.
"""
function rail_series(p; dt = 0.005, alg = Tsit5())
    sol  = solve_scenario(p; alg, saveat = dt)
    tend = sol.t[end]
    idx  = findall(τ -> τ ≥ tend - T_DAY - 1e-9, sol.t)
    hod  = sol.t[idx] .- (tend - T_DAY)
    n    = length(idx)
    Dem = zeros(n, 2);  B = zeros(n, 2);  cap = zeros(n, 2)
    Arr = zeros(n, 2);  Q = zeros(n, 2)
    for (s, i) in enumerate(idx)
        f = fluxes(sol.u[i], p)
        for k in 1:2
            Dem[s, k] = f.Dem[k] * p.M;  B[s, k]   = f.B[k]   * p.M
            cap[s, k] = f.cap[k] * p.M;  Arr[s, k] = f.Arr[k] * p.M
        end
        Q[s, 1] = sol.u[i][iQ12] * p.M;  Q[s, 2] = sol.u[i][iQ21] * p.M
    end
    return (; hod, Dem, B, cap, Arr, Q)
end

# -----------------------------------------------------------------------------
# 2. The figure
# -----------------------------------------------------------------------------
"""
    inc_panel(S, k, sc; ymax = nothing, legend = :topright, compact = false) -> (Plots.Plot, shortfall)

One direction's rail demand against the scheduled seat capacity, with the
region `{Dem > K}` shaded.  The shaded area is the inconvenience `I`
[number of people per day]: travellers who want to leave when every seat is taken, so
they join the platform queue and wait for a later train.

Only the essentials are drawn: demand, seat capacity K(t) and the shaded
unmet demand, whose legend entry carries the value of `I`.  The band is plotted
as `fillrange = min(Dem, K)`, so it has zero thickness wherever capacity meets
demand and its area is exactly the integration domain of `shortfall`.

`compact = true` (used by the all-scenario figure) writes `I` in the panel corner
and shows the legend only where `showlegend = true`.
"""
function inc_panel(S, k::Int, sc; ymax = nothing, legend = :topright, compact = false,
                   showlegend = false)
    dem = S.Dem[:, k];  cp = S.cap[:, k];  h = S.hod
    lo  = min.(dem, cp)                                    # lower envelope
    R   = shortfall(h, dem, cp)                            # demand vs CAPACITY
    ym  = ymax === nothing ? 1.30 * maximum(dem) : ymax
    col = (k == 1 || compact) ? sc.color : COL_LIGHT      # compact: one colour per scenario
    tag = k == 1 ? "1→2" : "2→1"

    ttl = compact ? "$(sc.short), $tag" : "$(sc.label): rail $tag"
    q = panel(ttl; ylabel = "people / h", ylims = (0, ym), xticks = 0:4:24,
              legend = compact ? (showlegend ? :right : false) : legend)

    plot!(q, h, dem; fillrange = lo, fillalpha = 0.35, fillcolor = col,
          lw = 0, linealpha = 0,
          label = compact ? "unmet demand" :
                  @sprintf("unmet demand (waits in queue), I = %s people",
                           replace(@sprintf("%.0f", R.area), r"(?<=\d)(?=(\d{3})+$)" => ",")))
    plot!(q, h, dem; color = :gray35, lw = 2.4, label = "demand")
    plot!(q, h, cp;  color = :black,  lw = 2.0, ls = :dash, label = "seat capacity")

    if compact
        xa, ha = k == 1 ? (23.5, :right) : (0.5, :left)
        annotate!(q, xa, 0.93 * ym,
                  text(@sprintf("I = %s", replace(@sprintf("%.0f", R.area), r"(?<=\d)(?=(\d{3})+$)" => ",")),
                       12, :gray20, ha))
    end
    return q, R
end

"""
    plot_inconvenience(results, scen; name = "transit", outdir = OUTDIR,
                       dt = 0.005, alg = Tsit5()) -> NamedTuple

Build and save the **two** single-direction inconvenience figures for the
scenario keyed `name` (the corresponding panel of `fig4_rail_performance` split
into its two directions, reduced to demand, seat capacity and the shaded unmet demand):

* `outdir/fig_<name>_rail_12.{png,pdf}` — rail 1 → 2 (morning peak)
* `outdir/fig_<name>_rail_21.{png,pdf}` — rail 2 → 1 (evening peak)

Returns `(; p12, p21, R12, R21, S)` with the `shortfall` results, so the
numbers go straight into a table: `R12.area`, `R12.win[1].t0`, and so on.
A summary table is printed to stdout, with every instant as `HH:MM` and every
duration as `Xh YYm`, both rounded to the nearest minute.
"""
function plot_inconvenience(results, scen; name = "transit", outdir = OUTDIR,
                            dt = 0.005, alg = Tsit5())
    mkpath(outdir)
    sc = scen[findfirst(s -> s.name == name, scen)]
    p  = results[name].p
    S  = rail_series(p; dt, alg)                       # refined final-day sampling

    p12, R12 = inc_panel(S, 1, sc)
    p21, R21 = inc_panel(S, 2, sc)
    for (q, stem) in ((p12, "fig_$(name)_rail_12"), (p21, "fig_$(name)_rail_21"))
        plot!(q; size = (1000, 600), margin = 5Plots.mm, dpi = 200)
        savefig2(q, stem, outdir)
    end

    # --- console table ---------------------------------------------------------
    @printf("\n  %-6s %12s %8s %8s %9s %8s %8s %12s %10s %8s\n",
            "dir", "I[people]", "t0", "t1", "dur", "tpk", "tbar",
            "peak[ppl/h]", "seats/day", "seats/dem")
    for (tag, R, k) in (("1→2", R12, 1), ("2→1", R21, 2))
        sk = trapz(S.hod, S.cap[:, k])                   # scheduled seats / day
        sd = trapz(S.hod, S.Dem[:, k])                   # trips demanded / day
        if isempty(R.win)
            @printf("  %-6s %12.0f %8s %8s %9s %8s %8s %12s %10.0f %7.0f%%\n",
                    tag, 0.0, "–", "–", "–", "–", "–", "–", sk, 100 * sk / sd)
        else
            w = R.win[argmax([ww.area for ww in R.win])]
            @printf("  %-6s %12.0f %8s %8s %9s %8s %8s %12.0f %10.0f %7.0f%%\n",
                    tag, R.area, hhmm(w.t0), hhmm(w.t1), hmdur(w.dur),
                    hhmm(w.tpk), hhmm(w.tbar), w.dpk, sk, 100 * sk / sd)
        end
    end
    println()
    return (; p12, p21, R12, R21, S)
end

"""
    plot_inconvenience_scenarios(scen; outdir = OUTDIR, dt = 0.005, alg = Tsit5())
        -> NamedTuple

Inconvenience degree for every scenario on one figure: rows are the directions
(1→2, 2→1), columns the scenarios, each panel showing rail demand, seat capacity
and the shaded unmet demand with its value `I` [number of people].  The y-axis
is shared along a row so the panel sizes are comparable across scenarios.
Saved as `outdir/fig_inconvenience_scenarios.{png,pdf}`; returns
`(; plt, I)` with `I[name] = (I12, I21)`.
"""
function plot_inconvenience_scenarios(scen; outdir = OUTDIR, dt = 0.005, alg = Tsit5())
    mkpath(outdir)
    S = Dict(sc.name => rail_series(merge(base_params(), sc.ovr); dt, alg) for sc in scen)
    ymax = [1.12 * maximum(maximum(S[sc.name].Dem[:, k]) for sc in scen) for k in 1:2]
    ps = Any[];  I = Dict{String, NTuple{2, Float64}}()
    jleg = argmin([maximum(S[sc.name].Dem) for sc in scen])     # emptiest panel hosts the legend
    for k in 1:2, (j, sc) in enumerate(scen)
        q, R = inc_panel(S[sc.name], k, sc; ymax = ymax[k], compact = true,
                         showlegend = (k == 1 && j == jleg))
        j > 1 && plot!(q; ylabel = "")                       # one y-label per row
        push!(ps, q)
        I[sc.name] = k == 1 ? (R.area, get(I, sc.name, (0.0, 0.0))[2]) :
                              (get(I, sc.name, (0.0, 0.0))[1], R.area)
    end
    plt = plot(ps...; layout = (2, length(scen)), size = (520 * length(scen), 900),
               left_margin = 14Plots.mm, bottom_margin = 8Plots.mm,
               top_margin = 3Plots.mm, right_margin = 4Plots.mm, dpi = 180)
    savefig2(plt, "fig_inconvenience_scenarios", outdir)
    return (; plt, I)
end

"""
    plot_inconvenience_concept(scen; name = "baseline", k = 2, outdir = OUTDIR,
                               dt = 0.005, alg = Tsit5()) -> NamedTuple

Explanatory figure for the inconvenience degree, one direction (default: baseline
parameters, patch 2→1). The title deliberately does not name the scenario.
It shows rail demand against scheduled seat capacity and annotates every
quantity of `shortfall`:

* the shaded area is `I = ∫[Dem − K]₊ dt` [number of people per day], the travellers who
  want to leave when no seat is free and wait for a later train;
* `t₀`, `t₁`: the two instants at which demand crosses the seat capacity
  (dotted rules, marked on the capacity curve);
* `Δ = t₁ − t₀`: the length of the window (arrow below the axis);
* the vertical bracket at the worst instant: the maximum deficit [people/h].

Saved as `outdir/fig_inconvenience_concept.{png,pdf}`; returns `(; plt, R, S)`.
"""
function plot_inconvenience_concept(scen; name = "baseline", k = 2, outdir = OUTDIR,
                                    dt = 0.005, alg = Tsit5())
    mkpath(outdir)
    sc  = scen[findfirst(s -> s.name == name, scen)]
    S   = rail_series(merge(base_params(), sc.ovr); dt, alg)
    h   = S.hod;  dem = S.Dem[:, k];  cp = S.cap[:, k]
    R   = shortfall(h, dem, cp)
    w   = R.win[argmax([ww.area for ww in R.win])]
    col = sc.color;  tag = k == 1 ? "1→2" : "2→1"
    ym  = 1.55 * maximum(dem);  y0 = -0.14 * ym
    at(t) = cp[argmin(abs.(h .- mod(t, T_DAY)))]                  # K at a given hour
    fmt(x) = replace(@sprintf("%.0f", x), r"(?<=\d)(?=(\d{3})+$)" => ",")

    ystep = ym > 12_000 ? 5000 : 2500
    yt    = collect(0:ystep:floor(Int, ym))
    q = panel("Inconvenience degree, rail $tag";
              ylabel = "people / h", ylims = (y0, ym),
              yticks = (yt, fmt.(yt)),
              xticks = 0:2:24, legend = :topright)

    plot!(q, h, dem; fillrange = min.(dem, cp), fillalpha = 0.35, fillcolor = col,
          lw = 0, linealpha = 0,
          label = "unmet demand:  I = $(fmt(R.area)) people")
    plot!(q, h, dem; color = :gray35, lw = 2.4, label = "demand")
    plot!(q, h, cp;  color = :black,  lw = 2.0, ls = :dash, label = "seat capacity")

    # --- the two crossings and the window ---------------------------------------
    ya = -0.05 * ym                                              # window arrow level
    for t in (w.t0, w.t1)
        td = mod(t, T_DAY)
        plot!(q, [td, td], [ya, 0.42 * ym]; color = :gray25, lw = 1.1, ls = :dot, label = "")
        scatter!(q, [td], [at(t)]; color = :black, ms = 6, label = "")
    end
    plot!(q, [mod(w.t0, T_DAY), w.t1], [ya, ya]; color = :gray25, lw = 1.6,
          arrow = (:closed, :both), label = "")
    annotate!(q, (mod(w.t0, T_DAY) + w.t1) / 2, -0.105 * ym,
              text("window Δ = $(hmdur(w.dur))", 11, :gray20, :center))
    annotate!(q, mod(w.t0, T_DAY) - 0.2, 0.42 * ym,
              text("t₀ = $(hhmm(w.t0))\ndemand exceeds\nseat capacity", 11, :gray20, :right))
    annotate!(q, w.t1 + 0.2, 0.42 * ym,
              text("t₁ = $(hhmm(w.t1))\nseats catch up\nwith demand", 11, :gray20, :left))

    # --- the maximum deficit -----------------------------------------------------
    tp = mod(w.tpk, T_DAY);  kk = argmin(abs.(h .- tp))
    plot!(q, [tp, tp], [cp[kk], dem[kk]]; color = :black, lw = 2.0, label = "")
    scatter!(q, [tp, tp], [cp[kk], dem[kk]]; m = :hline, ms = 7, color = :black,
             markerstrokewidth = 1.6, label = "")
    annotate!(q, tp - 0.3, 0.77 * ym,
              text("max deficit\n$(fmt(w.dpk)) people/h\nat $(hhmm(w.tpk))", 11, :black, :right))

    # --- definition ------------------------------------------------------------------
    annotate!(q, 0.4, 0.80 * ym,
              text("Inconvenience degree I\n\nSeats are scheduled in advance.\nWhen demand exceeds seat capacity,\nthe extra travellers cannot board\nand queue for a later train.\n\nI = ∫ [Dem − K]₊ dt  =  shaded area\n= number of people who wait",
                   11, :gray15, :left, :top))

    plot!(q; size = (1150, 700), left_margin = 6Plots.mm, bottom_margin = 5Plots.mm,
          right_margin = 4Plots.mm, dpi = 200)
    savefig2(q, "fig_inconvenience_concept", outdir)
    return (; plt = q, R, S)
end
