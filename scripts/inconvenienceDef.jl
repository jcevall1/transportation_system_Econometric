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
#      I_k = ∫_T [ Dem_k(t) − B_k(t) ]_+ dt            [person-trips / day]
#
#  Since dQ_k/dt = Dem_k − B_k, the integral is exactly the total RISE of the
#  station queue over the day: the cumulative travellers who wanted a train and
#  did not get one at the moment they wanted it.  Because the model's queue
#  drains later in the day, I measures DEFERRAL, not loss — the companion
#  statistic ∫ Q dt (person-hours queued, Little's-law mean wait) is reported
#  alongside on every panel for exactly that reason.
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
    shortfall(h, dem, brd; tol = 1e-12) -> NamedTuple

Decompose `g(t) = dem(t) − brd(t)` into its maximal positive components and
measure each one.  Returns `(; win, area, g)` where `area = Σ win.area` is the
inconvenience functional `I` and `win` is a vector of NamedTuples:

| field  | meaning                                                      |
|:-------|:-------------------------------------------------------------|
| `t0`   | opening crossing, `g(t0⁻) ≤ 0 < g(t0⁺)`                      |
| `t1`   | closing crossing, `g(t1⁻) > 0 ≥ g(t1⁺)`                      |
| `dur`  | `t1 − t0`, duration of unmet demand [h]                      |
| `area` | `∫_{t0}^{t1} g dt`, trips deferred inside this window         |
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
function shortfall(h::AbstractVector, dem::AbstractVector, brd::AbstractVector;
                   tol = 1e-12)
    g = dem .- brd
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
    inc_panel(S, k, sc) -> Plots.Plot

One direction's demand / boarding pair with the inconvenience region shaded.

Construction notes:

* the band is drawn as `plot(hod, Dem; fillrange = min.(Dem, B))`.  Using the
  **lower envelope** rather than `B` itself makes the band collapse to zero
  thickness wherever boarding meets demand, so no masking or `NaN`-splicing is
  needed and the shaded area is by construction exactly the integration domain;
* each window contributes dotted rules at its crossings `t0`, `t1` (drawn at
  `t0 mod 24` when the window wraps midnight) and a dash-dot rule at the
  centroid `tbar`, labelled in clock time with rotated text so they clear the
  legend;
* the worst instant `tpk` is marked by a capped vertical segment spanning
  `brd(tpk)` to `dem(tpk)`, whose length is the peak shortfall `dpk`.  A marker
  placed on the demand curve would be wrong: `argmax(dem − brd)` precedes
  `argmax(dem)`, because the gap is widest while boarding is still ramping;
* the annotation box carries `I`, the window, the peak shortfall, the centroid
  and the queue-time companion `∫Q dt` with the Little's-law mean wait.
"""
function inc_panel(S, k::Int, sc)
    dem = S.Dem[:, k];  brd = S.B[:, k];  cp = S.cap[:, k];  h = S.hod
    lo  = min.(dem, brd)                                   # lower envelope
    R   = shortfall(h, dem, brd)
    ym  = 1.18 * maximum(dem)
    col = k == 1 ? sc.color : COL_LIGHT
    tag = k == 1 ? "1→2" : "2→1"

    q = panel("$(sc.label): unmet rail demand, $tag";
              ylabel = "people / h", ylims = (0, ym), xticks = 0:2:24,
              legend = :topright)

    # --- the metric: the region {Dem > B} -----------------------------------
    plot!(q, h, dem; fillrange = lo, fillalpha = 0.33, fillcolor = col,
          lw = 0, linealpha = 0,
          label = @sprintf("unmet demand   I = %.0f trips/day", R.area))
    # --- the two curves being compared --------------------------------------
    plot!(q, h, dem; color = :gray35, lw = 2.0, label = "demand  $tag")
    plot!(q, h, brd; color = col,     lw = 2.2, label = "boarding  $tag")
    plot!(q, h, cp;  color = :black,  lw = 1.4, ls = :dash, label = "seat capacity K(t)")

    # --- the support: crossings, worst instant, centroid --------------------
    for w in R.win
        t0d = mod(w.t0, T_DAY);  tbd = mod(w.tbar, T_DAY);  tpd = mod(w.tpk, T_DAY)
        vline!(q, [t0d, w.t1]; color = :gray25, lw = 1.1, ls = :dot,   label = "")
        vline!(q, [tbd];       color = col,     lw = 1.4, ls = :dashdot, label = "")

        # --- the worst instant: mark the GAP, not a point on the demand curve.
        # `tpk` is the argmax of g = dem − brd, which is NOT the argmax of dem:
        # the shortfall peaks while boarding is still ramping, earlier than the
        # demand maximum.  Drawing the vertical segment from brd(tpk) to
        # dem(tpk) puts the indicator where the quantity lives and makes its
        # length on the y axis equal to the reported peak shortfall `dpk`.
        kk = argmin(abs.(h .- tpd))
        plot!(q, [tpd, tpd], [brd[kk], dem[kk]]; color = :black, lw = 1.8, label = "")
        scatter!(q, [tpd, tpd], [brd[kk], dem[kk]]; m = :hline, ms = 6,
                 color = :black, markerstrokewidth = 1.4, label = "")
        # label at the top of the segment, thrown toward the emptier half of the
        # panel so it clears both the legend (upper right) and the summary box
        hal, dx = tpd ≤ 12.0 ? (:left, 0.25) : (:right, -0.25)
        annotate!(q, tpd + dx, dem[kk],
                  text(@sprintf("max %.0f people/h  @ %s", w.dpk, hhmm(w.tpk)),
                       7, :black, hal))

        # --- the support, labelled in clock time alongside each rule ---------
        for (xv, lb, cc) in ((t0d, "t₀ = " * hhmm(w.t0),   :gray25),
                             (w.t1, "t₁ = " * hhmm(w.t1),   :gray25),
                             (tbd,  "t̄ = "  * hhmm(w.tbar), col))
            # anchored at the baseline and growing upward: the band interior is
            # shaded, so text placed mid-height would sit on top of the fill
            annotate!(q, xv + 0.22, 0.02 * ym, text(lb, 7, cc, :left, rotation = 90))
        end
    end

    # --- numeric summary box --------------------------------------------------
    if !isempty(R.win)
        w   = R.win[argmax([ww.area for ww in R.win])]
        Wq  = trapz(h, S.Q[:, k])                       # person-hours queued / day
        mwq = 60 * Wq / max(trapz(h, brd), 1e-12)       # Little's law mean wait [min]
        txt = @sprintf("I = ∫[Dem − B]₊ dt = %.0f trips/day\n[t₀, t₁] = [%s, %s]   (Δ = %s)\npeak shortfall %.0f people/h at %s\ncentroid t̄ = %s\n∫Q dt = %.0f person-h   (mean wait %s)",
                       R.area, hhmm(w.t0), hhmm(w.t1), hmdur(w.dur),
                       w.dpk, hhmm(w.tpk), hhmm(w.tbar), Wq, hmdur(mwq / 60))
        # keep the box clear of the peak: right of it in the morning direction,
        # left of it in the evening direction
        xa, ya, ha = k == 1 ? (23.5, 0.45 * ym, :right) : (0.5, 0.78 * ym, :left)
        annotate!(q, xa, ya, text(txt, 7, :gray20, ha))
    end
    return q, R
end

"""
    plot_inconvenience(results, scen; name = "transit", outdir = OUTDIR,
                       dt = 0.005, alg = Tsit5()) -> NamedTuple

Build and save the **two** single-direction inconvenience figures for the
scenario keyed `name` (the transit-oriented panel of `fig4_rail_performance`
split into its two directions and annotated with the metric):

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
        plot!(q; size = (900, 560), margin = 5Plots.mm, dpi = 200)
        savefig2(q, stem, outdir)
    end

    # --- console table ---------------------------------------------------------
    @printf("\n  %-6s %12s %8s %8s %9s %8s %8s %12s %10s %10s\n",
            "dir", "I[trips]", "t0", "t1", "dur", "tpk", "tbar",
            "peak[ppl/h]", "served[%]", "mean wait")
    for (tag, R, k) in (("1→2", R12, 1), ("2→1", R21, 2))
        sb = trapz(S.hod, S.B[:, k]);  sd = trapz(S.hod, S.Dem[:, k])
        wq = trapz(S.hod, S.Q[:, k]) / max(sb, 1e-12)        # mean wait [h]
        if isempty(R.win)
            @printf("  %-6s %12.0f %8s %8s %9s %8s %8s %12s %10.1f %10s\n",
                    tag, 0.0, "–", "–", "–", "–", "–", "–", 100 * sb / sd, hmdur(wq))
        else
            w = R.win[argmax([ww.area for ww in R.win])]
            @printf("  %-6s %12.0f %8s %8s %9s %8s %8s %12.0f %10.1f %10s\n",
                    tag, R.area, hhmm(w.t0), hhmm(w.t1), hmdur(w.dur),
                    hhmm(w.tpk), hhmm(w.tbar), w.dpk, 100 * sb / sd, hmdur(wq))
        end
    end
    println()
    return (; p12, p21, R12, R21, S)
end