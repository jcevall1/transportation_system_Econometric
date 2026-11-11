# =============================================================================
#  utils.jl — post-processing utilities for the two-patch traffic model
#  ---------------------------------------------------------------------------
#  Numerics (`trapz`, `mstat`), econometrics (`elasticity` via pseudo-inverse),
#  Cobb–Douglas welfare features (`utility_features`), the solution
#  post-processor `diagnostics(sol, p)`, pooled / cross-scenario regressions,
#  and the CSV / text-report writers.  Nothing here touches Plots.jl.
#
#  Dependencies : model.jl (for `fluxes`, state indices, `T_DAY`, `base_params`),
#                 LinearAlgebra, Statistics, DelimitedFiles, Printf, Dates
#  Include order: src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl
#
#  Conventions: `results` is a `Dict{String,Any}` keyed by scenario name whose
#  values are `(; name, label, p, sol, diag, nf, naccept, retcode)`; `scen` is
#  the ordered vector of scenario NamedTuples (see scenarios.jl) and fixes the
#  row / series order of every exported product.
# =============================================================================

using LinearAlgebra, Statistics, DelimitedFiles, Printf, Dates

@isdefined(fluxes) || error("utils.jl depends on model.jl: include(\"model.jl\") first")

# -----------------------------------------------------------------------------
# 1. Numerics
# -----------------------------------------------------------------------------
"""
    trapz(t, f) -> Real

Composite trapezoidal rule ∫ f dt over the sample points `t` (non-uniform
spacing allowed).
"""
trapz(t, f) = sum((t[i+1] - t[i]) * (f[i+1] + f[i]) for i in 1:length(t)-1) / 2

"""
    mstat(x) -> NamedTuple

Summary statistics `(; mean, std, min, max)` of a sample vector (sample
standard deviation with Bessel's correction).
"""
mstat(x) = (; mean = mean(x), std = std(x), min = minimum(x), max = maximum(x))

# -----------------------------------------------------------------------------
# 2. Econometrics
# -----------------------------------------------------------------------------
"""
    elasticity(X, y) -> NamedTuple

Ordinary least squares through the Moore–Penrose pseudo-inverse,

    b = X⁺ y = (XᵀX)⁻¹ Xᵀ y   (full column rank; minimum-norm solution otherwise).

When `X = [1  ln x]` and `y = ln z` the slope `b[2]` is the (average) elasticity
d ln z / d ln x.  Returns `(; b, r2, n, cond)` with the coefficient of
determination R² = 1 − SS_res / SS_tot and the design-matrix condition number.
"""
function elasticity(X::AbstractMatrix, y::AbstractVector)
    b    = pinv(X) * y
    yhat = X * b
    ss   = sum(abs2, y .- mean(y))
    r2   = ss > 0 ? 1 - sum(abs2, y .- yhat) / ss : NaN
    return (; b, r2, n = length(y), cond = cond(X))
end

"""
    utility_features(x, y; alpha = 0.5) -> NamedTuple

Cobb–Douglas welfare index over two policy "goods",

    U(x, y) = x^α y^(1−α),   0 < α < 1,

with `x` mobility (completed person-trips per capita per day) and `y`
environmental quality (inverse per-capita CO2, capita·day/kg).  Returns

    u   = U
    mux = ∂U/∂x = α U / x                      marginal utility of mobility
    muy = ∂U/∂y = (1 − α) U / y                marginal utility of clean air
    mrs = mux / muy = α y / ((1 − α) x)        marginal rate of substitution (|dy/dx| along an indifference curve)
    uxx = ∂²U/∂x² = α(α − 1) U / x² ≤ 0        diminishing marginal utility
    uyy = ∂²U/∂y² = −α(1 − α) U / y² ≤ 0
    uxy = ∂²U/∂x∂y = α(1 − α) U / (x y) ≥ 0    the goods are complements
    ex  = (x/U) ∂U/∂x = α,  ey = (y/U) ∂U/∂y = 1 − α   constant utility elasticities

Every expression is broadcast, so scalar, vector or grid inputs (e.g. `xs'` and
`ys` for an indifference map) are all accepted.
"""
function utility_features(x, y; alpha = 0.5)
    a   = alpha
    u   = x .^ a .* y .^ (1 - a)                 # Cobb–Douglas index
    mux = a .* u ./ x                            # ∂U/∂x
    muy = (1 - a) .* u ./ y                      # ∂U/∂y
    mrs = mux ./ muy                             # MRS_xy = α y / ((1 − α) x)
    uxx = a * (a - 1) .* u ./ x .^ 2             # ∂²U/∂x²
    uyy = (1 - a) * (-a) .* u ./ y .^ 2          # ∂²U/∂y²
    uxy = a * (1 - a) .* u ./ (x .* y)           # ∂²U/∂x∂y
    ex  = x .* mux ./ u                          # = α   (elasticity identity)
    ey  = y .* muy ./ u                          # = 1 − α
    return (; u, mux, muy, mrs, uxx, uyy, uxy, ex, ey)
end

# -----------------------------------------------------------------------------
# 3. Diagnostics
# -----------------------------------------------------------------------------
"""
    diagnostics(sol, p; window = T_DAY, alpha = 0.5) -> NamedTuple

Post-process a solved `ODEProblem`.  The analysis window is the final `window`
hours (post-transient day); conservation drift is evaluated over the whole run.

Time series (n × 2 matrices, columns = directions 1→2, 2→1; `X`, `P` columns =
patches): `P, C, X, Q, T, V, Er, Et, Dem, B, Arr, cap, D, A, gro, gtr, ntr`,
plus totals `Ctot`, `Ertot`, `Ettot` [kg/h] and the vehicle-weighted speed
`Vbar = Σ C_k V_k / Σ C_k`.

`daily`: trapezoidal daily totals — road / rail / total CO2 [kg], per-capita
CO2 `epc`, completed person-trips per capita (road = ∫ Σ ϑ_k A_k, rail =
∫ Σ Arr_k), realised rail share, vehicle-miles travelled `VMT`, mean / minimum
speeds, space-mean speed `Vw`, maximum queue [people], Little's-law mean
platform wait `Wq = 60 · mean(Q)/mean(B)` [min], the fraction of the day with
rail demand above seat capacity `bind`, and the fraction of the day in which
departures are vehicle-limited `vlim`.

`stats`: `mstat` summaries of key series and corr(Vbar, Ertot).
`elas`: within-scenario log–log regression elasticities of road CO2 and of
speed with respect to corridor occupancy (via `elasticity`).
`util`: Cobb–Douglas features of (x = trips, y = 1/epc) via `utility_features`.
`drift`: invariant drift series and maxima, clock radius error, minimum state.
"""
function diagnostics(sol, p; window = T_DAY, alpha = 0.5)
    tend = sol.t[end]
    idx  = findall(τ -> τ ≥ tend - window - 1e-9, sol.t)   # final-day samples
    t    = sol.t[idx]
    hod  = t .- (tend - window)                              # hour of day ∈ [0, 24]
    n    = length(t)
    Y    = reduce(hcat, sol.u[idx])                          # NSTATE × n

    # --- state blocks as n × 2 matrices ----------------------------------------
    P = permutedims(Y[[iP1, iP2], :]);    C = permutedims(Y[[iC12, iC21], :])
    X = permutedims(Y[[iX1, iX2], :]);    Q = permutedims(Y[[iQ12, iQ21], :])
    T = permutedims(Y[[iT12, iT21], :])

    # --- flux / observable time series (re-evaluated from the shared `fluxes`) ---
    V   = zeros(n, 2);  Er  = zeros(n, 2);  Et  = zeros(n, 2)
    Dem = zeros(n, 2);  B   = zeros(n, 2);  Arr = zeros(n, 2);  cap = zeros(n, 2)
    D   = zeros(n, 2);  A   = zeros(n, 2)
    gro = zeros(n, 2);  gtr = zeros(n, 2);  ntr = zeros(n, 2)
    ϑ   = p.θ .* (p.Nveh / p.M)
    for (s, i) in enumerate(idx)
        f = fluxes(sol.u[i], p)
        for k in 1:2
            V[s, k]   = f.V[k];    Er[s, k]  = f.Er[k];   Et[s, k]  = f.Et[k]
            Dem[s, k] = f.Dem[k];  B[s, k]   = f.B[k];    Arr[s, k] = f.Arr[k]
            cap[s, k] = f.cap[k];  D[s, k]   = f.D[k];    A[s, k]   = f.A[k]
            gro[s, k] = f.gro[k];  gtr[s, k] = f.gtr[k];  ntr[s, k] = f.ntr[k]
        end
    end
    Ctot  = vec(sum(C, dims = 2))                            # vehicles on the road [fleet fraction]
    Ertot = vec(sum(Er, dims = 2)) ./ 1e3                    # road CO2 [kg/h]
    Ettot = vec(sum(Et, dims = 2)) ./ 1e3                    # rail CO2 [kg/h]
    CV    = C[:, 1] .* V[:, 1] .+ C[:, 2] .* V[:, 2]          # Σ C_k V_k  (∝ vehicle-miles / h)
    Vbar  = CV ./ max.(Ctot, 1e-12)                          # vehicle-weighted mean speed [mi/h]

    # --- daily totals and operational metrics ----------------------------------
    Eroad      = trapz(t, Ertot);  Erail = trapz(t, Ettot);  Etot = Eroad + Erail   # [kg/day]
    epc        = Etot / p.M                                                           # [kg/capita/day]
    trips_road = trapz(t, ϑ[1] .* A[:, 1] .+ ϑ[2] .* A[:, 2])                         # person-trips / capita
    trips_rail = trapz(t, Arr[:, 1] .+ Arr[:, 2])
    trips      = trips_road + trips_rail
    VMT        = p.Nveh * trapz(t, CV)                                                # [veh-mi/day]
    Vw         = trapz(t, CV) / trapz(t, Ctot)                                        # space-mean speed [mi/h]
    Vmean      = ntuple(k -> mean(V[:, k]), 2)
    Vmin       = ntuple(k -> minimum(V[:, k]), 2)
    Qmax       = maximum(Q) * p.M                                                     # [people]
    Wq         = ntuple(k -> 60 * mean(Q[:, k]) / max(mean(B[:, k]), 1e-12), 2)        # Little's law [min]
    bind       = ntuple(k -> mean(Dem[:, k] .> cap[:, k]), 2)                          # capacity-bound fraction
    vlim       = ntuple(k -> mean(P[:, k] .< p.ρroad[k] .* X[:, k] ./ ϑ[k]), 2)         # vehicle-limited fraction
    daily = (; Eroad, Erail, Etot, epc, trips, trips_road, trips_rail,
               share_rail = trips_rail / trips, VMT, Vw, Vmean, Vmin, Qmax, Wq, bind, vlim)

    # --- statistical reductions over the day -----------------------------------
    stats = (; V12 = mstat(V[:, 1]), V21 = mstat(V[:, 2]), Vbar = mstat(Vbar), Ctot = mstat(Ctot),
               Ertot = mstat(Ertot), Ettot = mstat(Ettot),
               Qtot = mstat(vec(sum(Q, dims = 2)) .* p.M), Ttot = mstat(vec(sum(T, dims = 2)) .* p.M),
               X1 = mstat(X[:, 1]), corrVE = cor(Vbar, Ertot))      # speed–emission correlation (< 0)

    # --- within-scenario regression elasticities: ln E = b0 + b1 ln C ----------
    lc   = log.(max.(Ctot, 1e-12))
    lE   = log.(Ertot)
    Xd   = hcat(ones(n), lc)
    eEC  = elasticity(Xd, lE)                 # d ln(road CO2) / d ln(occupancy) ≈ 1 − (1−η) β C̄
    eVC  = elasticity(Xd, log.(Vbar))         # d ln(speed)    / d ln(occupancy) ≈ −β C̄
    elas = (; e_EC = eEC.b[2], r2_EC = eEC.r2, e_VC = eVC.b[2], r2_VC = eVC.r2, lc, lE)

    # --- welfare features of the scenario point (x, y) -------------------------
    util = utility_features(trips, 1 / epc; alpha)

    # --- conservation / structural checks over the full run --------------------
    Yf = reduce(hcat, sol.u)
    Ip = vec(sum(Yf[[iX1, iX2, iQ12, iQ21, iT12, iT21], :], dims = 1)) .+
         ϑ[1] .* Yf[iC12, :] .+ ϑ[2] .* Yf[iC21, :]                    # people invariant
    Iv = vec(sum(Yf[[iP1, iP2, iC12, iC21], :], dims = 1))              # fleet invariant
    r  = hypot.(Yf[iU, :], Yf[iV, :])                                   # clock radius
    drift = (; tfull = sol.t, people = Ip .- Ip[1], vehicles = Iv .- Iv[1],
               max_people = maximum(abs, Ip .- Ip[1]), max_vehicles = maximum(abs, Iv .- Iv[1]),
               max_clock = maximum(abs, r .- 1), ymin = minimum(Yf[1:10, :]))

    return (; t, hod, Y, P, C, X, Q, T, V, Er, Et, Dem, B, Arr, cap, D, A, gro, gtr, ntr,
              Ctot, Vbar, Ertot, Ettot, daily, stats, elas, util, drift)
end

"""
    pooled_elasticity(results, scen) -> NamedTuple

Pooled (all scenarios stacked) log–log regression of hourly road CO2 on
corridor occupancy, ln E = b0 + b1 ln C, via `elasticity`.  Returns the fit and
the pooled samples `lc`, `lE`.
"""
function pooled_elasticity(results, scen)
    lc  = reduce(vcat, [results[sc.name].diag.elas.lc for sc in scen])
    lE  = reduce(vcat, [results[sc.name].diag.elas.lE for sc in scen])
    fit = elasticity(hcat(ones(length(lc)), lc), lE)
    return (; fit.b, fit.r2, fit.n, lc, lE)
end

"""
    cross_elasticity(results, scen) -> NamedTuple

Cross-scenario regression of daily total CO2 on the scenario drivers,

    ln E_daily = b0 + b1 ln ρroad + b2 ln Δroad,

so `b1`, `b2` are elasticities of daily emissions with respect to the
road-eligible share and the peak road trip-generation rate.  With four
scenarios and three coefficients this is a one-degree-of-freedom least-squares
fit — indicative only; the condition number is reported alongside.
"""
function cross_elasticity(results, scen)
    ρr  = [results[sc.name].p.ρroad[1]     for sc in scen]
    Δr  = [results[sc.name].p.Δroad[1]     for sc in scen]
    E   = [results[sc.name].diag.daily.Etot for sc in scen]
    X   = hcat(ones(length(E)), log.(ρr), log.(Δr))
    fit = elasticity(X, log.(E))
    return (; names = ["intercept", "ln_rho_road", "ln_delta_road"], fit.b, fit.r2, fit.n, fit.cond)
end

# -----------------------------------------------------------------------------
# 4. Export: CSV tables and text report
# -----------------------------------------------------------------------------
"""
    export_csv(results, scen; outdir)

Write four CSV products with `writedlm` into `outdir`:
`scenario_comparison.csv` (one row per scenario: daily totals, operational and
welfare metrics, elasticities, drift, solver counters), `timeseries_stats.csv`
(long format mean/std/min/max of key series), `elasticities.csv` (within,
pooled and cross-scenario regressions) and `timeseries_<name>.csv` (full
analysis-day state and flux series per scenario).
"""
function export_csv(results, scen; outdir)
    # ---- 1. scenario comparison ------------------------------------------------
    hdr = ["scenario", "label", "E_road_kg_day", "E_rail_kg_day", "E_total_kg_day",
           "E_per_capita_kg_day", "trips_per_capita", "trips_road_pc", "trips_rail_pc",
           "rail_share", "VMT_veh_mi_day", "Vmean12_mih", "Vmean21_mih", "Vmin12_mih",
           "Vmin21_mih", "Vspace_mih", "Qmax_people", "Wq12_min", "Wq21_min",
           "cap_bind_frac12", "veh_limited_frac21", "U", "mux", "muy", "mrs",
           "e_EC", "e_VC", "drift_people", "drift_vehicles", "nf", "naccept"]
    rows = Matrix{Any}(undef, length(scen), length(hdr))
    for (i, sc) in enumerate(scen)
        r = results[sc.name];  d = r.diag.daily;  u = r.diag.util;  e = r.diag.elas;  dr = r.diag.drift
        rows[i, :] = Any[sc.name, sc.label, d.Eroad, d.Erail, d.Etot,
                         d.epc, d.trips, d.trips_road, d.trips_rail,
                         d.share_rail, d.VMT, d.Vmean[1], d.Vmean[2], d.Vmin[1],
                         d.Vmin[2], d.Vw, d.Qmax, d.Wq[1], d.Wq[2],
                         d.bind[1], d.vlim[2], u.u, u.mux, u.muy, u.mrs,
                         e.e_EC, e.e_VC, dr.max_people, dr.max_vehicles, r.nf, r.naccept]
    end
    open(joinpath(outdir, "scenario_comparison.csv"), "w") do io
        writedlm(io, permutedims(hdr), ',')
        writedlm(io, rows, ',')
    end

    # ---- 2. time-series statistics (long format) ------------------------------
    hdr2 = ["scenario", "variable", "mean", "std", "min", "max"]
    recs = Vector{Any}[]
    for sc in scen
        st = results[sc.name].diag.stats
        for k in (:V12, :V21, :Vbar, :Ctot, :Ertot, :Ettot, :Qtot, :Ttot, :X1)
            s = st[k]
            push!(recs, Any[sc.name, String(k), s.mean, s.std, s.min, s.max])
        end
        push!(recs, Any[sc.name, "corr_Vbar_Ertot", st.corrVE, NaN, NaN, NaN])
    end
    open(joinpath(outdir, "timeseries_stats.csv"), "w") do io
        writedlm(io, permutedims(hdr2), ',')
        writedlm(io, permutedims(reduce(hcat, recs)), ',')
    end

    # ---- 3. elasticities --------------------------------------------------------
    pe = pooled_elasticity(results, scen);  ce = cross_elasticity(results, scen)
    hdr3  = ["model", "coefficient", "value", "r2", "n", "cond"]
    recs3 = Vector{Any}[]
    for sc in scen
        e = results[sc.name].diag.elas
        push!(recs3, Any["within:" * sc.name, "dlnE_dlnC", e.e_EC, e.r2_EC, length(e.lc), NaN])
        push!(recs3, Any["within:" * sc.name, "dlnV_dlnC", e.e_VC, e.r2_VC, length(e.lc), NaN])
    end
    push!(recs3, Any["pooled", "dlnE_dlnC", pe.b[2], pe.r2, pe.n, NaN])
    for (nm, b) in zip(ce.names, ce.b)
        push!(recs3, Any["cross-scenario:lnE_daily", nm, b, ce.r2, ce.n, ce.cond])
    end
    open(joinpath(outdir, "elasticities.csv"), "w") do io
        writedlm(io, permutedims(hdr3), ',')
        writedlm(io, permutedims(reduce(hcat, recs3)), ',')
    end

    # ---- 4. full analysis-day time series per scenario -------------------------
    hdr4 = vcat(["t_h", "hour"], STATE_NAMES,
                ["V12_mih", "V21_mih", "Er12_g_h", "Er21_g_h", "Et12_g_h", "Et21_g_h",
                 "Dem12", "Dem21", "B12", "B21", "Arr12", "Arr21", "cap12", "cap21",
                 "n12", "n21", "groad12", "groad21"])
    for sc in scen
        d    = results[sc.name].diag
        mat4 = hcat(d.t, d.hod, permutedims(d.Y), d.V, d.Er, d.Et, d.Dem, d.B, d.Arr, d.cap, d.ntr, d.gro)
        open(joinpath(outdir, "timeseries_" * sc.name * ".csv"), "w") do io
            writedlm(io, permutedims(hdr4), ',')
            writedlm(io, mat4, ',')
        end
    end
    return nothing
end

"""
    write_report(results, scen; outdir, base = base_params())

Write `outdir/model_report.txt` with standard I/O: model properties (state
map, equations, invariants, solver settings), per-scenario parameter overrides
relative to `base` and metrics, cross-scenario comparison table, regression
elasticities and the conservation check.
"""
function write_report(results, scen; outdir, base = base_params())
    pe = pooled_elasticity(results, scen);  ce = cross_elasticity(results, scen)
    open(joinpath(outdir, "model_report.txt"), "w") do io
        println(io, "="^78)
        println(io, "Two-patch dynamic traffic / air-pollution model with road and rail")
        println(io, "generated ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), "  |  Julia ", VERSION)
        println(io, "="^78)
        println(io, "\nMODEL PROPERTIES")
        println(io, "  state vector (", NSTATE, "): ", join(STATE_NAMES, ", "))
        println(io, "  vehicles in fleet fractions, people in population fractions; clock (u, v) on the unit circle")
        println(io, "  dP_o/dt = A_k' - D_k            dC_k/dt = D_k - A_k")
        println(io, "  dX_o/dt = th_k' A_k' - th_k D_k + Arr_k' - Dem_k")
        println(io, "  dQ_k/dt = Dem_k - B_k           dT_k/dt = B_k - Arr_k")
        println(io, "  du/dt = u(1-r^2) - W v          dv/dt = v(1-r^2) + W u,   W = 2 pi / 24 h")
        println(io, "  D = groad(u,v) exp(-a b C) min(P_o, rho X_o / th),  A = mu C exp(-b C),  mu = Vf / L")
        println(io, "  Dem = gtrain(u,v) rho_train X_o,  B = min(kappa Q, n K*/M),  Arr = mutr T")
        println(io, "  E_road = e0 L mu Nveh C exp(-(1-eta) b C),  E_rail = erail Lrail n(u,v)")
        println(io, "  invariants: P1+P2+C12+C21 = 1,  X1+X2+Q12+Q21+T12+T21+th12 C12+th21 C21 = 1")
        println(io, "  integration: ", NDAYS, " days, saveat = ", DT, " h, reltol 1e-8, abstol 1e-10; analysis window = final 24 h")

        println(io, "\nBASELINE PARAMETERS")
        for (k, v) in pairs(base)
            println(io, "  ", rpad(String(k), 8), " = ", v)
        end

        for sc in scen
            r = results[sc.name];  d = r.diag.daily;  u = r.diag.util;  e = r.diag.elas;  dr = r.diag.drift
            println(io, "\n", "-"^78)
            println(io, "SCENARIO '", sc.name, "' — ", sc.label)
            println(io, "-"^78)
            println(io, "  overrides relative to baseline:")
            if isempty(sc.ovr)
                println(io, "    (none)")
            end
            for k in keys(sc.ovr)
                println(io, "    ", rpad(String(k), 8), " : ", base[k], "  ->  ", sc.ovr[k])
            end
            println(io, "  solver: retcode = ", r.retcode, ", f evaluations = ", r.nf, ", accepted steps = ", r.naccept)
            @printf(io, "  CO2 [kg/day]      road %10.0f   rail %10.0f   total %10.0f   per capita %6.2f\n",
                    d.Eroad, d.Erail, d.Etot, d.epc)
            @printf(io, "  trips/capita/day  road %7.3f   rail %7.3f   total %7.3f   rail share %5.1f %%\n",
                    d.trips_road, d.trips_rail, d.trips, 100 * d.share_rail)
            @printf(io, "  VMT [veh-mi/day]  %10.0f   space-mean speed %5.1f mi/h\n", d.VMT, d.Vw)
            @printf(io, "  speed [mi/h]      1->2 mean %5.1f min %5.1f   2->1 mean %5.1f min %5.1f\n",
                    d.Vmean[1], d.Vmin[1], d.Vmean[2], d.Vmin[2])
            @printf(io, "  rail queue        max %7.0f people   mean wait 1->2 %5.1f min, 2->1 %5.1f min\n",
                    d.Qmax, d.Wq[1], d.Wq[2])
            @printf(io, "  capacity-bound fraction of day (1->2) %5.2f   vehicle-limited fraction (2->1) %5.2f\n",
                    d.bind[1], d.vlim[2])
            @printf(io, "  welfare           U %7.4f   mux %7.4f   muy %7.4f   MRS %7.4f   (ex, ey) = (%.2f, %.2f)\n",
                    u.u, u.mux, u.muy, u.mrs, u.ex, u.ey)
            @printf(io, "  elasticities      dlnE/dlnC %7.4f (R2 %.4f)   dlnV/dlnC %8.4f (R2 %.4f)\n",
                    e.e_EC, e.r2_EC, e.e_VC, e.r2_VC)
            @printf(io, "  conservation      max drift people %.2e, fleet %.2e, clock radius %.2e, min state %.2e\n",
                    dr.max_people, dr.max_vehicles, dr.max_clock, dr.ymin)
        end

        println(io, "\n", "="^78)
        println(io, "CROSS-SCENARIO COMPARISON")
        println(io, "="^78)
        @printf(io, "  %-12s %12s %12s %12s %8s %8s %9s %8s\n",
                "scenario", "E_road[kg]", "E_rail[kg]", "E_tot[kg]", "trips", "rail%", "Vmin[mph]", "U")
        for sc in scen
            d = results[sc.name].diag.daily;  u = results[sc.name].diag.util
            @printf(io, "  %-12s %12.0f %12.0f %12.0f %8.3f %8.1f %9.1f %8.4f\n",
                    sc.name, d.Eroad, d.Erail, d.Etot, d.trips, 100 * d.share_rail, minimum(d.Vmin), u.u)
        end
        @printf(io, "\n  pooled hourly regression  ln E_road = b0 + b1 ln C :  b1 = %.4f  (R2 = %.4f, n = %d)\n",
                pe.b[2], pe.r2, pe.n)
        println(io, "  cross-scenario regression ln E_daily = b0 + b1 ln rho_road + b2 ln delta_road:")
        for (nm, b) in zip(ce.names, ce.b)
            @printf(io, "    %-14s %10.4f\n", nm, b)
        end
        @printf(io, "    R2 = %.4f, n = %d, cond(X) = %.2f  (one residual degree of freedom: indicative only)\n",
                ce.r2, ce.n, ce.cond)
        println(io, "\nFILES: fig1_occupancy, fig2_speed_emissions, fig3_rail_performance, fig4_forcing_conservation,")
        println(io, "       fig5_welfare_elasticity_singleclass (.png/.pdf); scenario_comparison.csv, timeseries_stats.csv,")
        println(io, "       elasticities.csv, timeseries_<scenario>.csv")
    end
    return nothing
end
