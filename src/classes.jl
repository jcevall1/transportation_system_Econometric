# =============================================================================
#  classes.jl — two-income-class version of the two-patch model with endogenous
#  mode choice
#  ---------------------------------------------------------------------------
#  Each income class g ∈ {1: H, 2: L} has its own people compartments (X, Q, T),
#  its own vehicles (P, C; car ownership differs by income) and an adaptive car
#  share s_gk per direction k,
#      ṡ_gk = λ (p_gk − s_gk),
#      p_gk = 1 / (1 + exp(−(V_g,car − V_g,transit))),   V_gm = α_gm − βC_g C_m − βT_g T_m,
#  where the road time comes from the TOTAL corridor occupancy and the rail wait
#  from the TOTAL queue (Q_k / B_k, Little's law), so congestion and seat
#  capacity are shared while preferences, budgets and fleets differ.  Mode
#  shares are therefore outcomes of each scenario rather than inputs; the
#  scenario's ρroad + ρtrain is kept as the travel propensity that the logit
#  splits, and one trip-generation rate γroad(u,v) drives both modes.
#
#  State vector (NSTATE2 = 26): for g = 1, 2 the 10-block (P1, P2, C12, C21, X1,
#  X2, Q12, Q21, T12, T21) of model.jl at offset 10 (g − 1); the shares s_gk at
#  20 + 2 (g − 1) + k; the clock (u, v) at 25, 26.  Vehicle states are fractions
#  of the total fleet, people states fractions of the total population.  Class g
#  holds the fleet fraction φ_g = w_g own_g / Σ w own and the population fraction
#  w_g, and both are conserved separately.
#
#  Per class g and direction k (origin patch o(k) = k, total occupancy C_k = Σ_g C_gk):
#      D_gk   = γ_k(u,v) e^{−α_k β_k C_k} min(P_g,o, ρroad_gk X_g,o / ϑ_k)     road departures
#      A_gk   = μ_k C_gk e^{−β_k C_k}                                          road arrivals
#      Dem_gk = γ_k(u,v) ρtrain_gk X_g,o                                       rail demand
#      B_gk   = B_k Q_gk / Q_k,  B_k = min(κ Q_k, n_k K*_k / M)                 boarding (shared queue)
#      Arr_gk = μtr_k T_gk                                                     rail arrivals
#      ρroad_gk = (ρroad_k + ρtrain_k) s_gk,  ρtrain_gk = (ρroad_k + ρtrain_k)(1 − s_gk)
#  Welfare per class: the logit consumer surplus (logsum)
#      CS_gk = ln(e^{V_g,car} + e^{V_g,transit}) / βC_g   [$ per trip].
#
#  Dependencies : model.jl (transfer functions, constants), choice.jl (logit, costs),
#                 utils.jl (trapz, mstat), Statistics, DelimitedFiles, Printf, Dates
#  Include order: src/model.jl → src/utils.jl → src/choice.jl → src/classes.jl
# =============================================================================

using Statistics, DelimitedFiles, Printf, Dates

@isdefined(fluxes) || error("classes.jl depends on model.jl: include(\"model.jl\") first")
@isdefined(shares) || error("classes.jl depends on choice.jl: include(\"choice.jl\") first")
@isdefined(trapz)  || error("classes.jl depends on utils.jl: include(\"utils.jl\") first")

# -----------------------------------------------------------------------------
# 1. State layout and parameters
# -----------------------------------------------------------------------------
const NG      = 2                                   # number of classes
const NSTATE2 = 26
const IU2     = 25
const IV2     = 26

"""
    ix(g, n) -> Int

State index of quantity `n` (one of `iP1 … iT21` from model.jl) in the block of
class `g`.
"""
@inline ix(g, n) = 10 * (g - 1) + n

"""
    ixs(g, k) -> Int

State index of the adaptive car share of class `g` in direction `k`.
"""
@inline ixs(g, k) = 20 + 2 * (g - 1) + k

"""
    lse(a, b) -> Real

Numerically stable log-sum-exp ln(eᵃ + eᵇ), the logit logsum of two alternatives.
"""
@inline function lse(a, b)
    m = max(a, b)
    return m + log(exp(a - m) + exp(b - m))
end

"""
    base_params2() -> NamedTuple

`base_params()` extended with the choice block: `classes` (see
`default_classes`), the fleet `Nveh = M Σ_g w_g own_g`, car operating cost
`cpm` [\$/mi], parking charge `park` [\$/trip], transit `fare` [\$/trip], the
adaptation rate `λ` [1/h] of ṡ = λ(p − s), and a per-class shift `dalpha` of
the transit constant (service quality; scenario lever).
"""
function base_params2()
    base = base_params()
    cls  = default_classes()
    Nveh = base.M * sum(g.w * g.own for g in cls)
    return merge(base, (; Nveh, classes = cls, cpm = 0.60, park = 4.0, fare = 3.0,
                          λ = 2.0, dalpha = (0.0, 0.0)))
end

# -----------------------------------------------------------------------------
# 2. Dynamics
# -----------------------------------------------------------------------------
"""
    fluxes2(y, p) -> NamedTuple

Instantaneous fluxes and observables of the two-class system (shared by
`rhs2!` and `diagnostics2`). System-level entries are 2-tuples over directions:
`Ctot, Qtot, cap, B, Troad, wait, Ttr, Cro, gro, ntr, V, Er, Et`; class-level
entries are tuples over classes of 2-tuples over directions: `D, A, Dem, Bg,
Arr, pcar, CS, ρr, ρt, veh`. `ϑ` is the people-per-fleet-fraction conversion.
"""
@inline function fluxes2(y, p)
    cls = p.classes
    @inbounds begin
        u = y[IU2];  v = y[IV2]
    end
    ϑ     = p.θ .* (p.Nveh / p.M)
    μ     = p.Vf ./ p.L
    gro   = ntuple(k -> diurnal(u, v, p.γroad[k], p.Δroad[k], p.mroad, p.hpk, p.wroad[k]), 2)
    ntr   = ntuple(k -> diurnal(u, v, p.n0[k],    p.Δn[k],    p.mn,    p.hpk, p.wn[k]),    2)
    # --- shared network state: total occupancy, total queue, capacity, boarding
    Ctot  = ntuple(k -> y[ix(1, iC12 + k - 1)] + y[ix(2, iC12 + k - 1)], 2)
    Qtot  = ntuple(k -> y[ix(1, iQ12 + k - 1)] + y[ix(2, iQ12 + k - 1)], 2)
    cap   = ntuple(k -> capacity(ntr[k], p.Kstar[k], p.M), 2)
    B     = ntuple(k -> boarding(p.κ, Qtot[k], cap[k]), 2)
    # --- endogenous travel times and costs seen by travellers
    Troad = ntuple(k -> ttime_road(p.L[k], p.Vf[k], p.β[k], Ctot[k]), 2)
    wait  = ntuple(k -> max(1 / p.κ, Qtot[k] / cap[k]), 2)       # = Q/B (Little's law) with floor 1/κ
    Ttr   = ntuple(k -> ttime_rail(wait[k], p.μtr[k]), 2)
    Cro   = ntuple(k -> cost_road(p.L[k], p.cpm, p.park, p.θ[k]), 2)
    trav  = ntuple(k -> p.ρroad[k] + p.ρtrain[k], 2)              # travel propensity split by the logit
    # --- class-level utilities, target shares and welfare
    Vc    = ntuple(g -> ntuple(k -> utility(cls[g].α[1], cls[g].βC, cls[g].βT, Cro[k], Troad[k]), 2), NG)
    Vt    = ntuple(g -> ntuple(k -> utility(cls[g].α[2] + p.dalpha[g], cls[g].βC, cls[g].βT, p.fare, Ttr[k]), 2), NG)
    pcar  = ntuple(g -> ntuple(k -> blogit(Vc[g][k] - Vt[g][k]), 2), NG)
    CS    = ntuple(g -> ntuple(k -> lse(Vc[g][k], Vt[g][k]) / cls[g].βC, 2), NG)
    s     = ntuple(g -> ntuple(k -> y[ixs(g, k)], 2), NG)
    ρr    = ntuple(g -> ntuple(k -> trav[k] * s[g][k], 2), NG)
    ρt    = ntuple(g -> ntuple(k -> trav[k] * (1 - s[g][k]), 2), NG)
    # --- class-level fluxes (origin patch o = k)
    veh   = ntuple(g -> ntuple(k -> min(y[ix(g, iP1 + k - 1)], ρr[g][k] * y[ix(g, iX1 + k - 1)] / ϑ[k]), 2), NG)
    D     = ntuple(g -> ntuple(k -> gro[k] * aversion(p.α[k], p.β[k], Ctot[k]) * veh[g][k], 2), NG)
    A     = ntuple(g -> ntuple(k -> μ[k] * y[ix(g, iC12 + k - 1)] * exp(-p.β[k] * Ctot[k]), 2), NG)
    Dem   = ntuple(g -> ntuple(k -> gro[k] * ρt[g][k] * y[ix(g, iX1 + k - 1)], 2), NG)
    Bg    = ntuple(g -> ntuple(k -> Qtot[k] > 1e-12 ? B[k] * y[ix(g, iQ12 + k - 1)] / Qtot[k] : 0.0, 2), NG)
    Arr   = ntuple(g -> ntuple(k -> p.μtr[k] * y[ix(g, iT12 + k - 1)], 2), NG)
    # --- observables
    V     = ntuple(k -> speed(p.Vf[k], p.β[k], Ctot[k]), 2)
    Er    = ntuple(k -> eroad(p.ε0[k], p.L[k], μ[k], p.η[k], p.β[k], Ctot[k], p.Nveh), 2)
    Et    = ntuple(k -> erail(p.εrail[k], p.Lrail[k], ntr[k]), 2)
    return (; D, A, Dem, Bg, Arr, pcar, CS, ρr, ρt, veh,
              Ctot, Qtot, cap, B, Troad, wait, Ttr, Cro, gro, ntr, V, Er, Et, ϑ)
end

"""
    rhs2!(du, y, p, t)

In-place right-hand side of the two-class system (26 states). For each class
the ten block equations are those of `rhs!` with class-level fluxes, plus the
adaptive shares ṡ_gk = λ (p_gk − s_gk) and the Hopf clock. Every flux enters
once with each sign within its class, so the class population w_g and fleet
fraction φ_g are conserved separately.
"""
function rhs2!(du, y, p, t)
    f = fluxes2(y, p)
    ϑ = f.ϑ
    @inbounds for g in 1:NG
        D, A, Dem, Bg, Arr = f.D[g], f.A[g], f.Dem[g], f.Bg[g], f.Arr[g]
        du[ix(g, iP1)]  = A[2] - D[1]
        du[ix(g, iP2)]  = A[1] - D[2]
        du[ix(g, iC12)] = D[1] - A[1]
        du[ix(g, iC21)] = D[2] - A[2]
        du[ix(g, iX1)]  = ϑ[2] * A[2] - ϑ[1] * D[1] + Arr[2] - Dem[1]
        du[ix(g, iX2)]  = ϑ[1] * A[1] - ϑ[2] * D[2] + Arr[1] - Dem[2]
        du[ix(g, iQ12)] = Dem[1] - Bg[1]
        du[ix(g, iQ21)] = Dem[2] - Bg[2]
        du[ix(g, iT12)] = Bg[1] - Arr[1]
        du[ix(g, iT21)] = Bg[2] - Arr[2]
        du[ixs(g, 1)]   = p.λ * (f.pcar[g][1] - y[ixs(g, 1)])   # adaptive choice toward the logit target
        du[ixs(g, 2)]   = p.λ * (f.pcar[g][2] - y[ixs(g, 2)])
    end
    @inbounds begin
        u = y[IU2];  v = y[IV2];  r2 = u * u + v * v
        du[IU2] = u * (1 - r2) - Ω * v
        du[IV2] = v * (1 - r2) + Ω * u
    end
    return nothing
end

"""
    init_state2(p) -> Vector{Float64}

Midnight initial condition: each class holds its fleet fraction φ_g (90 % in
patch 1) and population share w_g (85 % in patch 1); corridors, queues and
trains empty; the adaptive shares start at the free-flow logit target; clock
phase ϑ₀ = 0.
"""
function init_state2(p)
    cls = p.classes
    φ   = [g.w * g.own for g in cls];  φ ./= sum(φ)
    y0  = zeros(NSTATE2)
    y0[IU2] = 1.0
    f0  = fluxes2(y0, p)                       # empty network ⇒ free-flow targets
    for (g, c) in enumerate(cls)
        y0[ix(g, iP1)] = 0.90 * φ[g];  y0[ix(g, iP2)] = 0.10 * φ[g]
        y0[ix(g, iX1)] = 0.85 * c.w;   y0[ix(g, iX2)] = 0.15 * c.w
        y0[ixs(g, 1)]  = f0.pcar[g][1];  y0[ixs(g, 2)] = f0.pcar[g][2]
    end
    return y0
end

"""
    solve_scenario2(p; alg = Tsit5(), tspan, saveat = DT, reltol = 1e-8, abstol = 1e-10)

Integrate the two-class system for parameter set `p` (see `solve_scenario`).
"""
function solve_scenario2(p; alg = Tsit5(), tspan = (0.0, NDAYS * T_DAY), saveat = DT,
                         reltol = 1e-8, abstol = 1e-10)
    prob = ODEProblem(rhs2!, init_state2(p), tspan, p)
    return solve(prob, alg; reltol, abstol, saveat, maxiters = 10^7)
end

# -----------------------------------------------------------------------------
# 3. Diagnostics by class
# -----------------------------------------------------------------------------
"""
    diagnostics2(sol, p; window = T_DAY) -> NamedTuple

Post-process a two-class solution over the final `window` hours. Returns the
system series (`Ctot, Qtot, wait, V, Er, Et, Ertot, Ettot, cap, B`; n × 2),
the class series as n × 2 × NG arrays (`s, pcar, CS, D, A, Dem, Bg, Arr, Cg,
Qg, Tg, Xg, Pg`), the per-class metrics `cls` (a vector of NamedTuples:
trips per capita by mode, realised rail share, mean adaptive car share per
direction `scar`, trip-weighted consumer surplus `cs` [\$/trip], door-to-door
`minutes` per trip, money spent `money` [\$/capita/day], attributable CO2
`co2` [kg/capita/day], vehicle-limited fraction `vlim`), the system totals
`sys` (daily CO2, minimum speeds, maximum waits, aggregate car share) and the
per-class conservation `drift`.
"""
function diagnostics2(sol, p; window = T_DAY)
    cls  = p.classes
    tend = sol.t[end]
    idx  = findall(τ -> τ ≥ tend - window - 1e-9, sol.t)
    t    = sol.t[idx];  hod = t .- (tend - window);  n = length(t)
    Y    = reduce(hcat, sol.u[idx])
    ϑ    = p.θ .* (p.Nveh / p.M)
    trav = ntuple(k -> p.ρroad[k] + p.ρtrain[k], 2)

    Ctot = zeros(n, 2);  Qtot = zeros(n, 2);  wait = zeros(n, 2);  V = zeros(n, 2)
    Er   = zeros(n, 2);  Et   = zeros(n, 2);  cap  = zeros(n, 2);  B = zeros(n, 2)
    s   = zeros(n, 2, NG);  pcar = zeros(n, 2, NG);  CS  = zeros(n, 2, NG)
    D   = zeros(n, 2, NG);  A    = zeros(n, 2, NG);  Dem = zeros(n, 2, NG)
    Bg  = zeros(n, 2, NG);  Arr  = zeros(n, 2, NG)
    Cg  = zeros(n, 2, NG);  Qg   = zeros(n, 2, NG);  Tg  = zeros(n, 2, NG)
    Xg  = zeros(n, 2, NG);  Pg   = zeros(n, 2, NG)
    for (r, i) in enumerate(idx)
        y = sol.u[i];  f = fluxes2(y, p)
        for k in 1:2
            Ctot[r, k] = f.Ctot[k];  Qtot[r, k] = f.Qtot[k];  wait[r, k] = f.wait[k];  V[r, k] = f.V[k]
            Er[r, k]   = f.Er[k];    Et[r, k]   = f.Et[k];    cap[r, k]  = f.cap[k];   B[r, k] = f.B[k]
            for g in 1:NG
                s[r, k, g]   = y[ixs(g, k)];         pcar[r, k, g] = f.pcar[g][k];  CS[r, k, g] = f.CS[g][k]
                D[r, k, g]   = f.D[g][k];            A[r, k, g]    = f.A[g][k]
                Dem[r, k, g] = f.Dem[g][k];          Bg[r, k, g]   = f.Bg[g][k];     Arr[r, k, g] = f.Arr[g][k]
                Cg[r, k, g]  = y[ix(g, iC12 + k - 1)];  Qg[r, k, g] = y[ix(g, iQ12 + k - 1)]
                Tg[r, k, g]  = y[ix(g, iT12 + k - 1)];  Xg[r, k, g] = y[ix(g, iX1 + k - 1)]
                Pg[r, k, g]  = y[ix(g, iP1 + k - 1)]
            end
        end
    end
    Ertot = vec(sum(Er, dims = 2)) ./ 1e3;  Ettot = vec(sum(Et, dims = 2)) ./ 1e3
    Eroad = trapz(t, Ertot);  Erail = trapz(t, Ettot);  Etot = Eroad + Erail
    Ttot  = Tg[:, :, 1] .+ Tg[:, :, 2]                        # total train load per direction

    # --- per-class metrics ---------------------------------------------------
    cm = map(1:NG) do g
        c = cls[g]
        trips_road = trapz(t, ϑ[1] .* A[:, 1, g] .+ ϑ[2] .* A[:, 2, g])
        trips_rail = trapz(t, Arr[:, 1, g] .+ Arr[:, 2, g])
        trips      = trips_road + trips_rail
        dep  = ntuple(k -> ϑ[k] .* D[:, k, g] .+ Dem[:, k, g], 2)            # people departing [pop/h]
        cs   = trapz(t, dep[1] .* CS[:, 1, g] .+ dep[2] .* CS[:, 2, g]) /
               max(trapz(t, dep[1] .+ dep[2]), 1e-12)                        # trip-weighted logsum
        hrs  = trapz(t, ϑ[1] .* Cg[:, 1, g] .+ ϑ[2] .* Cg[:, 2, g] .+
                        Qg[:, 1, g] .+ Qg[:, 2, g] .+ Tg[:, 1, g] .+ Tg[:, 2, g])   # person-hours (pop fraction)
        minutes = 60 * hrs / max(trips, 1e-12)
        money = (sum(trapz(t, ϑ[k] .* A[:, k, g]) * cost_road(p.L[k], p.cpm, p.park, p.θ[k]) for k in 1:2) +
                 trips_rail * p.fare) / c.w                                   # [$/capita/day]
        co2 = (sum(trapz(t, Er[:, k] .* Cg[:, k, g] ./ max.(Ctot[:, k], 1e-12)) for k in 1:2) +
               sum(trapz(t, Et[:, k] .* Tg[:, k, g] ./ max.(Ttot[:, k], 1e-12)) for k in 1:2)) /
              1e3 / (c.w * p.M)                                               # [kg/capita/day]
        scar = ntuple(k -> mean(s[:, k, g]), 2)
        vlim = ntuple(k -> mean(Pg[:, k, g] .< trav[k] .* s[:, k, g] .* Xg[:, k, g] ./ ϑ[k]), 2)
        (; name = c.name, label = c.label, w = c.w, trips_pc = trips / c.w,
           trips_road_pc = trips_road / c.w, trips_rail_pc = trips_rail / c.w,
           rail_share = trips_rail / max(trips, 1e-12), scar, cs, minutes, money, co2, vlim)
    end

    # --- system totals and per-class conservation ----------------------------
    car_share = sum(c.trips_road_pc * c.w for c in cm) / sum(c.trips_pc * c.w for c in cm)
    sys = (; Eroad, Erail, Etot, epc = Etot / p.M, car_share,
             Vmin = ntuple(k -> minimum(V[:, k]), 2), waitmax = ntuple(k -> maximum(wait[:, k]), 2))
    Yf    = reduce(hcat, sol.u)
    drift = map(1:NG) do g
        Ip = vec(sum(Yf[[ix(g, iX1), ix(g, iX2), ix(g, iQ12), ix(g, iQ21), ix(g, iT12), ix(g, iT21)], :], dims = 1)) .+
             ϑ[1] .* Yf[ix(g, iC12), :] .+ ϑ[2] .* Yf[ix(g, iC21), :]
        Iv = vec(sum(Yf[[ix(g, iP1), ix(g, iP2), ix(g, iC12), ix(g, iC21)], :], dims = 1))
        (; people = maximum(abs, Ip .- Ip[1]), fleet = maximum(abs, Iv .- Iv[1]))
    end
    ymin = minimum(Yf[1:24, :])

    return (; t, hod, Y, Ctot, Qtot, wait, V, Er, Et, Ertot, Ettot, cap, B,
              s, pcar, CS, D, A, Dem, Bg, Arr, Cg, Qg, Tg, Xg, Pg, cls = cm, sys, drift, ymin)
end

# -----------------------------------------------------------------------------
# 4. Export
# -----------------------------------------------------------------------------
"""
    export_csv2(results, scen; outdir)

Write `class_metrics.csv` (one row per scenario × class, including the change in
consumer surplus relative to the first scenario in `scen`) and
`class_system.csv` (one row per scenario) with `writedlm`.
"""
function export_csv2(results, scen; outdir)
    hdr  = ["scenario", "class", "weight", "trips_per_capita", "trips_road_pc", "trips_rail_pc", "rail_share",
            "s_car_12", "s_car_21", "CS_usd_trip", "dCS_vs_first_usd_trip", "minutes_per_trip",
            "money_usd_capita_day", "co2_kg_capita_day", "veh_limited_frac21", "drift_people", "drift_fleet"]
    rows = Matrix{Any}(undef, length(scen) * NG, length(hdr))
    ref  = results[scen[1].name].diag.cls
    r    = 0
    for sc in scen
        d = results[sc.name].diag
        for g in 1:NG
            c = d.cls[g];  r += 1
            rows[r, :] = Any[sc.name, c.name, c.w, c.trips_pc, c.trips_road_pc, c.trips_rail_pc, c.rail_share,
                             c.scar[1], c.scar[2], c.cs, c.cs - ref[g].cs, c.minutes,
                             c.money, c.co2, c.vlim[2], d.drift[g].people, d.drift[g].fleet]
        end
    end
    open(joinpath(outdir, "class_metrics.csv"), "w") do io
        writedlm(io, permutedims(hdr), ',');  writedlm(io, rows, ',')
    end
    hdr2  = ["scenario", "E_road_kg_day", "E_rail_kg_day", "E_total_kg_day", "E_per_capita_kg_day",
             "car_share_agg", "Vmin12_mih", "Vmin21_mih", "waitmax12_min", "waitmax21_min", "nf", "retcode"]
    rows2 = Matrix{Any}(undef, length(scen), length(hdr2))
    for (i, sc) in enumerate(scen)
        R = results[sc.name];  sy = R.diag.sys
        rows2[i, :] = Any[sc.name, sy.Eroad, sy.Erail, sy.Etot, sy.epc, sy.car_share,
                          sy.Vmin[1], sy.Vmin[2], 60 * sy.waitmax[1], 60 * sy.waitmax[2], R.nf, R.retcode]
    end
    open(joinpath(outdir, "class_system.csv"), "w") do io
        writedlm(io, permutedims(hdr2), ',');  writedlm(io, rows2, ',')
    end
    return nothing
end

"""
    write_report2(results, scen; outdir)

Write `class_report.txt`: class parameters, per-scenario class outcomes and
the distributional comparison (changes in consumer surplus, money, time and
attributable CO2 by class relative to the first scenario in `scen`).
"""
function write_report2(results, scen; outdir)
    ref = results[scen[1].name]
    open(joinpath(outdir, "class_report.txt"), "w") do io
        println(io, "="^78)
        println(io, "Two-patch model with two income classes and endogenous mode choice")
        println(io, "generated ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"), "  |  Julia ", VERSION)
        println(io, "="^78)
        println(io, "\nCLASSES (V_gm = alpha_gm - betaC_g C_m - betaT_g T_m; adaptive s' = lambda (p - s))")
        for c in ref.p.classes
            @printf(io, "  %-2s %-14s w = %.2f  own = %.2f veh/cap  alpha = (%.1f, %.1f)  betaC = %.3f /\$  betaT = %.2f /h  VOT = %.0f \$/h\n",
                    c.name, c.label, c.w, c.own, c.α[1], c.α[2], c.βC, c.βT, vot(c.βT, c.βC))
        end
        @printf(io, "  cpm = %.2f \$/mi, park = %.2f \$, fare = %.2f \$, lambda = %.2f /h\n",
                ref.p.cpm, ref.p.park, ref.p.fare, ref.p.λ)
        for sc in scen
            R = results[sc.name];  d = R.diag;  sy = d.sys
            println(io, "\n", "-"^78)
            println(io, "SCENARIO '", sc.name, "' — ", sc.label, "   (fare ", R.p.fare, " \$, park ", R.p.park,
                    " \$, dalpha ", R.p.dalpha, ")")
            println(io, "-"^78)
            @printf(io, "  CO2 [kg/day] road %10.0f  rail %10.0f  total %10.0f | aggregate car share %.3f | Vmin %.1f / %.1f mi/h | max wait %.0f / %.0f min\n",
                    sy.Eroad, sy.Erail, sy.Etot, sy.car_share, sy.Vmin[1], sy.Vmin[2], 60 * sy.waitmax[1], 60 * sy.waitmax[2])
            @printf(io, "  %-14s %8s %8s %8s %9s %8s %9s %9s %9s %9s\n",
                    "class", "trips/c", "road", "rail", "rail%", "s12", "CS \$/tr", "min/trip", "\$/cap/d", "kgCO2/c")
            for (g, c) in enumerate(d.cls)
                @printf(io, "  %-14s %8.3f %8.3f %8.3f %9.1f %8.3f %9.2f %9.1f %9.2f %9.2f\n",
                        c.label, c.trips_pc, c.trips_road_pc, c.trips_rail_pc, 100 * c.rail_share,
                        c.scar[1], c.cs, c.minutes, c.money, c.co2)
            end
            @printf(io, "  conservation: people drift %.1e / %.1e, fleet drift %.1e / %.1e, min state %.1e, retcode %s\n",
                    d.drift[1].people, d.drift[2].people, d.drift[1].fleet, d.drift[2].fleet, d.ymin, R.retcode)
        end
        println(io, "\n", "="^78)
        println(io, "DISTRIBUTIONAL COMPARISON relative to '", scen[1].name, "' (per class)")
        println(io, "="^78)
        @printf(io, "  %-12s %-14s %12s %12s %12s %12s\n", "scenario", "class", "dCS \$/trip", "d\$/cap/day", "dmin/trip", "dkgCO2/cap")
        for sc in scen[2:end]
            d = results[sc.name].diag
            for g in 1:NG
                c = d.cls[g];  c0 = ref.diag.cls[g]
                @printf(io, "  %-12s %-14s %12.2f %12.2f %12.1f %12.2f\n",
                        sc.name, c.label, c.cs - c0.cs, c.money - c0.money, c.minutes - c0.minutes, c.co2 - c0.co2)
            end
        end
    end
    return nothing
end
