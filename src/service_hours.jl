# =============================================================================
#  service_hours.jl — rail service with opening hours (stand-alone extension)
#  ---------------------------------------------------------------------------
#  A separate set of functions for the question "what changes if the trains
#  only run between `hopen` (04:00) and `hclose` (23:00) instead of 24 h?".
#  Nothing in model.jl / utils.jl / plots.jl is modified or overridden: this file
#  only *uses* `base_params`, `diurnal`, `aversion`, `arrive`, `speed`, `eroad`,
#  `erail`, `capacity`, `boarding`, `init_state` and the state indices from
#  model.jl, and defines new functions with the suffix `_sh`.
#
#  Include order: src/model.jl → src/service_hours.jl
#
#  MODEL (same 12 states as model.jl, no new state variables)
#  ---------------------------------------------------------------------------
#  Service gate     G(t) ∈ [0,1], a smooth window that is ≈ 1 between `hopen` and
#                   `hclose` and ≈ 0 otherwise.  It is a logistic function of the
#                   clock projection cos(ϑ − ϑc) = u cos ϑc + v sin ϑc, so it is
#                   built from the clock state (u, v) exactly like `bump`:
#                       G = 1 / (1 + exp(−s (u cos ϑc + v sin ϑc − cos δ)))
#                   ϑc = Ω (hopen + hclose)/2 is the window centre, δ = Ω (hclose −
#                   hopen)/2 its half-width and s is set so that the 10 %–90 % edge
#                   takes `edge` hours.  G = 1/2 at `hopen` and at `hclose`.
#
#  Trains           n_k(t) = c_k G(t) n_k^{24h}(t),  n^{24h} = n0 + Δn bump(...) is the
#                   schedule of model.jl.  c_k is chosen so that the DAILY number of
#                   trains (hence seats and rail CO2) equals that of the 24-h schedule:
#                       c_k = ∫ n^{24h} dt / ∫ G n^{24h} dt        (≈ 1.18 at baseline).
#
#  Rail-eligible    R_k = γtrain_k(u,v) ρtrain_k X_o       desire to travel by rail [pop/h]
#  travellers       (the same demand as in model.jl).  When the gate is closed they split:
#        waits      R (1−G) ψ(τ)        join the platform queue and wait for opening
#        drives     R (1−G) (1−ψ(τ))    captive road users: no train, so they use a vehicle
#        boards     R G                 normal service (joins the queue, boards at the
#                                       capacity-limited rate B = min(κ Q, G c n K*/M))
#                   ψ(τ) = exp(−τ/τp) is the willingness to wait, τ the hours until the
#                   next opening (τp = patience).  Someone who wants to leave 30 min
#                   before opening mostly waits; at 01:00 almost nobody does.
#
#  Captive drivers  Dc_k = γtrain_k (1−G)(1−ψ) e^{−α_k β_k C_k} min(P_o, ρtrain_k X_o/ϑ_k)
#                   [fleet/h].  Same structure as the regular road departures (congestion
#                   aversion, vehicle availability), added to them.
#
#  Giving up        people still in the queue while the gate is closed give up at rate
#                   νab (1−G)(1−ψ) and take a vehicle home straight from the queue
#                   (Dab = min(ab/ϑ, vpick P_o) fleet/h, so the parked fleet stays ≥ 0 and
#                   the people who cannot find a vehicle keep waiting).  This only matters
#                   around closing time: otherwise the standing queue would wait 5 h at the gate.
#
#  Equations        dP/dt, dC/dt as model.jl with D = Dr + Dc + Dab;
#                   dX_o/dt = ϑ_k' A_k' − ϑ_k (Dr_k + Dc_k) + Arr_k' − Dem_k
#                   dQ_k/dt = Dem_k − B_k − ϑ_k Dab_k      dT_k/dt = B_k − Arr_k
#                   Both conservation laws of model.jl hold identically.
# =============================================================================

@isdefined(base_params) || error("service_hours.jl depends on model.jl: include(\"model.jl\") first")

# -----------------------------------------------------------------------------
# 1. Parameters and the service gate
# -----------------------------------------------------------------------------
"""
    gate(u, v, p) -> Real

Smooth service window G ∈ (0, 1): ≈ 1 between `p.hopen` and `p.hclose`, ≈ 0 outside.
"""
@inline gate(u, v, p) = 1 / (1 + exp(-p.gs * (u * cos(p.gθ) + v * sin(p.gθ) - cos(p.gδ))))

"""
    hours_to_open(u, v, p) -> Real

Hours until the next opening, ≥ 0.  After the opening and until the window is half
way through it is 0, so ψ stays continuous across the opening edge.
"""
@inline function hours_to_open(u, v, p)
    h = mod(atan(v, u) / Ω, T_DAY)                      # hour of day read off the clock
    return max(0.0, mod(p.hopen - h + 12.0, T_DAY) - 12.0)
end

"""
    service_scale(p; N = 4800) -> NTuple{2,Float64}

Scale factors c_k that keep the daily number of trains of the 24-h schedule,
c_k = ∫ n^{24h} dt / ∫ G n^{24h} dt (trapezoid rule on a periodic grid).
"""
function service_scale(p; N = 4800)
    hs = range(0.0, T_DAY; length = N + 1)[1:end-1]
    return ntuple(2) do k
        num = 0.0;  den = 0.0
        for h in hs
            u, v = cos(Ω * h), sin(Ω * h)
            n = diurnal(u, v, p.n0[k], p.Δn[k], p.mn, p.hpk, p.wn[k])
            num += n;  den += gate(u, v, p) * n
        end
        num / den
    end
end

"""
    service_params(; hopen = 4.0, hclose = 23.0, edge = 0.5, τp = 1.0, νab = 4.0,
                     base = base_params(), conserve = true) -> NamedTuple

Baseline parameters plus the service-hours fields:

| field  | meaning                                                              |
|--------|----------------------------------------------------------------------|
| hopen, hclose | opening / closing hour (G = 1/2) [h]                          |
| edge   | 10–90 % width of the opening and closing transitions [h]             |
| τp     | patience: waiting probability exp(−τ/τp), τ = hours to opening [h]   |
| νab    | give-up rate of the platform queue while the gate is closed [1/h]    |
| vpick  | maximum vehicle pick-up rate of the people giving up [1/h of parked fleet] |
| cn     | train-frequency scale (daily trains of the 24-h schedule are kept)   |
"""
function service_params(; hopen = 4.0, hclose = 23.0, edge = 0.5, τp = 1.0, νab = 4.0, vpick = 6.0,
                          base = base_params(), conserve = true)
    hc = (hopen + hclose) / 2;  hw = (hclose - hopen) / 2
    gδ = Ω * hw
    gs = 2 * log(9) / (Ω * sin(gδ) * edge)               # 10–90 % edge width = `edge` hours
    p0 = merge(base, (; hopen, hclose, edge, τp, νab, vpick, gθ = Ω * hc, gδ, gs))
    cn = conserve ? service_scale(p0) : (1.0, 1.0)
    return merge(p0, (; cn))
end

# -----------------------------------------------------------------------------
# 2. Dynamics
# -----------------------------------------------------------------------------
"""
    fluxes_sh(y, p) -> NamedTuple

Counterpart of `fluxes` for the service-hours model.  2-tuples over directions
k ∈ {1: 1→2, 2: 2→1}; scalar `G`, `ψ`.  In addition to the entries of `fluxes`:

    Dr, Dc, Dab  regular, captive and give-up road departures [fleet/h], D = Dr + Dc + Dab
    R        rail desire γtrain ρtrain X_o [pop/h]
    ab       people leaving the queue by vehicle, ϑ Dab [pop/h]
    n24      the 24-h reference frequency (before gating / scaling) [trains/h]
"""
@inline function fluxes_sh(y, p)
    @inbounds begin
        P = (y[iP1], y[iP2]);   C = (y[iC12], y[iC21])
        X = (y[iX1], y[iX2]);   Q = (y[iQ12], y[iQ21]);   T = (y[iT12], y[iT21])
        u = y[iU];  v = y[iV]
    end
    ϑ  = p.θ .* (p.Nveh / p.M)
    μ  = p.Vf ./ p.L
    G  = gate(u, v, p)
    ψ  = exp(-hours_to_open(u, v, p) / p.τp)
    gro = ntuple(k -> diurnal(u, v, p.γroad[k],  p.Δroad[k],  p.mroad,  p.hpk, p.wroad[k]),  2)
    gtr = ntuple(k -> diurnal(u, v, p.γtrain[k], p.Δtrain[k], p.mtrain, p.hpk, p.wtrain[k]), 2)
    n24 = ntuple(k -> diurnal(u, v, p.n0[k],     p.Δn[k],     p.mn,     p.hpk, p.wn[k]),     2)
    ntr = ntuple(k -> p.cn[k] * G * n24[k], 2)
    av  = ntuple(k -> aversion(p.α[k], p.β[k], C[k]), 2)
    vr  = ntuple(k -> min(P[k], p.ρroad[k]  * X[k] / ϑ[k]), 2)      # vehicles for road-eligible people
    vc  = ntuple(k -> min(P[k], p.ρtrain[k] * X[k] / ϑ[k]), 2)      # vehicles for captive rail-eligible people
    Dr  = ntuple(k -> gro[k] * av[k] * vr[k], 2)
    Dc  = ntuple(k -> gtr[k] * (1 - G) * (1 - ψ) * av[k] * vc[k], 2)
    A   = ntuple(k -> arrive(μ[k], p.β[k], C[k]), 2)
    R   = ntuple(k -> gtr[k] * p.ρtrain[k] * X[k], 2)
    Dem = ntuple(k -> R[k] * (G + (1 - G) * ψ), 2)
    cap = ntuple(k -> capacity(ntr[k], p.Kstar[k], p.M), 2)
    B   = ntuple(k -> boarding(p.κ, Q[k], cap[k]), 2)
    Arr = ntuple(k -> p.μtr[k] * T[k], 2)
    Dab = ntuple(k -> min(p.νab * (1 - G) * (1 - ψ) * Q[k] / ϑ[k], p.vpick * P[k]), 2)
    ab  = ntuple(k -> ϑ[k] * Dab[k], 2)
    D   = ntuple(k -> Dr[k] + Dc[k] + Dab[k], 2)
    V   = ntuple(k -> speed(p.Vf[k], p.β[k], C[k]), 2)
    Er  = ntuple(k -> eroad(p.ε0[k], p.L[k], μ[k], p.η[k], p.β[k], C[k], p.Nveh), 2)
    Et  = ntuple(k -> erail(p.εrail[k], p.Lrail[k], ntr[k]), 2)
    return (; D, Dr, Dc, Dab, A, Dem, B, Arr, cap, ab, R, V, Er, Et, gro, gtr, ntr, n24, ϑ, G, ψ)
end

"""
    rhs_sh!(du, y, p, t)

Right-hand side of the service-hours model (same 12 states as `rhs!`).
"""
function rhs_sh!(du, y, p, t)
    f = fluxes_sh(y, p)
    D, Dr, Dc, A, Dem, B, Arr, ab, ϑ = f.D, f.Dr, f.Dc, f.A, f.Dem, f.B, f.Arr, f.ab, f.ϑ
    @inbounds begin
        u = y[iU];  v = y[iV];  r2 = u * u + v * v
        du[iP1]  = A[2] - D[1]
        du[iP2]  = A[1] - D[2]
        du[iC12] = D[1] - A[1]
        du[iC21] = D[2] - A[2]
        du[iX1]  = ϑ[2] * A[2] - ϑ[1] * (Dr[1] + Dc[1]) + Arr[2] - Dem[1]
        du[iX2]  = ϑ[1] * A[1] - ϑ[2] * (Dr[2] + Dc[2]) + Arr[1] - Dem[2]
        du[iQ12] = Dem[1] - B[1] - ab[1]
        du[iQ21] = Dem[2] - B[2] - ab[2]
        du[iT12] = B[1] - Arr[1]
        du[iT21] = B[2] - Arr[2]
        du[iU] = u * (1 - r2) - Ω * v
        du[iV] = v * (1 - r2) + Ω * u
    end
    return nothing
end

const NDAYS_SH = 40            # days simulated: the standing queue needs ≈ 30 days to settle (15 are not enough)

"""
    solve_sh(p; alg = Tsit5(), tspan = (0, NDAYS_SH·24), saveat = 0.05, reltol = 1e-8, abstol = 1e-10)

Integrate the service-hours model from the midnight initial condition of `init_state`.
The slow standing queue makes the periodic regime take ≈ 30 days to settle, hence
`NDAYS_SH = 40` instead of the model's default `NDAYS = 15`; `diagnostics_sh` reports
the day-to-day `drift` so that convergence can be checked.
"""
function solve_sh(p; alg = Tsit5(), tspan = (0.0, NDAYS_SH * T_DAY), saveat = 0.05,
                  reltol = 1e-8, abstol = 1e-10)
    prob = ODEProblem(rhs_sh!, init_state(p), tspan, p)
    return solve(prob, alg; reltol, abstol, saveat, maxiters = 10^7)
end

# -----------------------------------------------------------------------------
# 3. Post-processing
# -----------------------------------------------------------------------------
_trapz(t, f) = sum((t[i+1] - t[i]) * (f[i+1] + f[i]) for i in 1:length(t)-1) / 2

"""
    fifo_wait(t, B, Q, idx) -> Vector{Float64}

Virtual waiting time [h] of a traveller who joins the platform queue at the sample
times `t[idx]`, assuming first-in first-out boarding: they board when the cumulative
boarding ∫B reaches (∫B + Q) at their arrival.  `t` must extend past `idx` far
enough to contain the boarding (otherwise `NaN`).  Sensible across closing hours:
the cumulative boarding is flat while the gate is closed, so the wait spans the closure.
"""
function fifo_wait(t, B, Q, idx)
    cum = zeros(length(t))
    for i in 2:length(t)
        cum[i] = cum[i-1] + 0.5 * (B[i] + B[i-1]) * (t[i] - t[i-1])
    end
    w = fill(NaN, length(idx))
    for (j, i) in enumerate(idx)
        L = cum[i] + Q[i]
        k = searchsortedfirst(cum, L)
        if k > length(t)
            continue
        elseif k == 1
            w[j] = 0.0
        else
            fr = (L - cum[k-1]) / max(cum[k] - cum[k-1], 1e-300)
            w[j] = max(t[k-1] + fr * (t[k] - t[k-1]) - t[i], 0.0)
        end
    end
    return w
end

"""
    diagnostics_sh(sol, p) -> NamedTuple

Post-process a solution: the analysis day is the third-to-last simulated day (the
last two days are only used as look-ahead for the waiting-time calculation: waits can exceed a day).  Series are
returned per sample on the analysis day (`hod` in hours; n × 2 matrices have
columns = directions 1→2, 2→1; people flows are in people/h):

    G, ψ                    gate and willingness to wait
    n, n24                  train frequency (gated and 24-h reference) [trains/h]
    cap                     seat capacity [people/h]
    desire, now, wait, forced, held, gaveup
                            rail-eligible desire R M and its destiny: boards through the
                            queue while open `now`, waits for opening `wait`, captive
                            drivers `forced` (ϑ Dc M) and residual `held` (stay put because
                            of congestion or vehicle availability)
    Q, T                    queue and on-board [people]
    wait                    FIFO waiting time of people joining the queue [h]
    V                       corridor speeds [mi/h];  Er, Et  road / rail CO2 rates [kg/h]
    daily                   daily totals (people/day, kg/day, …)
    drift                   max |state(t+24) − state(t)| on the analysis day (periodicity check)
"""
function diagnostics_sh(sol, p)
    t1  = sol.t[end] - 3T_DAY
    idx2 = findall(τ -> τ ≥ t1 - 1e-9, sol.t)                 # analysis day + two look-ahead days
    t2   = sol.t[idx2]
    n2   = length(idx2)
    F    = [fluxes_sh(sol.u[i], p) for i in idx2]
    col(f) = [F[j][f][k] for j in 1:n2, k in 1:2]
    sc(f)  = [F[j][f] for j in 1:n2]
    ia   = findall(τ -> τ < t1 + T_DAY - 1e-9, t2)            # analysis-day samples within idx2
    M    = p.M
    hod  = mod.(t2[ia], T_DAY)
    Qm   = hcat([getindex.(sol.u[idx2], iQ12), getindex.(sol.u[idx2], iQ21)]...)
    Tm   = hcat([getindex.(sol.u[idx2], iT12), getindex.(sol.u[idx2], iT21)]...)
    Cm   = hcat([getindex.(sol.u[idx2], iC12), getindex.(sol.u[idx2], iC21)]...)
    Bm, Dem, Rm, Dc, Dr, Dab, Er, Et, V = col(:B), col(:Dem), col(:R), col(:Dc), col(:Dr), col(:Dab), col(:Er), col(:Et), col(:V)
    G, ψ = sc(:G), sc(:ψ)
    ϑ    = F[1].ϑ
    now_   = M .* Rm .* G
    wait_  = M .* Rm .* (1 .- G) .* ψ
    forced = M .* Dc .* reshape(collect(ϑ), 1, 2)
    desire = M .* Rm
    held   = desire .- now_ .- wait_ .- forced
    gaveup = M .* Dab .* reshape(collect(ϑ), 1, 2)               # people leaving the queue by vehicle
    wt = hcat([fifo_wait(t2, Bm[:, k], Qm[:, k], ia) for k in 1:2]...)
    A  = ia
    tt = t2[A]
    day(f) = _trapz(tt, f[A])
    daily = (
        desire_pd = [day(desire[:, k]) for k in 1:2],                  # people / day
        rail_pd   = [M * day(Bm[:, k]) for k in 1:2],                  # boarded
        forced_pd = [day(forced[:, k]) for k in 1:2],
        wait_pd   = [day(wait_[:, k]) for k in 1:2],                   # people who decide to wait
        gaveup_pd = [day(gaveup[:, k]) for k in 1:2],                  # gave up the queue (by vehicle)
        road_pd   = [M * ϑ[k] * day(Dr[:, k] .+ Dc[:, k] .+ Dab[:, k]) for k in 1:2],
        seats_pd  = [M * day(col(:cap)[:, k]) for k in 1:2],
        trains_pd = [day(col(:ntr)[:, k]) for k in 1:2],
        trains24_pd = [day(col(:n24)[:, k]) for k in 1:2],
        co2_road  = day(Er[:, 1] .+ Er[:, 2]) / 1000,                  # kg / day
        co2_rail  = day(Et[:, 1] .+ Et[:, 2]) / 1000,
        qmax      = [M * maximum(Qm[A, k]) for k in 1:2],
        qopen     = [M * Qm[A[argmin(abs.(hod .- p.hopen))], k] for k in 1:2],   # people at the gate at opening
        qmid      = [M * Qm[A[argmin(abs.(hod .- 0.0))], k] for k in 1:2],       # standing queue at midnight
        vmin      = [minimum(V[A, k]) for k in 1:2],
    )
    # demand-weighted mean and maximum FIFO wait for the people who join the queue
    wmean = [begin
                 ok = .!isnan.(wt[:, k]);  d = Dem[A, k]
                 _trapz(tt[ok], (d.*wt[:, k])[ok]) / _trapz(tt[ok], d[ok])
             end for k in 1:2]
    wmax  = [maximum(filter(!isnan, wt[:, k])) for k in 1:2]
    # periodicity check: state at the start of the analysis day vs the next day
    i0 = 1;  i1 = findfirst(τ -> τ ≥ t2[1] + T_DAY - 1e-9, t2)
    drift = maximum(abs.(sol.u[idx2[i1]][1:10] .- sol.u[idx2[i0]][1:10]))
    # conservation drift over the whole run
    ϑv = collect(ϑ)
    inv_people = [u[iX1] + u[iX2] + u[iQ12] + u[iQ21] + u[iT12] + u[iT21] + ϑv[1] * u[iC12] + ϑv[2] * u[iC21] for u in sol.u]
    inv_fleet  = [u[iP1] + u[iP2] + u[iC12] + u[iC21] for u in sol.u]
    cons = max(maximum(abs.(inv_people .- 1)), maximum(abs.(inv_fleet .- 1)))
    return (; hod, G = G[A], ψ = ψ[A], n = col(:ntr)[A, :], n24 = col(:n24)[A, :], cap = M .* col(:cap)[A, :],
              desire = desire[A, :], now = now_[A, :], wait = wait_[A, :], forced = forced[A, :], held = held[A, :], gaveup = gaveup[A, :],
              Dem = M .* Dem[A, :], B = M .* Bm[A, :], Q = M .* Qm[A, :], T = M .* Tm[A, :], C = Cm[A, :],
              V = V[A, :], Er = Er[A, :] ./ 1000, Et = Et[A, :] ./ 1000, waitFIFO = wt,
              wmean, wmax, daily, drift, cons)
end
