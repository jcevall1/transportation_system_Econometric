# =============================================================================
#  model.jl — two-patch coupled dynamic traffic / air-pollution model
#  ---------------------------------------------------------------------------
#  Defines the state layout, baseline parameters, transfer functions, the
#  shared flux evaluator `fluxes`, the in-place right-hand side `rhs!` and the
#  solver wrapper `solve_scenario`.  No scenario logic, plotting or I/O here.
#
#  Dependencies : DifferentialEquations.jl
#  Include order: src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl (entry point)
#
#  Directed corridors are indexed k = 1 (patch 1 → 2) and k = 2 (patch 2 → 1);
#  the origin patch of corridor k is o(k) = k and k' is the reverse corridor.
#  Vehicle states are fractions of the fleet Nveh, people states fractions of
#  the population M.
#
#  State vector y (NSTATE = 12):
#      y[1:2]   P1, P2     vehicles parked in patch 1 / 2            [fleet fraction]
#      y[3:4]   C12, C21   vehicles in transit on corridor 1→2 / 2→1 [fleet fraction]
#      y[5:6]   X1, X2     people located in patch 1 / 2              [pop. fraction]
#      y[7:8]   Q12, Q21   people queueing at the station of 1→2 / 2→1
#      y[9:10]  T12, T21   people aboard trains 1→2 / 2→1
#      y[11:12] u, v       Hopf-oscillator clock (period 24 h, |(u,v)| = 1)
#
#  Differential system (see `rhs!`, `fluxes`):
#      dP_o/dt  = A_k' − D_k                      vehicles:  arrivals − departures
#      dC_k/dt  = D_k  − A_k
#      dX_o/dt  = ϑ_k' A_k' − ϑ_k D_k + Arr_k' − Dem_k   people: road + rail exchange
#      dQ_k/dt  = Dem_k − B_k                     station queue
#      dT_k/dt  = B_k − Arr_k                     on-board
#      du/dt    = u(1 − u² − v²) − Ω v,   dv/dt = v(1 − u² − v²) + Ω u
#
#  Invariants (exact): P1 + P2 + C12 + C21 = 1  and
#      X1 + X2 + Q12 + Q21 + T12 + T21 + ϑ12 C12 + ϑ21 C21 = 1,  ϑ_k = θ_k Nveh / M.
# =============================================================================

using DifferentialEquations

# -----------------------------------------------------------------------------
# 1. Global constants and state layout
# -----------------------------------------------------------------------------
const T_DAY  = 24.0                              # [h]      period of the diurnal clock
const Ω      = 2π / T_DAY                        # [rad/h]  clock angular frequency
const NDAYS  = 15                                 # [-]      default simulated days
const DT     = 0.1                               # [h]      default output sampling step (saveat)

const NSTATE = 12
const iP1 = 1;  const iP2 = 2;  const iC12 = 3;  const iC21 = 4
const iX1 = 5;  const iX2 = 6;  const iQ12 = 7;  const iQ21 = 8
const iT12 = 9; const iT21 = 10; const iU = 11;  const iV = 12
const STATE_NAMES = ["P1", "P2", "C12", "C21", "X1", "X2", "Q12", "Q21", "T12", "T21", "u", "v"]

# -----------------------------------------------------------------------------
# 2. Baseline parameters
# -----------------------------------------------------------------------------
"""
    base_params() -> NamedTuple

Baseline weekday-commute parameter set.  Per-corridor quantities are 2-tuples
indexed by direction `k` (1: patch 1→2, 2: patch 2→1); `hpk` and the weight
tuples `w*` parameterise the bimodal diurnal profiles (AM / PM peak hour and
their relative heights, see `diurnal`).  Scenario files override a subset of
these fields with `merge(base_params(), overrides)`.

Units: time in hours, distance in miles, emissions in grams of CO2.

| field    | meaning                                                   |
|----------|-----------------------------------------------------------|
| M, Nveh  | total population [people], private fleet [vehicles]       |
| L, Vf    | corridor length [mi], free-flow speed [mi/h]; μ = Vf / L  |
| β        | congestion sensitivity 1/c* [1/fleet-fraction] (Underwood)|
| α        | congestion-aversion sensitivity relative to the slowdown  |
| θ        | vehicle occupancy [people/vehicle]                        |
| ρroad    | road-eligible population share                            |
| γroad    | off-peak road trip-generation rate [1/h]                  |
| Δroad    | peak road trip-generation amplitude [1/h]                 |
| mroad    | peak sharpness exponent of the road demand window         |
| ε0, η    | free-flow emission factor [g/veh-mi], congestion elasticity|
| Lrail    | rail route length [mi]; μtr = 1/(train travel time) [1/h] |
| ρtrain   | rail-eligible share; γtrain, Δtrain, mtrain as for road   |
| n0, Δn   | base / peak-amplitude train frequency [trains/h]          |
| Kstar    | seats per train [people]; κ boarding-rate constant [1/h]  |
| εrail    | rail emission factor [g/train-mi]                         |
"""
function base_params()
    return (
        # ---- population and fleet -------------------------------------------
        M      = 60_000.0,
        Nveh   = 54_000.0,
        # ---- road corridors (k = 1: 1→2, k = 2: 2→1) ------------------------
        L      = (12.0, 12.0),
        Vf     = (75.0, 75.0),
        β      = (13.5, 12.0),
        α      = (3.0, 5.0),
        θ      = (1.25, 1.20),
        ρroad  = (0.65, 0.65),
        γroad  = (0.005, 0.005),
        Δroad  = (0.30, 0.30),
        mroad  = 8.0,
        hpk    = (8.0, 17.0),                     # AM / PM peak hours
        wroad  = ((1.0, 0.0), (0.0, 1.0)),      # (AM, PM) weights per direction
        ε0     = (400.0, 400.0),
        η      = (0.5, 0.5),
        # ---- rail -----------------------------------------------------------
        Lrail  = (13.0, 13.0),
        μtr    = (1.8, 1.8),
        ρtrain = (0.30, 0.30),
        γtrain = (0.005, 0.005),
        Δtrain = (2.35, 2.35),
        mtrain = 8.0,
        wtrain = ((1.0, 0.0), (0.0, 1.0)), # (AM, PM) weights per direction per direction
        n0     = (4.0, 4.0),
        Δn     = (8.0, 8.0),
        mn     = 8.0,
        wn     = ((1.0, 0.0), (0.0, 1.0)),        # trains shuttle: symmetric schedule
        Kstar  = (200.0, 200.0),
        κ      = 1.8,
        εrail  = (12_000.0, 12_000.0), # Emission factor (to be searched in papers/reports add reference)
    )
end

# -----------------------------------------------------------------------------
# 3. Transfer / response functions
# -----------------------------------------------------------------------------
"""
    bump(u, v, φ, m) -> Real

Raised-cosine window driven by the clock state `(u, v)`:

    bump = ((1 + u cos φ + v sin φ) / 2)^m = cos^{2m}((ϑ − φ)/2)   on the unit circle,

where ϑ is the clock phase and φ = Ω·h the phase of the peak hour h.  The
projection identity u cos φ + v sin φ = cos(ϑ − φ) is linear in the state, so
no inverse trigonometry is needed.  The base is clamped to [0, 1] so the window
is structurally non-negative even off the limit cycle; `m` controls sharpness.
"""
@inline bump(u, v, φ, m) = clamp((1 + u * cos(φ) + v * sin(φ)) / 2, 0.0, 1.0)^m

"""
    diurnal(u, v, g0, Δ, m, hpk, w) -> Real

Bimodal (AM + PM) diurnal profile

    g(u, v) = g0 + Δ · [ w₁ bump(φ_AM) + w₂ bump(φ_PM) ],   φ = Ω · hpk,

with floor `g0`, amplitude `Δ`, sharpness `m`, peak hours `hpk = (h_AM, h_PM)`
and peak weights `w = (w_AM, w_PM)`.  Non-negativity is preserved under the
sum because each window lies in [0, 1].
"""
@inline function diurnal(u, v, g0, Δ, m, hpk, w)
    s = w[1] * bump(u, v, Ω * hpk[1], m) + w[2] * bump(u, v, Ω * hpk[2], m)
    return g0 + Δ * s
end

"""
    exitrate(μ, β, c) -> Real

Congested per-capita corridor exit rate μ e^{−β c} (Underwood speed–density
law): each marginal vehicle removes a fixed *proportion* of the prevailing
speed.  `c` is the corridor occupancy, `β = 1/c*` the inverse jam capacity.
"""
@inline exitrate(μ, β, c) = μ * exp(-β * c)

"""
    arrive(μ, β, c) -> Real

Arrival flux out of a corridor, c · μ e^{−β c} [fleet fraction / h].  It is
unimodal in `c` with maximum μ/(e β) at c = 1/β (the corridor's capacity).
"""
@inline arrive(μ, β, c) = c * exitrate(μ, β, c)

"""
    aversion(α, β, c) -> Real

Fraction of would-be travellers who still depart at congestion level β c,
e^{−α β c}: the survival function of an exponentially distributed congestion
tolerance with mean 1/α.  α = 1 is the distinguished value at which departure
suppression exactly matches the physical slowdown; α > 1 makes congestion
self-limiting, α < 1 admits breakdown and hysteresis.
"""
@inline aversion(α, β, c) = exp(-α * β * c)

"""
    speed(Vf, β, c) -> Real

Mean corridor speed Vf e^{−β c} [mi/h] (exit rate × corridor length).
"""
@inline speed(Vf, β, c) = Vf * exp(-β * c)

"""
    eroad(ε0, L, μ, η, β, c, N) -> Real

Road CO2 emission rate of one corridor [g/h].  Vehicle-miles per hour are
N c · V = N c L μ e^{−β c}; the speed-dependent emission factor is
ε(V) = ε0 (Vf / V)^η = ε0 e^{η β c}, hence

    E = ε0 L μ N c e^{−(1 − η) β c}.
"""
@inline eroad(ε0, L, μ, η, β, c, N) = ε0 * L * μ * N * c * exp(-(1 - η) * β * c)

"""
    erail(ε, L, n) -> Real

Rail CO2 emission rate ε L n [g/h] for `n` trains per hour on a route of length
`L` with emission factor `ε` [g/train-mi] (depends on traction energy source).
"""
@inline erail(ε, L, n) = ε * L * n

"""
    capacity(n, K, M) -> Real

Seat capacity offered per hour, n K / M, as a population fraction per hour.
"""
@inline capacity(n, K, M) = n * K / M

"""
    boarding(κ, Q, cap) -> Real

Boarding flux min(κ Q, cap): platform-limited (rate constant κ, mean wait 1/κ)
or seat-limited when the queue drain κ Q exceeds the scheduled capacity.
"""
@inline boarding(κ, Q, cap) = min(κ * Q, cap)

# -----------------------------------------------------------------------------
# 4. System dynamics
# -----------------------------------------------------------------------------
"""
    fluxes(y, p) -> NamedTuple

Instantaneous fluxes and observables for state `y` and parameters `p`; the
single source of truth shared by `rhs!` and `diagnostics`.  All entries are
2-tuples over directions k ∈ {1: 1→2, 2: 2→1} with origin patch o(k) = k:

    D   = γroad_k(u,v) e^{−α_k β_k C_k} min(P_o, ρroad_k X_o / ϑ_k)   road departures [fleet/h]
    A   = μ_k C_k e^{−β_k C_k}                                           road arrivals   [fleet/h]
    Dem = γtrain_k(u,v) ρtrain_k X_o                                     rail demand     [pop/h]
    cap = n_k(u,v) K*_k / M                                              seat capacity   [pop/h]
    B   = min(κ Q_k, cap_k)                                              boarding        [pop/h]
    Arr = μtr_k T_k                                                      rail arrivals   [pop/h]
    V, Er, Et                                                            speed, road and rail CO2 rates
    gro, gtr, ntr                                                        diurnal road rate, rail rate, train frequency
    ϑ   = θ Nveh / M                                                     people-fraction carried per fleet-fraction
    veh = min(P_o, ρroad X_o / ϑ)                                        effective vehicles available

The `min` in `veh` enforces vehicle availability: departures can exceed neither
the parked fleet nor the vehicles needed by the road-eligible residents.
"""
@inline function fluxes(y, p)
    @inbounds begin
        P = (y[iP1], y[iP2]);   C = (y[iC12], y[iC21])
        X = (y[iX1], y[iX2]);   Q = (y[iQ12], y[iQ21]);   T = (y[iT12], y[iT21])
        u = y[iU];  v = y[iV]
    end
    ϑ   = p.θ .* (p.Nveh / p.M)                       # unit conversion people ↔ vehicles
    μ   = p.Vf ./ p.L                                  # free-flow exit rate [1/h]
    # diurnal forcing evaluated on the clock state (skew-product coupling)
    gro = ntuple(k -> diurnal(u, v, p.γroad[k],  p.Δroad[k],  p.mroad,  p.hpk, p.wroad[k]),  2)
    gtr = ntuple(k -> diurnal(u, v, p.γtrain[k], p.Δtrain[k], p.mtrain, p.hpk, p.wtrain[k]), 2)
    ntr = ntuple(k -> diurnal(u, v, p.n0[k],     p.Δn[k],     p.mn,     p.hpk, p.wn[k]),     2)
    # road: availability-limited, congestion-averse departures; congested arrivals
    veh = ntuple(k -> min(P[k], p.ρroad[k] * X[k] / ϑ[k]), 2)
    D   = ntuple(k -> gro[k] * aversion(p.α[k], p.β[k], C[k]) * veh[k], 2)
    A   = ntuple(k -> arrive(μ[k], p.β[k], C[k]), 2)
    # rail: demand → queue → boarding (capacity-limited) → on-board → arrival
    Dem = ntuple(k -> gtr[k] * p.ρtrain[k] * X[k], 2)
    cap = ntuple(k -> capacity(ntr[k], p.Kstar[k], p.M), 2)
    B   = ntuple(k -> boarding(p.κ, Q[k], cap[k]), 2)
    Arr = ntuple(k -> p.μtr[k] * T[k], 2)
    # observables (no feedback on the dynamics)
    V   = ntuple(k -> speed(p.Vf[k], p.β[k], C[k]), 2)
    Er  = ntuple(k -> eroad(p.ε0[k], p.L[k], μ[k], p.η[k], p.β[k], C[k], p.Nveh), 2)
    Et  = ntuple(k -> erail(p.εrail[k], p.Lrail[k], ntr[k]), 2)
    return (; D, A, Dem, B, Arr, cap, V, Er, Et, gro, gtr, ntr, ϑ, veh)
end

"""
    rhs!(du, y, p, t)

In-place right-hand side of the two-patch road + rail system (12 states, see
the file header for the index map).  With k' the reverse corridor of k:

    dP_o/dt  = A_k' − D_k                        (vehicles parked in the origin patch)
    dC_k/dt  = D_k  − A_k                        (vehicles in transit)
    dX_o/dt  = ϑ_k' A_k' − ϑ_k D_k + Arr_k' − Dem_k   (people: road and rail exchange)
    dQ_k/dt  = Dem_k − B_k                       (station queue)
    dT_k/dt  = B_k − Arr_k                       (people aboard)
    du/dt    = u(1 − r²) − Ω v,  dv/dt = v(1 − r²) + Ω u,  r² = u² + v²   (24-h Hopf clock)

The clock receives no feedback, so the traffic block is a periodically driven
system.  Both conservation laws hold identically because every flux enters
once with each sign.  The time argument `t` is unused (autonomous system).
"""
function rhs!(du, y, p, t)
    f = fluxes(y, p)
    D, A, Dem, B, Arr, ϑ = f.D, f.A, f.Dem, f.B, f.Arr, f.ϑ
    @inbounds begin
        u = y[iU];  v = y[iV];  r2 = u * u + v * v
        # --- vehicles: patch stocks gain reverse-corridor arrivals, lose departures
        du[iP1]  = A[2] - D[1]
        du[iP2]  = A[1] - D[2]
        du[iC12] = D[1] - A[1]
        du[iC21] = D[2] - A[2]
        # --- people: road arrivals/departures (× occupancy ϑ) and rail arrivals/demand
        du[iX1]  = ϑ[2] * A[2] - ϑ[1] * D[1] + Arr[2] - Dem[1]
        du[iX2]  = ϑ[1] * A[1] - ϑ[2] * D[2] + Arr[1] - Dem[2]
        du[iQ12] = Dem[1] - B[1]
        du[iQ21] = Dem[2] - B[2]
        du[iT12] = B[1] - Arr[1]
        du[iT21] = B[2] - Arr[2]
        # --- clock: Hopf normal form with globally attracting unit circle
        du[iU] = u * (1 - r2) - Ω * v
        du[iV] = v * (1 - r2) + Ω * u
    end
    return nothing
end

"""
    init_state(p) -> Vector{Float64}

Midnight initial condition: 90 % of the fleet and 85 % of the population in
the residential patch 1, empty corridors, queues and trains, clock phase
ϑ₀ = 0 (so simulation time t is the hour of day modulo 24).  Both invariants
start at exactly 1.
"""
function init_state(p)
    y0 = zeros(NSTATE)
    y0[iP1] = 0.90;  y0[iP2] = 0.10
    y0[iX1] = 0.85;  y0[iX2] = 0.15
    y0[iU]  = 1.0;   y0[iV]  = 0.0
    return y0
end

"""
    solve_scenario(p; alg = Tsit5(), tspan, saveat = DT, reltol = 1e-8, abstol = 1e-10)

Build and integrate the `ODEProblem` for parameter set `p`.  The system is
non-stiff (fastest rate ≈ μ ≈ 6 /h) so the explicit `Tsit5()` is the default;
`Rodas5P()` can be passed as `alg` for stiff variants (e.g. very large κ or μ).
Dense output is sampled every `saveat` hours.
"""
function solve_scenario(p; alg = Tsit5(), tspan = (0.0, NDAYS * T_DAY), saveat = DT,
                        reltol = 1e-8, abstol = 1e-10)
    y0   = init_state(p)
    prob = ODEProblem(rhs!, y0, tspan, p)
    sol  = solve(prob, alg; reltol, abstol, saveat, maxiters = 10^7)
    return sol
end
