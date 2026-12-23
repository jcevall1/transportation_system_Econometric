#!/usr/bin/env julia
# =============================================================================
#  two_patch_inconvenience.jl
#
#  Two-patch coupled traffic / transit / emissions model with income strata,
#  and a formal *inconvenience* (unmet-rail-demand) functional.
#
#  MODEL  (see Sections "Public Transportation" and "Two Patches with Corridors
#  and Public Transportation" of the manuscript)
#
#    road   :  P_i   vehicles parked in patch i          (fleet-normalised)
#              C_ij  vehicles in transit i -> j          (fleet-normalised)
#    rail   :  Q_ijc passengers queued at station i->j, class c   (M-normalised)
#              T_ijc passengers riding   i->j, class c           (M-normalised)
#    people :  X_ic  people present in patch i, class c          (M-normalised)
#              Y_ij  class-L people currently inside corridor ij (M-normalised)
#
#  INCONVENIENCE FUNCTIONAL (the object this script is built around)
#
#      I_ijc = int_T [ dem_ijc(t) - brd_ijc(t) ]_+ dt         [people per day]
#
#  Because dQ/dt = dem - brd, I_ijc is *exactly* the total rise of the platform
#  queue over the day: the cumulative number of travellers who wanted a train
#  and did not get one at the moment they wanted it.  It is accumulated as four
#  extra ODE states (D12L,D12H,D21L,D21H) so that the value is exact to solver
#  tolerance rather than to quadrature error on a saved grid.  The *support* of
#  the integrand (the crossing times t0, t1 of dem = brd) is recovered
#  separately by `deficit_windows`.
#
#  Author : senior scientific-computing template
#  Julia  : >= 1.9
#  Deps   : DifferentialEquations, Plots, Printf, Statistics, LinearAlgebra,
#           DelimitedFiles
# =============================================================================

using DifferentialEquations
using Plots
using Printf
using Statistics
using LinearAlgebra
using DelimitedFiles

# -----------------------------------------------------------------------------
# 0.  GLOBAL CONSTANTS
# -----------------------------------------------------------------------------

const T24 = 24.0                 # length of the diurnal cycle                [h]
const OM  = 2pi / T24            # clock angular frequency  omega = 2 pi / T   [1/h]
const NY  = 24                   # dimension of the state vector y
const G2K = 1.0e-3               # grams -> kilograms

"State-vector index map.  `y[IX.C12]` is far safer than `y[3]`."
const IX = (
    P1   = 1,  P2   = 2,          # parked vehicles, patch 1 / 2
    C12  = 3,  C21  = 4,          # vehicles in corridor 1->2 / 2->1
    X1L  = 5,  X1H  = 6,          # people in patch 1, low / high income
    X2L  = 7,  X2H  = 8,          # people in patch 2, low / high income
    Q12L = 9,  Q12H = 10,         # station queue 1->2, low / high
    Q21L = 11, Q21H = 12,         # station queue 2->1, low / high
    T12L = 13, T12H = 14,         # on-board 1->2, low / high
    T21L = 15, T21H = 16,         # on-board 2->1, low / high
    Y12  = 17, Y21  = 18,         # low-income people inside corridor 12 / 21
    ER   = 19, ET   = 20,         # cumulative CO2: road / rail            [kg]
    D12L = 21, D12H = 22,         # cumulative unmet rail demand 1->2
    D21L = 23, D21H = 24,         # cumulative unmet rail demand 2->1
)

"Column order used by every 4-column diagnostic matrix."
const LAB4 = ["1->2 low", "1->2 high", "2->1 low", "2->1 high"]

"Colour-blind-safe scenario palette (one hue per scenario, used everywhere)."
const PAL = [RGB(0.15, 0.40, 0.68),   # baseline        - blue
             RGB(0.15, 0.55, 0.28),   # transit         - green
             RGB(0.75, 0.18, 0.15),   # disruption      - red
             RGB(0.48, 0.25, 0.65)]   # demand mgmt     - purple

# ---- artefact directory ------------------------------------------------------
# Mirrors the convention of scripts/scenarios.jl: artefacts go to <repo>/results.
# `ROOT` walks one level up when this file sits in `scripts/` or `src/`, so the
# target is the same whether the script is run from the repository root, from
# `scripts/`, or `include`d from the REPL.  If `scenarios.jl` has already been
# loaded, its `OUTDIR` wins, so both pipelines write side by side.
const ROOT = basename(@__DIR__) in ("scripts", "src") ? dirname(@__DIR__) : @__DIR__
const OUT  = (@isdefined(OUTDIR) && OUTDIR isa AbstractString) ? OUTDIR :
             joinpath(ROOT, "results")


# =============================================================================
# 1.  AUXILIARY TRANSFER FUNCTIONS
#     Each is scalar, allocation-free and @inline-able so it can sit inside the
#     right-hand side without penalty.
# =============================================================================

"""
    rc(t, h, m) -> Float64

**Raised-cosine diurnal kernel.**

```math
rc(t;h,m) = \\left[\\frac{1+\\cos\\!\\big(\\omega (t-h)\\big)}{2}\\right]^{m},
\\qquad \\omega = 2\\pi/24 .
```

Properties used throughout:

* `rc ∈ [0,1]` for every `t`, so non-negativity of any rate built from it is
  *structural*, not enforced by clipping;
* it peaks exactly at clock hour `h` (and at `h ± 24`);
* `m ≥ 1` controls peak sharpness: `m = 1` is a broad sinusoidal peak,
  `m = 4` a commuter-like spike of effective width `≈ 24/(2\\sqrt{m})` hours.

This is the limit-cycle evaluation of eq. (raisedcos) of the manuscript: on the
invariant circle `r = 1` of the Hopf clock, `u cos φ + v sin φ = cos(ϑ - φ)`,
so the Cartesian projection and this closed form coincide.

# Arguments
- `t::Real` : time [h]
- `h::Real` : clock hour of the peak [h]
- `m::Real` : sharpness exponent, `m ≥ 1`
"""
@inline rc(t, h, m) = ((1 + cos(OM * (t - h))) / 2)^m

"""
    gam(t, g0, dg, h, m) -> Float64

**Periodic per-capita trip-generation rate** `γ(t) = g0 + dg · rc(t;h,m)`.

`g0` is the floor (off-peak propensity to depart, `[1/h]`) and `dg` the peak
amplitude, so `γ ∈ [g0, g0+dg]`.  Used for both the rail demand
`γ^{train}_{ij}` and the road demand `γ^{road}_{ij}`.
"""
@inline gam(t, g0, dg, h, m) = g0 + dg * rc(t, h, m)

"""
    ntr(t, n0, dn, h1, h2, m) -> Float64

**Scheduled train frequency** `n_{ij}(t)` [trains/h], bimodal:

```math
n(t) = n_0 + \\Delta n\\,\\big[ rc(t;h_1,m) + rc(t;h_2,m) \\big].
```

Both commute peaks are served in both directions (rolling stock is shared), so
a single bimodal schedule drives both corridors.  Non-negativity is preserved
under addition of raised cosines.
"""
@inline ntr(t, n0, dn, h1, h2, m) = n0 + dn * (rc(t, h1, m) + rc(t, h2, m))

"""
    smin(a, b, eps) -> Float64

**Smooth minimum** (hyperbolic regularisation of `min`):

```math
\\mathrm{smin}(a,b) = \\tfrac{1}{2}\\Big(a+b-\\sqrt{(a-b)^2+\\varepsilon^2}\\Big).
```

Exactly `min(a,b)` whenever `|a-b| ≫ ε`, and `C^∞` everywhere.  The model uses
`min` twice — boarding `min(κQ, K)` and vehicle availability `min(P, X/(θν))` —
and a kinked right-hand side forces adaptive integrators into repeated step
rejection at the kink.  With `ε = 1e-7` the worst-case bias is `ε/2 = 5e-8`,
five orders of magnitude below any flux in the model.
"""
@inline smin(a, b, eps) = 0.5 * (a + b - sqrt((a - b)^2 + eps^2))

"""
    pos(x, eps) -> Float64

**Smooth positive part** `[x]_+ ≈ ½(x + √(x²+ε²))`.

This is the integrand of the inconvenience functional.  Same regularisation
argument as `smin`; `pos(x,0) = max(x,0)` in the limit.
"""
@inline pos(x, eps) = 0.5 * (x + sqrt(x * x + eps * eps))

"""
    vspd(vf, bet, C) -> Float64

**Underwood speed–density law** `V = V^f e^{-βC}`.

Follows from each marginal vehicle degrading speed by a fixed *multiplicative*
factor `(1-δ)` independently of the others: `V = V^f (1-δ)^C = V^f e^{-βC}`
with `β = -ln(1-δ)`.  `β = 1/C*` where `C*` is the jam capacity, so `βC` is the
dimensionless congestion level.
"""
@inline vspd(vf, bet, C) = vf * exp(-bet * C)

"""
    efac(e0, eta, bet, C) -> Float64

**Speed-dependent emission factor** `ε(V) = ε⁰ (V^f/V)^η = ε⁰ e^{ηβC}` [g/mi].

`η ≥ 0` is the *congestion elasticity of emissions*: `η = 0` makes the factor
speed-independent, `η ≈ 0.5–0.8` reproduces the measured penalty of
stop-and-go operation for light-duty fleets.
"""
@inline efac(e0, eta, bet, C) = e0 * exp(eta * bet * C)

"""
    trapz(x, y) -> Float64

Composite trapezoidal quadrature on a (possibly non-uniform) grid `x`.
Used only for post-processing reductions; the inconvenience functional itself
is integrated by the ODE solver.
"""
function trapz(x::AbstractVector, y::AbstractVector)
    s = 0.0
    @inbounds for k in 1:(length(x) - 1)
        s += 0.5 * (y[k] + y[k + 1]) * (x[k + 1] - x[k])
    end
    return s
end


# =============================================================================
# 2.  FLUXES  (shared by the right-hand side and by the diagnostics)
# =============================================================================

"""
    flux(y, p, t) -> NamedTuple

Evaluate **every instantaneous flux** of the model at state `y`, parameters `p`
and time `t`.  Returns an `isbits` `NamedTuple` (stack allocated, zero heap
traffic), so the same code path serves `rhs!` and `diagnostics` and the two can
never drift apart.

## Rail block (per direction, per class `c ∈ {L,H}`)

```math
\\mathrm{dem}_{ijc} = \\gamma^{tr}_{ij}(t)\\,\\rho^{tr}_{ic} X_{ic},
\\qquad
K_{ij}(t) = n_{ij}(t)\\,\\frac{K^{*}_{ij}}{M},
\\qquad
B_{ij} = \\min\\!\\big(\\kappa\\,(Q_{ijL}+Q_{ijH}),\\; K_{ij}(t)\\big).
```

Seats are a *shared* resource.  The platform is modelled as a random-order
queue, so the realised boarding of class `c` is its share of the queue,
`B_{ijc} = B_{ij} Q_{ijc}/(Q_{ijL}+Q_{ijH})`.  This is the only place where the
income strata interact, and it is what makes the inconvenience metric
distributionally interesting: a class that queues more also boards more, but a
class with a *higher* mode share loads the same ceiling harder.

## Road block (aggregated over classes, allocated back pro rata)

```math
F_{ij} = \\gamma^{rd}_{ij}(t)\\,e^{-\\alpha_i\\beta_{ij}C_{ij}}
         \\min\\!\\Big(P_i,\\ \\frac{x^{rd}_i}{\\theta_{ij}\\nu}\\Big),
\\qquad
A_{ij} = \\mu_{ij} C_{ij} e^{-\\beta_{ij} C_{ij}} .
```

`F` and `A` are *vehicle* fluxes (fleet-normalised).  `x^{rd}_i = Σ_c ρ^{rd}_{ic}X_{ic}`
is the road-eligible headcount; dividing by `θν` converts people to
fleet-normalised vehicles (`ν = N_veh/M` vehicles per person, `θ` people per
vehicle).  The corresponding *people* fluxes are `θ ν F` and `θ ν A`.
`r_{ij} = μ_{ij}e^{-β_{ij}C_{ij}}` is the per-capita corridor exit rate, so
class-L arrivals are `r_{ij} Y_{ij}` exactly — this is what keeps each income
class conserved to machine precision even though the corridor carries a mix.

## Emissions

```math
E^{rd}_{ij} = \\varepsilon^{0} L_{ij}\\mu_{ij} N_{veh}\\,C_{ij}\\,
              e^{-(1-\\eta)\\beta_{ij}C_{ij}}
\\quad[\\mathrm{g/h}],
\\qquad
E^{rl}_{ij} = L^{rail}_{ij}\\,n_{ij}(t)\\,\\varepsilon^{tr}
\\quad[\\mathrm{g/h}].
```

The road form is vehicle-miles per hour (`N_veh C · V`) times the
speed-dependent factor `ε⁰e^{ηβC}`, whence the single exponent `-(1-η)βC`.
"""
@inline function flux(y, p, t)
    # --- unpack with a non-negativity guard (states are physically in R_+) ---
    P1  = max(y[IX.P1],  0.0); P2  = max(y[IX.P2],  0.0)
    C12 = max(y[IX.C12], 0.0); C21 = max(y[IX.C21], 0.0)
    X1L = max(y[IX.X1L], 0.0); X1H = max(y[IX.X1H], 0.0)
    X2L = max(y[IX.X2L], 0.0); X2H = max(y[IX.X2H], 0.0)
    Q12L= max(y[IX.Q12L],0.0); Q12H= max(y[IX.Q12H],0.0)
    Q21L= max(y[IX.Q21L],0.0); Q21H= max(y[IX.Q21H],0.0)
    T12L= max(y[IX.T12L],0.0); T12H= max(y[IX.T12H],0.0)
    T21L= max(y[IX.T21L],0.0); T21H= max(y[IX.T21H],0.0)
    Y12 = max(y[IX.Y12], 0.0); Y21 = max(y[IX.Y21], 0.0)

    ep = p.eps; qe = p.qeps; nu = p.nu

    # ---------------------------------------------------------------- RAIL --
    gT12 = gam(t, p.gt0, p.gtA, p.hT12, p.mT)      # trip-generation 1->2 [1/h]
    gT21 = gam(t, p.gt0, p.gtA, p.hT21, p.mT)      # trip-generation 2->1 [1/h]

    d12L = gT12 * p.rT1L * X1L                      # rail demand, people/h (norm.)
    d12H = gT12 * p.rT1H * X1H
    d21L = gT21 * p.rT2L * X2L
    d21H = gT21 * p.rT2H * X2H

    n12 = ntr(t, p.n0, p.nA, p.hN1, p.hN2, p.mN)   # trains/h, direction 1->2
    n21 = ntr(t, p.n0, p.nA, p.hN1, p.hN2, p.mN)   # trains/h, direction 2->1
    K12 = n12 * p.kseat / p.M                       # seat-supply rate (norm.) [1/h]
    K21 = n21 * p.kseat / p.M

    Qs12 = Q12L + Q12H; Qs21 = Q21L + Q21H          # total platform load
    B12  = smin(p.kap * Qs12, K12, ep)              # realised boarding 1->2
    B21  = smin(p.kap * Qs21, K21, ep)
    s12L = (Q12L + 0.5qe) / (Qs12 + qe)             # random-order queue share
    s21L = (Q21L + 0.5qe) / (Qs21 + qe)
    b12L = s12L * B12;  b12H = (1 - s12L) * B12     # per-class boarding
    b21L = s21L * B21;  b21H = (1 - s21L) * B21

    a12L = p.muT * T12L; a12H = p.muT * T12H        # rail arrivals = T/travel-time
    a21L = p.muT * T21L; a21H = p.muT * T21H

    # ---------------------------------------------------------------- ROAD --
    gR12 = gam(t, p.gr0, p.grA, p.hR12, p.mR)       # road trip-generation [1/h]
    gR21 = gam(t, p.gr0, p.grA, p.hR21, p.mR)

    xR1 = p.rR1L * X1L + p.rR1H * X1H               # road-eligible headcount, patch 1
    xR2 = p.rR2L * X2L + p.rR2H * X2H
    w1L = (p.rR1L * X1L + 0.5qe) / (xR1 + qe)       # class-L share of that pool
    w2L = (p.rR2L * X2L + 0.5qe) / (xR2 + qe)

    # departures: congestion-averse, capped by fleet *and* by people to carry
    F12 = gR12 * exp(-p.alp1 * p.bet12 * C12) * smin(P1, xR1 / (p.the12 * nu), ep)
    F21 = gR21 * exp(-p.alp2 * p.bet21 * C21) * smin(P2, xR2 / (p.the21 * nu), ep)

    r12 = p.mu12 * exp(-p.bet12 * C12)              # per-capita corridor exit rate
    r21 = p.mu21 * exp(-p.bet21 * C21)
    A12 = r12 * C12; A21 = r21 * C21                # vehicle arrival fluxes

    pF12 = p.the12 * nu * F12; pF21 = p.the21 * nu * F21   # people departing by car
    pA12 = p.the12 * nu * A12; pA21 = p.the21 * nu * A21   # people arriving  by car
    qA12 = r12 * Y12;          qA21 = r21 * Y21            # of which, class L

    # ----------------------------------------------------------- EMISSIONS --
    erd = p.e0 * p.L12 * p.mu12 * p.nu * p.M * C12 * exp(-(1 - p.eta) * p.bet12 * C12) +
          p.e0 * p.L21 * p.mu21 * p.nu * p.M * C21 * exp(-(1 - p.eta) * p.bet21 * C21)
    erl = p.LR12 * n12 * p.eT + p.LR21 * n21 * p.eT

    return (; d12L, d12H, d21L, d21H,
              b12L, b12H, b21L, b21H,
              a12L, a12H, a21L, a21H,
              K12, K21, n12, n21, B12, B21,
              F12, F21, A12, A21, r12, r21,
              pF12, pF21, pA12, pA21, qA12, qA21,
              w1L, w2L, C12, C21, erd, erl)
end


# =============================================================================
# 3.  SYSTEM DYNAMICS
# =============================================================================

"""
    rhs!(du, y, p, t)

**In-place right-hand side of the 24-dimensional vector field.**

State layout (see `IX`):

| idx | symbol | meaning | units |
|----:|:-------|:--------|:------|
| 1–2 | `P1,P2` | parked vehicles | fleet fraction |
| 3–4 | `C12,C21` | vehicles in transit | fleet fraction |
| 5–8 | `X_{ic}` | people in patch `i`, class `c` | population fraction |
| 9–12 | `Q_{ijc}` | platform queue | population fraction |
| 13–16 | `T_{ijc}` | on-board passengers | population fraction |
| 17–18 | `Y_{ij}` | class-L people inside corridor `ij` | population fraction |
| 19–20 | `ER,ET` | cumulative road / rail CO₂ | kg |
| 21–24 | `D_{ijc}` | cumulative unmet rail demand | population fraction |

Equations:

```math
\\dot P_i   = \\textstyle\\sum_j A_{ji} - \\sum_j F_{ij},  \\qquad
\\dot C_{ij} = F_{ij} - A_{ij},
```
```math
\\dot Q_{ijc} = \\mathrm{dem}_{ijc} - B_{ijc}, \\qquad
\\dot T_{ijc} = B_{ijc} - \\mu^{tr} T_{ijc},
```
```math
\\dot X_{ic} = \\underbrace{\\mu^{tr}T_{jic}}_{\\text{rail in}}
             + \\underbrace{r_{ji}\\,(\\text{class-}c\\text{ part of }C_{ji})}_{\\text{road in}}
             - \\underbrace{\\theta\\nu F_{ij}\\,w_{ic}}_{\\text{road out}}
             - \\underbrace{\\mathrm{dem}_{ijc}}_{\\text{rail out}},
```
```math
\\dot Y_{ij} = \\theta_{ij}\\nu F_{ij} w_{iL} - r_{ij} Y_{ij},
\\qquad
\\dot D_{ijc} = \\big[\\mathrm{dem}_{ijc} - B_{ijc}\\big]_{+}.
```

Two exact invariants are built in and are used as a numerical audit:

* people: `Σ X + Σ Q + Σ T + ν(θ₁₂C₁₂ + θ₂₁C₂₁) = 1`;
* fleet:  `P₁ + P₂ + C₁₂ + C₂₁ = 1`.

The `D` block is a pure accumulator (one-way coupling), so appending it changes
no dynamics — it only spares us a quadrature on the saved grid.
"""
function rhs!(du, y, p, t)
    f = flux(y, p, t)

    @inbounds begin
        # ---- vehicles -------------------------------------------------------
        du[IX.P1]  = f.A21 - f.F12            # arrivals from 2->1 minus departures 1->2
        du[IX.P2]  = f.A12 - f.F21
        du[IX.C12] = f.F12 - f.A12            # corridor fills with departures, drains at r*C
        du[IX.C21] = f.F21 - f.A21

        # ---- people in patches ---------------------------------------------
        # patch 1 gains: rail arrivals 2->1 and road arrivals 2->1 (class-split
        # by the corridor's own composition, not by the destination's)
        du[IX.X1L] = f.a21L + f.qA21 - f.pF12 * f.w1L       - f.d12L
        du[IX.X1H] = f.a21H + (f.pA21 - f.qA21) - f.pF12 * (1 - f.w1L) - f.d12H
        du[IX.X2L] = f.a12L + f.qA12 - f.pF21 * f.w2L       - f.d21L
        du[IX.X2H] = f.a12H + (f.pA12 - f.qA12) - f.pF21 * (1 - f.w2L) - f.d21H

        # ---- station queues:  inflow = demand, outflow = realised boarding --
        du[IX.Q12L] = f.d12L - f.b12L
        du[IX.Q12H] = f.d12H - f.b12H
        du[IX.Q21L] = f.d21L - f.b21L
        du[IX.Q21H] = f.d21H - f.b21H

        # ---- on-board:  inflow = boarding, outflow = 1/travel-time ----------
        du[IX.T12L] = f.b12L - p.muT * y[IX.T12L]
        du[IX.T12H] = f.b12H - p.muT * y[IX.T12H]
        du[IX.T21L] = f.b21L - p.muT * y[IX.T21L]
        du[IX.T21H] = f.b21H - p.muT * y[IX.T21H]

        # ---- class-L tracer inside each corridor (keeps strata conserved) ---
        du[IX.Y12] = f.pF12 * f.w1L - f.qA12
        du[IX.Y21] = f.pF21 * f.w2L - f.qA21

        # ---- cumulative emissions, g/h -> kg/h ------------------------------
        du[IX.ER] = f.erd * G2K
        du[IX.ET] = f.erl * G2K

        # ---- inconvenience accumulators: [demand - boarding]_+ --------------
        du[IX.D12L] = pos(f.d12L - f.b12L, p.eps)
        du[IX.D12H] = pos(f.d12H - f.b12H, p.eps)
        du[IX.D21L] = pos(f.d21L - f.b21L, p.eps)
        du[IX.D21H] = pos(f.d21H - f.b21H, p.eps)
    end
    return nothing
end

"""
    y0(p) -> Vector{Float64}

Initial condition at clock midnight: the fleet and the population are mostly
"at home" in patch 1 (residential), corridors, platforms and trains are empty,
and all accumulators start at zero.  Three transient days are discarded before
any diagnostic is taken, so the precise split only sets the length of the
burn-in, not the reported limit cycle.
"""
function y0(p)
    y = zeros(NY)
    y[IX.P1] = 0.78; y[IX.P2] = 0.22           # fleet fractions, sum = 1
    x1, x2   = 0.80, 0.20                      # population fractions, sum = 1
    y[IX.X1L] = p.wL * x1; y[IX.X1H] = p.wH * x1
    y[IX.X2L] = p.wL * x2; y[IX.X2H] = p.wH * x2
    return y
end


# =============================================================================
# 4.  PARAMETERS AND SCENARIOS
# =============================================================================

"""
    BASE

Baseline parameter set (a NamedTuple; scenarios are `merge`-based overrides).

Calibration note: the road block is tuned so that the quasi-equilibrium
`C* = γ^{rd}P/μ` (the `α = 1` branch of Proposition "Departure–arrival balance")
reproduces the manuscript's reported peak speeds, `V = V^f e^{-βC*}`:
`≈ 64 mi/h` baseline, `≈ 70 mi/h` transit-oriented, `≈ 54 mi/h` disrupted.
"""
const BASE = (
    # ---- population and fleet -----------------------------------------------
    M     = 5.0e5,      # total modelled population                   [people]
    nu    = 0.40,       # vehicles per person, ν = N_veh/M            [veh/person]
    wL    = 0.55,       # population share, low-income stratum
    wH    = 0.45,       # population share, high-income stratum

    # ---- road network --------------------------------------------------------
    L12   = 20.0, L21 = 20.0,     # corridor lengths                   [mi]
    vf    = 75.0,                 # free-flow speed (= speed limit)    [mi/h]
    mu12  = 75.0 / 20.0,          # free-flow exit rate V^f/L          [1/h]
    mu21  = 75.0 / 20.0,
    bet12 = 13.5, bet21 = 12.0,   # congestion coefficient β = 1/C*    [-]
    alp1  = 1.0,  alp2  = 1.0,    # congestion aversion in departures  [-]
    the12 = 1.25, the21 = 1.20,   # vehicle occupancy                  [people/veh]
    gr0   = 0.004, grA = 0.090,   # road trip generation floor / peak  [1/h]
    hR12  = 8.0,  hR21 = 18.0,    # road peak hours                    [h]
    mR    = 4.0,                  # road peak sharpness

    # ---- rail network --------------------------------------------------------
    LR12  = 22.0, LR21 = 22.0,    # railway route lengths              [mi]
    kseat = 200.0,                # seats per consist                  [people]
    n0    = 4.0,  nA   = 8.0,     # schedule floor / peak amplitude    [trains/h]
    hN1   = 8.0,  hN2  = 18.0,    # schedule peak hours                [h]
    mN    = 3.0,                  # schedule peak sharpness
    kap   = 1.8,                  # platform-to-seat boarding rate     [1/h]
    muT   = 1.8,                  # 1 / rail travel time               [1/h]
    gt0   = 0.004, gtA = 0.070,   # rail trip generation floor / peak  [1/h]
    hT12  = 7.0,  hT21 = 17.0,    # rail demand peak hours             [h]
    mT    = 4.0,                  # rail demand peak sharpness

    # ---- mode eligibility by patch and class --------------------------------
    rT1L  = 0.45, rT1H = 0.18,    # rail-eligible share, patch 1 low / high
    rT2L  = 0.45, rT2H = 0.18,    # rail-eligible share, patch 2 low / high
    rR1L  = 0.35, rR1H = 0.72,    # road-eligible share, patch 1 low / high
    rR2L  = 0.35, rR2H = 0.72,

    # ---- emissions -----------------------------------------------------------
    e0    = 250.0,     # free-flow CO2 factor, light fleet       [g/veh-mi]
    eta   = 0.60,      # congestion elasticity of emissions      [-]
    eT    = 12000.0,   # rail CO2 factor                         [g/train-mi]

    # ---- welfare weights -----------------------------------------------------
    votL  = 8.0,       # value of travel time, low income        [$/h]
    votH  = 28.0,      # value of travel time, high income       [$/h]
    cdL   = 0.65,      # Cobb-Douglas weight on accessibility, low income
    cdH   = 0.50,      # Cobb-Douglas weight on accessibility, high income

    # ---- numerics -------------------------------------------------------------
    eps   = 1.0e-7,    # smoothing width for smin / pos
    qeps  = 1.0e-12,   # queue-share regulariser
)

"""
    mkp(ov) -> NamedTuple

Build a parameter set by overriding `BASE` with `ov`.  `merge` on NamedTuples
is type-stable and keeps every scenario a *diff* against the baseline, which is
the whole point of the scenario design section: all four runs share structure,
initial condition, corridor geometry and speed limit, and differ only in the
listed entries.
"""
mkp(ov) = merge(BASE, ov)

"""
    SCEN

The three comparative regimes, as a `Vector{NamedTuple}`.

1. **Baseline commute** — unremarkable weekday; road is the default mode.
2. **Transit-oriented** — rail capacity investment: more and bigger trains,
   faster boarding, cleaner rolling stock, demand shifted off the road.
3. **Rail disruption** — service cut to a skeleton and rail demand explicitly
   *reallocated to the road* (not silently vanished), with lower occupancy
   (solo driving) and higher congestion sensitivity.
"""
const SCEN = [
    (name = "Baseline commute",  key = "baseline",  col = PAL[1],
     ov = NamedTuple()),

    (name = "Transit-oriented",  key = "transit",   col = PAL[2],
     ov = (rT1L = 0.62, rT1H = 0.34, rT2L = 0.62, rT2H = 0.34,
           rR1L = 0.22, rR1H = 0.58, rR2L = 0.22, rR2H = 0.58,
           n0 = 8.0, nA = 14.0, kseat = 260.0, kap = 2.4,
           grA = 0.054, bet12 = 9.0, bet21 = 8.0,
           the12 = 1.35, the21 = 1.30, eT = 6000.0)),

    (name = "Rail disruption",   key = "disrupt",   col = PAL[3],
     ov = (rT1L = 0.10, rT1H = 0.03, rT2L = 0.10, rT2H = 0.03,
           rR1L = 0.62, rR1H = 0.88, rR2L = 0.62, rR2H = 0.88,
           n0 = 2.0, nA = 2.0, kap = 1.2,
           grA = 0.135, bet12 = 18.0, bet21 = 16.0,
           the12 = 1.10, the21 = 1.10)),
]


# =============================================================================
# 5.  SOLVER DRIVER
# =============================================================================

"""
    solve_scn(p; days = 5, dt = 0.01) -> ODESolution

Integrate the model for `days` diurnal cycles.

`Tsit5` (5th-order explicit RK with free 4th-order interpolant) is the right
default: the vector field is smooth once `smin`/`pos` are regularised and the
stiffness ratio is modest (fastest rate `μ ≈ 3.75 h⁻¹`, slowest `γ⁰ ≈ 4e-3 h⁻¹`,
ratio `≈ 10³`).  Tight tolerances (`reltol 1e-9`) are affordable at this
dimension and are what lets the conservation audit land at `O(10⁻¹⁵)`.

Switch to `Rodas5P()` (stiffly accurate, L-stable Rosenbrock) if you push `β`
or `κ` an order of magnitude higher, or set `p.eps` below `1e-9`.
`saveat = dt` gives a uniform 36 s grid, dense enough that the crossing times
recovered by `deficit_windows` are accurate to `O(dt²)`.
"""
function solve_scn(p; days = 5, dt = 0.01)
    tspan = (0.0, days * T24)
    prob  = ODEProblem(rhs!, y0(p), tspan, p)
    return solve(prob, Tsit5(); saveat = dt, reltol = 1e-9, abstol = 1e-12,
                 maxiters = 10^8)
end


# =============================================================================
# 6.  THE INCONVENIENCE FUNCTIONAL AND ITS SUPPORT
# =============================================================================

"""
    deficit_windows(t, dem, brd; tol = 1e-12) -> Vector{NamedTuple}

**Extract every maximal interval on which demand exceeds boarding**, i.e. the
connected components of `supp([dem - brd]_+)`, together with their geometry.

For `g(t) = dem(t) - brd(t)` this returns, per component `w`,

| field | meaning |
|:------|:--------|
| `t0`  | opening crossing `g(t0⁻) ≤ 0 < g(t0⁺)` — *the x-value requested* |
| `t1`  | closing crossing `g(t1⁻) > 0 ≥ g(t1⁺)` |
| `dur` | `t1 - t0`, the duration of unmet demand [h] |
| `area`| `∫_{t0}^{t1} g dt`, the inconvenience carried by this window |
| `tpk` | `argmax g` — the instant of worst service |
| `dpk` | `max g` — the worst instantaneous shortfall [people/h] |
| `tbar`| `∫ t g dt / ∫ g dt`, the *centroid* of the shortfall |

The crossings are located by linear interpolation of `g` between the two
bracketing samples, `t0 = t_{k-1} + h·g_{k-1}/(g_{k-1}-g_k)`, which is second-order
accurate on a uniform grid.  The area is then trapezoidal on the augmented node
set `[t0, t_i … t_j, t1]` with the end values pinned to zero, so the triangular
end caps are counted exactly rather than truncated at the sample.

`tbar` is the single most useful scalar "x-value" for comparing scenarios: `tpk`
is sensitive to the shape of the peak, whereas the centroid summarises *when*
during the day the burden is incurred and moves smoothly under parameter change.
"""
function deficit_windows(t::AbstractVector, dem::AbstractVector,
                         brd::AbstractVector; tol = 1e-12)
    g = dem .- brd
    n = length(t)
    W = NamedTuple[]
    i = 1
    while i <= n
        if g[i] > tol
            # --- walk to the end of this positive run -------------------------
            j = i
            while j < n && g[j + 1] > tol
                j += 1
            end

            # --- augmented node set with interpolated zero crossings ----------
            ts = Float64[]; gs = Float64[]
            if i > 1
                dg = g[i] - g[i - 1]
                t0 = abs(dg) < 1e-300 ? t[i] :
                     t[i - 1] + (t[i] - t[i - 1]) * (-g[i - 1] / dg)
                push!(ts, t0); push!(gs, 0.0)
            else
                t0 = t[i]                       # window open at the left edge
            end
            append!(ts, @view t[i:j]); append!(gs, @view g[i:j])
            if j < n
                dg = g[j] - g[j + 1]
                t1 = abs(dg) < 1e-300 ? t[j] :
                     t[j] + (t[j + 1] - t[j]) * (g[j] / dg)
                push!(ts, t1); push!(gs, 0.0)
            else
                t1 = t[j]                       # window open at the right edge
            end

            # --- zeroth and first moments of the shortfall --------------------
            a  = trapz(ts, gs)                  # area      = people deferred
            m1 = trapz(ts, ts .* gs)            # 1st moment = ∫ t g dt
            kk = argmax(gs)

            push!(W, (t0 = t0, t1 = t1, dur = t1 - t0, area = a,
                      tpk = ts[kk], dpk = gs[kk],
                      tbar = a > 0 ? m1 / a : 0.5 * (t0 + t1)))
            i = j + 1
        else
            i += 1
        end
    end
    return W
end

"""
    utility_features(x, y; alpha = 0.6) -> NamedTuple

**Cobb–Douglas welfare features** for an accessibility good `x` (completed
trips per capita per day) and an environmental good `y` (clean-air index,
`y = E_ref/E`, increasing in air quality):

```math
U(x,y) = x^{\\alpha} y^{1-\\alpha},\\qquad 0<\\alpha<1 .
```

Returned fields and their closed forms:

* `u    = x^α y^{1-α}` — the utility level;
* `mux  = ∂U/∂x = α x^{α-1} y^{1-α} = α U/x` — marginal utility of access;
* `muy  = ∂U/∂y = (1-α) x^{α} y^{-α} = (1-α) U/y` — marginal utility of air;
* `uxx  = ∂²U/∂x² = α(α-1) x^{α-2} y^{1-α} < 0` — diminishing returns;
* `mrs  = mux/muy = (α/(1-α))·(y/x)` — **marginal rate of substitution**: the
  units of clean air a traveller will give up for one more trip.  It is the
  slope (in absolute value) of the indifference curve and, at an interior
  optimum, equals the relative shadow price of the two goods;
* `exx = α`, `eyy = 1-α` — the output elasticities, constant by construction
  (`∂ln U/∂ln x = α`), and `exx + eyy = 1` so the technology has constant
  returns to scale;
* `sig = 1` — the elasticity of substitution, fixed at unity for Cobb–Douglas.

`alpha` is stratum-specific: the low-income stratum is modelled with a higher
weight on access (`0.65`) because forgone trips are forgone wages, while the
high-income stratum weights the two goods evenly (`0.50`).  Arguments may be
scalars or arrays; all operations are dot-broadcast.
"""
function utility_features(x, y; alpha = 0.6)
    a   = alpha
    u   = x .^ a .* y .^ (1 - a)          # U = x^α y^(1-α)
    mux = a .* u ./ x                     # ∂U/∂x, via the log-derivative shortcut
    muy = (1 - a) .* u ./ y               # ∂U/∂y
    uxx = a * (a - 1) .* x .^ (a - 2) .* y .^ (1 - a)   # curvature in x (<0)
    mrs = (a / (1 - a)) .* (y ./ x)       # MRS = (α/(1-α))(y/x)
    return (; u, mux, muy, uxx, mrs, exx = a, eyy = 1 - a, sig = 1.0)
end


# =============================================================================
# 7.  DIAGNOSTICS
# =============================================================================

"""
    diagnostics(sol, p; day = 4) -> NamedTuple

**Post-processing module.**  Reduces a solved `ODEProblem` to the physical,
service-quality, equity and welfare metrics used by every figure and table.

The analysis window is the single diurnal cycle `t ∈ [24·day, 24·(day+1)]`,
with `day = 4` by default, i.e. the *fifth* simulated day — four days of
burn-in is ample for the stroboscopic map to reach its fixed point (the
transient decays at rate `≈ min(μ_T, γ) ≈ 0.1 h⁻¹`, so residuals are `O(e⁻¹⁰)`).

## Returned fields

**Time base**  `time` (absolute [h]), `hod` (hour of day, 0–24).

**Rail service** (4-column matrices, columns ordered by `LAB4`)
`dem`, `brd`, `arr` [people/h], `cap` (seat supply, both directions),
`que` (platform load [people]).

**Inconvenience** — the object of interest
* `inc`    : `I_{ijc} = ∫[dem-brd]_+ dt` [people per day], read directly off
  the `D` accumulator states, hence exact;
* `incpc`  : the same, *per capita of the stratum* — the only form in which the
  two income classes are comparable, since `w_L ≠ w_H`;
* `win`    : the 4 vectors of `deficit_windows`, carrying `t0, t1, tpk, tbar`;
* `t0,t1,tpk,tbar,dur` : the dominant (largest-area) window per column — the
  scalar "x-values" requested;
* `wait`   : `∫Q dt` [person-hours/day], the *time-denominated* twin of `inc`;
* `mwait`  : `∫Q dt / ∫brd dt` [h], mean platform wait per boarded passenger —
  Little's law applied to the station;
* `served` : `∫brd dt / ∫dem dt ∈ [0,1]`, the service-reliability KPI.

**Road** `spd12`, `spd21` [mi/h]; `dly` excess person-hours relative to
free-flow, `∫θνC dt − (trips)·L/V^f`.

**Emissions** `erate` [kg/h], `co2rd`, `co2rl`, `co2` [kg/day].

**Welfare** `cost` [dolar/day] = `Σ_c VOT_c·(rail wait + road delay share)`;
`uf` the Cobb–Douglas feature set per stratum.

**Audit** `dpop`, `dveh`: drift of the two invariants (should be `O(1e-15)`).
"""
function diagnostics(sol, p; day = 4)
    ta, tb = day * T24, (day + 1) * T24
    idx = findall(t -> ta - 1e-9 <= t <= tb + 1e-9, sol.t)
    t   = collect(sol.t[idx]);  nt = length(t)
    hod = t .- ta                                   # hour of day in [0,24]

    M = p.M
    # ---- allocate the per-column service matrices (people/h, absolute) ------
    dem = zeros(nt, 4); brd = zeros(nt, 4); arr = zeros(nt, 4); que = zeros(nt, 4)
    cap = zeros(nt, 2); spd = zeros(nt, 2); occ = zeros(nt, 2); erate = zeros(nt, 2)

    for (k, kk) in enumerate(idx)
        y = sol.u[kk]; f = flux(y, p, sol.t[kk])
        # people/h: the state is population-normalised, so multiply by M
        dem[k, :] .= M .* (f.d12L, f.d12H, f.d21L, f.d21H)
        brd[k, :] .= M .* (f.b12L, f.b12H, f.b21L, f.b21H)
        arr[k, :] .= M .* (f.a12L, f.a12H, f.a21L, f.a21H)
        que[k, :] .= M .* (y[IX.Q12L], y[IX.Q12H], y[IX.Q21L], y[IX.Q21H])
        cap[k, :] .= M .* (f.K12, f.K21)            # seat-supply rate, people/h
        spd[k, 1]  = vspd(p.vf, p.bet12, f.C12)     # mean corridor speed, mi/h
        spd[k, 2]  = vspd(p.vf, p.bet21, f.C21)
        occ[k, :] .= (f.C12, f.C21)                 # corridor occupancy, fleet frac.
        erate[k, :] .= (f.erd * G2K, f.erl * G2K)   # kg/h
    end
    capc = hcat(cap[:, 1], cap[:, 1], cap[:, 2], cap[:, 2])   # per-column seat supply

    # ---- INCONVENIENCE: exact, from the accumulator states ------------------
    ia, ib = idx[1], idx[end]
    inc = M .* [sol.u[ib][IX.D12L] - sol.u[ia][IX.D12L],
                sol.u[ib][IX.D12H] - sol.u[ia][IX.D12H],
                sol.u[ib][IX.D21L] - sol.u[ia][IX.D21L],
                sol.u[ib][IX.D21H] - sol.u[ia][IX.D21H]]
    wpop  = [p.wL, p.wH, p.wL, p.wH] .* M           # stratum headcount per column
    incpc = inc ./ wpop                              # deferred trips per capita

    # ---- support of the shortfall: crossing times, peaks, centroids ---------
    win  = [deficit_windows(hod, dem[:, c], brd[:, c]) for c in 1:4]
    t0   = zeros(4); t1 = zeros(4); tpk = zeros(4); tbar = zeros(4); dur = zeros(4)
    for c in 1:4
        if isempty(win[c]); continue; end
        w = win[c][argmax([ww.area for ww in win[c]])]   # dominant window
        t0[c], t1[c], tpk[c], tbar[c], dur[c] = w.t0, w.t1, w.tpk, w.tbar, w.dur
    end

    # ---- time-denominated service metrics -----------------------------------
    wait   = [trapz(hod, que[:, c])                     for c in 1:4]  # person-hours
    sbrd   = [trapz(hod, brd[:, c])                     for c in 1:4]  # trips served
    sdem   = [trapz(hod, dem[:, c])                     for c in 1:4]  # trips wanted
    mwait  = wait ./ max.(sbrd, 1e-9)                                  # Little's law
    served = sbrd ./ max.(sdem, 1e-9)                                  # reliability

    # ---- road delay: realised person-hours minus free-flow person-hours -----
    ppl12 = p.the12 * p.nu * M .* occ[:, 1]        # people inside corridor 12
    ppl21 = p.the21 * p.nu * M .* occ[:, 2]
    trp12 = trapz(hod, p.the12 * p.nu * M .* (p.mu12 .* occ[:, 1] .* exp.(-p.bet12 .* occ[:, 1])))
    trp21 = trapz(hod, p.the21 * p.nu * M .* (p.mu21 .* occ[:, 2] .* exp.(-p.bet21 .* occ[:, 2])))
    dly   = (trapz(hod, ppl12) - trp12 * p.L12 / p.vf) +
            (trapz(hod, ppl21) - trp21 * p.L21 / p.vf)   # excess person-hours/day

    # ---- emissions -----------------------------------------------------------
    co2rd = sol.u[ib][IX.ER] - sol.u[ia][IX.ER]     # kg/day, road
    co2rl = sol.u[ib][IX.ET] - sol.u[ia][IX.ET]     # kg/day, rail
    co2   = co2rd + co2rl

    # ---- monetised burden: VOT x (platform wait + pro-rata road delay) ------
    shL  = p.wL / (p.wL + p.wH)                     # road delay split by headcount
    cstL = p.votL * (wait[1] + wait[3] + shL * dly)
    cstH = p.votH * (wait[2] + wait[4] + (1 - shL) * dly)

    # ---- welfare features ----------------------------------------------------
    accL = (sbrd[1] + sbrd[3]) / (p.wL * M)                    # rail trips per capita
    accH = (sbrd[2] + sbrd[4]) / (p.wH * M)
    air  = 4.0e5 / max(co2, 1.0)                     # clean-air index, E_ref/E
    ufL  = utility_features(max(accL, 1e-6), air; alpha = p.cdL)
    ufH  = utility_features(max(accH, 1e-6), air; alpha = p.cdH)

    # ---- conservation audit (relative drift of the two exact invariants) ----
    popf = u -> u[IX.X1L]+u[IX.X1H]+u[IX.X2L]+u[IX.X2H] +
                u[IX.Q12L]+u[IX.Q12H]+u[IX.Q21L]+u[IX.Q21H] +
                u[IX.T12L]+u[IX.T12H]+u[IX.T21L]+u[IX.T21H] +
                p.nu * (p.the12*u[IX.C12] + p.the21*u[IX.C21])
    vehf = u -> u[IX.P1]+u[IX.P2]+u[IX.C12]+u[IX.C21]
    dpop = maximum(abs.(popf.(sol.u) .- popf(sol.u[1])))
    dveh = maximum(abs.(vehf.(sol.u) .- vehf(sol.u[1])))

    # ---- statistical reductions over the day --------------------------------
    mspd  = mean(spd, dims = 1)[:]                   # daily mean speed per corridor
    sspd  = std(spd, dims = 1)[:]                    # dispersion = congestion volatility
    rqd   = Statistics.cor(vec(sum(que, dims = 2)), vec(sum(dem, dims = 2)))  # queue vs demand

    return (; time = t, hod, dem, brd, arr, que, cap = capc, spd, occ, erate,
              inc, incpc, win, t0, t1, tpk, tbar, dur,
              wait, mwait, served, sdem, sbrd,
              dly, co2rd, co2rl, co2, cstL, cstH, cost = cstL + cstH,
              accL, accH, air, ufL, ufH,
              mspd, sspd, rqd, dpop, dveh)
end


# =============================================================================
# 8.  FIGURES
# =============================================================================

"""
    setup_plots()

Global `Plots.jl` defaults: boxed frame, light grid, compact fonts — the
house style for a two-column manuscript figure.
"""
function setup_plots()
    default(framestyle = :box, grid = true, gridalpha = 0.18,
            legendfontsize = 11, guidefontsize = 14, titlefontsize = 16,
            tickfontsize = 12, foreground_color_legend = nothing,
            background_color_legend = RGBA(1, 1, 1, 0.75), dpi = 200)
end

"""
    fig_concept(d, s) -> Plots.Plot

**Figure 1 — definition of the inconvenience metric.**

Panel (a): total demand (both income classes) and the scheduled seat capacity
`K(t)` for corridor 1→2, with every region `{dem > K}` shaded.  Seats are what
limit the train, and both classes share them, so the comparison is total demand
against `K`.  The shading is produced by `fillrange = min(dem,K)`, which collapses
to zero thickness wherever seats suffice, so no masking is needed.  The crossing
times `t0`, `t1` of each region are drawn as vertical rules (labels below the
axis) and the worst-shortfall instant `tpk` as a marker.

Panel (b): the integrand `[dem-K]_+` (left axis) against its running integral
`D(t) = ∫_0^t [dem-K]_+` (right axis, `twinx`).  The plateau of `D` is the
reported metric, the sum over all regions; the centroid `tbar` of each region
is drawn as a dash-dot rule.
"""
function fig_concept(d, s)
    h = d.hod
    dem = d.dem[:, 1] .+ d.dem[:, 2]                  # total demand 1->2 (both classes share the seats)
    cap = d.cap[:, 1]                                 # scheduled seat capacity 1->2 [people/h]
    lo  = min.(dem, cap)                              # lower envelope of the band
    W   = deficit_windows(h, dem, cap)                # every region where dem > K
    A   = sum(w.area for w in W; init = 0.0)
    fmtn(x) = replace(@sprintf("%.0f", x), r"(?<=\d)(?=(\d{3})+$)" => ",")
    hhmm(t) = (m = round(Int, 60 * mod(t, 24)); @sprintf("%02d:%02d", m ÷ 60, m % 60))
    ymaxa = 1.04 * maximum(dem)

    pa = plot(h, dem; lw = 2.2, c = :grey35, label = "demand  dem(t)",
              xlabel = "hour of day", ylabel = "people / h",
              title = "(a) shaded area:  I = $(fmtn(A)) people",
              xlim = (0, 24), xticks = 0:4:24, ylim = (-0.09 * ymaxa, ymaxa),
              yticks = 0:1000:floor(Int, ymaxa), legend = :topright)
    plot!(pa, h, dem; fillrange = lo, fillalpha = 0.30, fillcolor = s.col,
          lw = 0, linealpha = 0, label = "unmet demand  [dem - K]₊")
    plot!(pa, h, cap; lw = 2.2, ls = :dash, c = :black, label = "seat capacity  K(t)")
    for w in W                                        # crossing times = the x-values
        vline!(pa, [w.t0, w.t1]; lw = 1.2, ls = :dot, c = :grey20, label = "")
        scatter!(pa, [w.tpk], [dem[argmin(abs.(h .- w.tpk))]];
                 m = :circle, ms = 5, c = s.col, label = "worst instant")
        # crossing labels sit in the empty strip below y = 0 (no curve passes there),
        # to the right of their rule
        annotate!(pa, w.t0 + 0.25, -0.045 * ymaxa,
                  text("t₀ = $(hhmm(w.t0))", 11, :left, :grey15))
        annotate!(pa, w.t1 + 0.25, -0.045 * ymaxa,
                  text("t₁ = $(hhmm(w.t1))", 11, :left, :grey15))
    end

    g  = max.(dem .- cap, 0.0)                        # the integrand itself
    Dc = similar(g); Dc[1] = 0.0                      # running integral D(t)
    @inbounds for k in 2:length(g)
        Dc[k] = Dc[k - 1] + 0.5 * (g[k] + g[k - 1]) * (h[k] - h[k - 1])
    end
    pb = plot(h, g; lw = 2.0, c = s.col, fillrange = 0, fillalpha = 0.25,
              xlabel = "hour of day", ylabel = "shortfall [people/h]",
              title = "(b) integrand and its running integral",
              xlim = (0, 24), xticks = 0:4:24, ylim = (0, 1.15 * maximum(g)),
              label = "integrand, left axis", legend = :bottomright)
    for w in W
        vline!(pb, [w.tbar]; lw = 1.4, ls = :dashdot, c = :grey20,
               label = "centroid t̄ = $(hhmm(w.tbar))")
    end
    plot!(pb, [NaN], [NaN]; lw = 2.2, ls = :dash, c = :black,        # legend entry for D(t)
          label = "D(t), right axis")
    pb2 = twinx(pb)
    plot!(pb2, h, Dc; lw = 2.2, ls = :dash, c = :black, label = "", legend = false,
          ylabel = "cumulative D(t) [people]", ylim = (0, 1.15 * A),
          yticks = 0:4000:floor(Int, 1.15 * A), yformatter = fmtn)
    annotate!(pb2, 23.7, 1.015 * A, text("D(24 h) = I = $(fmtn(A))", 11, :right, :bottom, :black))
    return plot(pa, pb; layout = (1, 2), size = (1320, 470), left_margin = 6Plots.mm,
                bottom_margin = 6Plots.mm, right_margin = 9Plots.mm)
end

"""
    fig_scenarios(R) -> Plots.Plot

**Figure 2 — the metric across all three scenarios and both income strata.**

A 2×2 grid, one panel per scenario, each showing total demand and total
boarding for the `1→2` direction with the shortfall *decomposed by stratum* as
stacked bands (low income at the bottom).  Stacking rather than overplotting is
deliberate: the eye reads the total area as the system-level inconvenience and
the band thickness as the distributional split, in one pass.

The per-panel annotation reports `I_L`, `I_H` and the dominant window `[t0,t1]`.
"""
function fig_scenarios(R)
    ps = Plots.Plot[]
    ymax = maximum(maximum(R[s.key].d.dem[:, 1] .+ R[s.key].d.dem[:, 2]) for s in SCEN)
    for (i, s) in enumerate(SCEN)
        d = R[s.key].d; h = d.hod
        demT = d.dem[:, 1] .+ d.dem[:, 2]              # total demand 1->2
        brdT = d.brd[:, 1] .+ d.brd[:, 2]              # total boarding 1->2
        gL = max.(d.dem[:, 1] .- d.brd[:, 1], 0.0)     # low-income shortfall
        gH = max.(d.dem[:, 2] .- d.brd[:, 2], 0.0)     # high-income shortfall

        p = plot(h, gL; fillrange = 0, fillalpha = 0.55, lw = 0, c = s.col,
                 label = "shortfall, low income",
                 xlabel = "hour of day", ylabel = "people / h",
                 title = "($(Char(96+i))) $(s.name)",
                 xlim = (0, 24), xticks = 0:4:24, ylim = (0, 1.05 * ymax),
                 legend = (i == 1 ? :right : false))
        plot!(p, h, gL .+ gH; fillrange = gL, fillalpha = 0.28, lw = 0, c = s.col,
              label = "shortfall, high income")
        plot!(p, h, demT; lw = 2.0, c = :grey35, label = "total demand")
        plot!(p, h, brdT; lw = 2.0, ls = :dash, c = :black, label = "total boarding")
        txt = @sprintf("I_L = %.0f   I_H = %.0f people\n[t₀,t₁] = [%.1f, %.1f] h",
                       R[s.key].d.inc[1], R[s.key].d.inc[2],
                       R[s.key].d.t0[1], R[s.key].d.t1[1])
        annotate!(p, 23.3, 0.92 * ymax, text(txt, 10, :right, :grey20))
        push!(ps, p)
    end
    return plot(ps...; layout = (1, length(SCEN)), size = (1800, 600),
                left_margin = 12Plots.mm, bottom_margin = 10Plots.mm, top_margin = 4Plots.mm, right_margin = 4Plots.mm)
end

"""
    fig_alternatives(R) -> Plots.Plot

**Figure 3 — six alternative encodings of the same indicator.**

Each panel answers a different question with the same numbers:

(a) *grouped bars* — "how much, and who bears it?"  Absolute burden, the
    default for a results table;
(b) *dumbbell* — "is it fair?"  Per-capita burden with the L–H gap drawn as the
    connecting segment; the segment length **is** the inequity;
(c) *hour × scenario heat map* — "when?"  Collapses four time series into one
    block and makes the shift of the burden across the clock immediately visible;
(d) *cumulative curves* — "how does it accrue?"  `D(t)`; the slope is the
    instantaneous shortfall and the plateau height is the headline number;
(e) *trade-off scatter* — "is the policy worth it?"  Daily CO₂ against daily
    inconvenience, which exposes the Pareto frontier among the four regimes;
(f) *reliability bars* — "what fraction got served?"  `∫brd/∫dem`, the
    normalised KPI that survives comparison across cities of different size.
"""
function fig_alternatives(R)
    ks = [s.key for s in SCEN]; nm = [s.name for s in SCEN]; cl = [s.col for s in SCEN]
    nS = length(ks)
    incL = [sum(R[k].d.inc[[1, 3]]) for k in ks]       # both directions, low income
    incH = [sum(R[k].d.inc[[2, 4]]) for k in ks]
    pcL  = [sum(R[k].d.incpc[[1, 3]]) for k in ks]
    pcH  = [sum(R[k].d.incpc[[2, 4]]) for k in ks]

    # ---- (a) grouped bars: absolute burden by stratum ----------------------
    # one `bar!` per scenario so each keeps its own hue (vector fill colours are
    # not reliably per-datum in Plots.jl); solid = low income, faded = high.
    xs = collect(1:nS)
    pa = plot(; xticks = (xs, nm), xrotation = 18, xlim = (0.4, nS + 0.6),
              ylabel = "people deferred / day", title = "(a) absolute burden",
              legend = :topleft)
    for i in 1:nS
        bar!(pa, [xs[i] - 0.19], [incL[i]]; bar_width = 0.36, c = cl[i],
             lc = :black, lw = 0.5, label = (i == 1 ? "low income" : ""))
        bar!(pa, [xs[i] + 0.19], [incH[i]]; bar_width = 0.36, c = cl[i],
             lc = :black, lw = 0.5, fillalpha = 0.45,
             label = (i == 1 ? "high income" : ""))
    end

    # ---- (b) dumbbell: per-capita burden, gap = inequity -------------------
    pb = plot(; xlabel = "deferred trips per capita per day", yticks = (xs, nm),
              title = "(b) per-capita burden and equity gap", legend = :bottomright,
              ylim = (0.4, nS + 0.6))
    for i in 1:nS
        # the segment joining the two strata IS the inequity: longer = less fair
        plot!(pb, [pcL[i], pcH[i]], [i, i]; lw = 3, c = cl[i], label = "")
        scatter!(pb, [pcL[i]], [xs[i]]; m = :circle, ms = 7, c = cl[i],
                 label = (i == 1 ? "low income" : ""))
        scatter!(pb, [pcH[i]], [xs[i]]; m = :diamond, ms = 7, c = cl[i],
                 markeralpha = 0.45, label = (i == 1 ? "high income" : ""))
    end
    for i in 1:nS
        r = pcH[i] > 0 ? pcL[i] / pcH[i] : 0.0
        annotate!(pb, max(pcL[i], pcH[i]), i + 0.28,
                  text(@sprintf("L/H = %.2f", r), 10, :right, :grey20))
    end

    # ---- (c) heat map: hourly shortfall rate, scenario x hour --------------
    Z = zeros(nS, 24)
    for (i, k) in enumerate(ks)
        d = R[k].d
        g = sum(max.(d.dem .- d.brd, 0.0), dims = 2)[:]    # total shortfall rate
        for hh in 1:24                                      # hourly means
            m = findall(x -> hh - 1 <= x < hh, d.hod)
            Z[i, hh] = isempty(m) ? 0.0 : mean(g[m])
        end
    end
    pc = heatmap(0.5:23.5, xs, Z; c = :magma, yticks = (xs, nm),
                 xlabel = "hour of day", xticks = 0:4:24,
                 title = "(c) when the burden falls [people/h]",
                 colorbar_title = "")

    # ---- (d) cumulative accrual D(t) ---------------------------------------
    pd = plot(; xlabel = "hour of day", ylabel = "cumulative deferred trips",
              title = "(d) accrual through the day", xlim = (0, 24),
              xticks = 0:4:24, legend = :topleft)
    for (i, k) in enumerate(ks)
        d = R[k].d
        g = sum(max.(d.dem .- d.brd, 0.0), dims = 2)[:]
        Dc = similar(g); Dc[1] = 0.0
        @inbounds for m in 2:length(g)
            Dc[m] = Dc[m - 1] + 0.5 * (g[m] + g[m - 1]) * (d.hod[m] - d.hod[m - 1])
        end
        plot!(pd, d.hod, Dc; lw = 2.2, c = cl[i], ls = [:solid, :dash, :dot, :dashdot][i],
              label = nm[i])
    end

    # ---- (e) trade-off scatter: emissions vs inconvenience -----------------
    ex = [R[k].d.co2 / 1000 for k in ks]                  # tonnes CO2 / day
    ey = [sum(R[k].d.inc) for k in ks]                     # people deferred per day
    pe = plot(; xlabel = "CO₂ [t / day]", ylabel = "people deferred / day",
              title = "(e) policy trade-off plane", legend = false)
    for i in 1:nS                      # down-left is better on both axes
        scatter!(pe, [ex[i]], [ey[i]]; m = :circle, ms = 9, c = cl[i], label = "")
        annotate!(pe, ex[i], ey[i] * 1.06 + 20, text(nm[i], 10, :center, :grey20))
    end

    # ---- (f) reliability: share of demand actually served ------------------
    srL = [100 * mean(R[k].d.served[[1, 3]]) for k in ks]
    srH = [100 * mean(R[k].d.served[[2, 4]]) for k in ks]
    pf = plot(; xticks = (xs, nm), xrotation = 18, xlim = (0.4, nS + 0.6),
              ylabel = "% of demand served", title = "(f) service reliability",
              ylim = (0, 105), legend = :bottomright)
    for i in 1:nS
        bar!(pf, [xs[i] - 0.19], [srL[i]]; bar_width = 0.36, c = cl[i],
             lc = :black, lw = 0.5, label = (i == 1 ? "low income" : ""))
        bar!(pf, [xs[i] + 0.19], [srH[i]]; bar_width = 0.36, c = cl[i],
             lc = :black, lw = 0.5, fillalpha = 0.45,
             label = (i == 1 ? "high income" : ""))
    end
    hline!(pf, [100]; lw = 1, ls = :dash, c = :grey40, label = "")

    return plot(pa, pb, pc, pd, pe, pf; layout = (2, 3), size = (1560, 880),
                left_margin = 7Plots.mm, bottom_margin = 9Plots.mm)
end

"""
    fig_windows(R) -> Plots.Plot

**Figure 4 — the support of the shortfall, as a Gantt strip.**

Every deficit window `[t0,t1]` becomes a horizontal bar, one lane per
scenario × stratum, with bar opacity proportional to the window's area and the
peak instant `tpk` marked.  This is the cleanest way to answer the purely
temporal question — *when, and for how long, is the service failing?* — because
it throws away magnitude entirely and shows only the support.

Panel (b) pairs it with the monetised burden (`VOT × person-hours`), which is
the form a transport agency will actually want.
"""
function fig_windows(R)
    ks = [s.key for s in SCEN]; nm = [s.name for s in SCEN]; cl = [s.col for s in SCEN]
    lanes = String[]; lane_y = Float64[]; yy = 0.0
    pa = plot(; xlabel = "hour of day", title = "(a) windows of unmet demand",
              xlim = (0, 24), xticks = 0:4:24, legend = false)
    amax = maximum(maximum([w.area for w in R[k].d.win[c]]; init = 0.0)
                   for k in ks, c in 1:4)
    for (i, k) in enumerate(ks)
        for c in 1:4
            yy += 1; push!(lanes, "$(nm[i]) · $(LAB4[c])"); push!(lane_y, yy)
            for w in R[k].d.win[c]
                al = amax > 0 ? 0.25 + 0.70 * (w.area / amax) : 0.5
                plot!(pa, [w.t0, w.t1], [yy, yy]; lw = 9, c = cl[i],
                      linealpha = al, label = "")
                scatter!(pa, [w.tpk], [yy]; m = :vline, ms = 7, c = :black, label = "")
            end
        end
    end
    plot!(pa; yticks = (lane_y, lanes), ylim = (0.3, yy + 0.7),
          tickfontsize = 10, size = (800, 600))

    # ---- (b) monetised burden, stacked by stratum --------------------------
    xs = collect(1:length(ks))
    cL = [R[k].d.cstL / 1000 for k in ks]                 # k$ / day
    cH = [R[k].d.cstH / 1000 for k in ks]
    pb = plot(; xticks = (xs, nm), xrotation = 18, xlim = (0.4, length(ks) + 0.6),
              ylabel = "time cost [k\$ / day]",
              title = "(b) monetised burden (VOT × person-hours)", legend = :topleft)
    for i in 1:length(ks)       # draw the total first, then overlay the low-income
        bar!(pb, [xs[i]], [cL[i] + cH[i]]; bar_width = 0.55, c = cl[i], lc = :black,
             lw = 0.5, fillalpha = 0.40, label = (i == 1 ? "high income" : ""))
        bar!(pb, [xs[i]], [cL[i]]; bar_width = 0.55, c = cl[i], lc = :black,
             lw = 0.5, label = (i == 1 ? "low income" : ""))
    end

    return plot(pa, pb; layout = (1, 2), size = (1460, 620),
                left_margin = 8Plots.mm, bottom_margin = 10Plots.mm)
end

"""
    savefig2(pl, stem; outdir = OUT)

Write `pl` to `<outdir>/<stem>.png` and `<outdir>/<stem>.pdf` — raster for
drafts, vector for the manuscript.  `outdir` defaults to `OUT`, i.e.
`<repo>/results`, so these artefacts land beside `fig1_forcing`,
`fig4_rail_performance` and the CSV tables produced by `scenarios.jl`.
"""
function savefig2(pl, stem; outdir = OUT)
    mkpath(outdir)
    savefig(pl, joinpath(outdir, stem * ".png"))
    savefig(pl, joinpath(outdir, stem * ".pdf"))
    @info "wrote" png = joinpath(outdir, stem * ".png") pdf = joinpath(outdir, stem * ".pdf")
end


# =============================================================================
# 9.  EXPORT: CSV TABLE, ELASTICITY REGRESSION, TEXT REPORT
# =============================================================================

"""
    export_csv(R; outdir = OUT) -> Matrix

Write `<outdir>/scenario_metrics.csv`: one row per scenario × direction × stratum,
with the inconvenience functional, its support (`t0,t1,tpk,tbar,dur`), the
time-denominated twins and the system-level physical metrics.  Written with
`writedlm` on an `Array{Any}` so the header travels with the data.
"""
function export_csv(R; outdir = OUT)
    hdr = ["scenario" "direction" "class" "inc_trips" "inc_pc" "t0_h" "t1_h" "dur_h" "tpk_h" "tbar_h" "peak_short" "wait_ph" "mwait_h" "served_frac" "co2_road_kg" "co2_rail_kg" "cost_kUSD" "mean_spd_12" "mean_spd_21"]
    rows = Any[]
    dirs = ["1->2", "1->2", "2->1", "2->1"]; cls = ["low", "high", "low", "high"]
    for s in SCEN
        d = R[s.key].d
        for c in 1:4
            dpk = isempty(d.win[c]) ? 0.0 : maximum(w.dpk for w in d.win[c])
            push!(rows, Any[s.name, dirs[c], cls[c],
                            round(d.inc[c], digits = 1), round(d.incpc[c], digits = 5),
                            round(d.t0[c], digits = 3), round(d.t1[c], digits = 3),
                            round(d.dur[c], digits = 3), round(d.tpk[c], digits = 3),
                            round(d.tbar[c], digits = 3), round(dpk, digits = 1),
                            round(d.wait[c], digits = 1), round(d.mwait[c], digits = 4),
                            round(d.served[c], digits = 4),
                            round(d.co2rd, digits = 1), round(d.co2rl, digits = 1),
                            round((d.cstL + d.cstH) / 1000, digits = 2),
                            round(d.mspd[1], digits = 2), round(d.mspd[2], digits = 2)])
        end
    end
    Mx = permutedims(hcat(rows...))                    # rows -> matrix
    mkpath(outdir)
    writedlm(joinpath(outdir, "scenario_metrics.csv"), vcat(hdr, Mx), ',')
    return Mx
end

"""
    elasticities(R) -> NamedTuple

**Log-log elasticity regression by pseudo-inverse.**

For each scenario × stratum observation `n` we regress

```math
\\ln I_n = b_0 + b_1 \\ln(\\text{seat-hours}_n) + b_2 \\ln(\\gamma^{rd}_n)
         + b_3 \\, \\mathbb{1}[\\text{low income}] + e_n ,
```

solved as `b = pinv(A) * z`.  `pinv` (Moore–Penrose, SVD-based) is used in
preference to `A \\ z` because the design is small (8 × 4) and the regressors are
by construction correlated across scenarios — a rail investment raises seats
*and* lowers road demand — so the normal matrix is ill-conditioned and the
minimum-norm least-squares solution is the honest one.

`b1`, `b2` read directly as elasticities: a 1 % rise in scheduled seat-hours
changes the deferred-trip count by `b1` %.  `r2` is reported alongside, and the
condition number `cond` warns when the three scenarios are too collinear to
identify the two slopes separately.
"""
function elasticities(R)
    z = Float64[]; A = Vector{Float64}[]
    for s in SCEN
        p = mkp(s.ov); d = R[s.key].d
        # scheduled seat-hours per day = ∫ n(t) dt x seats, both directions
        nn = [ntr(t, p.n0, p.nA, p.hN1, p.hN2, p.mN) for t in 0:0.01:24]
        sh = 2 * trapz(collect(0:0.01:24), nn) * p.kseat
        for (c, lowflag) in zip((1, 2), (1.0, 0.0))     # direction 1->2 only
            I = max(d.inc[c] + d.inc[c + 2], 1.0)       # pool both directions
            push!(z, log(I))
            push!(A, [1.0, log(sh), log(p.grA), lowflag])
        end
    end
    Am = permutedims(hcat(A...))
    b  = pinv(Am) * z                                   # minimum-norm LS solution
    r  = z .- Am * b                                    # residuals
    r2 = 1 - sum(abs2, r) / sum(abs2, z .- mean(z))     # coefficient of determination
    return (; b0 = b[1], b1 = b[2], b2 = b[3], b3 = b[4], r2,
              cond = cond(Am), n = length(z))
end

"""
    report(R, el; outdir = OUT)

Human-readable summary written to `<outdir>/report.txt`: model properties, the
conservation audit, the inconvenience table with crossing times, the welfare
features and the regression.  Uses plain `open`/`println` so the file is
diff-able in version control.
"""
function report(R, el; outdir = OUT)
    mkpath(outdir)
    open(joinpath(outdir, "report.txt"), "w") do io
        println(io, "="^78)
        println(io, " TWO-PATCH ROAD + RAIL MODEL — INCONVENIENCE REPORT")
        println(io, " generated: ", Dates_now())
        println(io, "="^78)
        println(io)
        println(io, "STATE DIMENSION      : ", NY)
        println(io, "ANALYSIS WINDOW      : day 5 (t ∈ [96,120] h), 4 days burn-in")
        println(io, "METRIC               : I = ∫ [dem(t) - brd(t)]_+ dt   [people per day]")
        println(io, "                       accumulated as ODE states 21–24 (exact)")
        println(io)
        for s in SCEN
            d = R[s.key].d
            println(io, "-"^78)
            println(io, "SCENARIO: ", s.name)
            println(io, "-"^78)
            @printf(io, "  conservation drift: people %.3e   fleet %.3e\n", d.dpop, d.dveh)
            @printf(io, "  mean speed 1→2 %.2f ± %.2f mi/h | 2→1 %.2f ± %.2f mi/h\n",
                    d.mspd[1], d.sspd[1], d.mspd[2], d.sspd[2])
            @printf(io, "  CO2: road %.0f + rail %.0f = %.0f kg/day\n",
                    d.co2rd, d.co2rl, d.co2)
            @printf(io, "  road excess delay: %.0f person-h/day\n", d.dly)
            @printf(io, "  monetised burden : low %.1f k\$  high %.1f k\$  total %.1f k\$\n",
                    d.cstL / 1000, d.cstH / 1000, d.cost / 1000)
            @printf(io, "  Cobb-Douglas  U_low %.4f (MRS %.3f) | U_high %.4f (MRS %.3f)\n",
                    d.ufL.u, d.ufL.mrs, d.ufH.u, d.ufH.mrs)
            println(io)
            @printf(io, "  %-11s %10s %9s %7s %7s %7s %7s %8s %8s\n",
                    "column", "I[trips]", "I/capita", "t0", "t1", "tpk", "tbar",
                    "wait[ph]", "served")
            for c in 1:4
                @printf(io, "  %-11s %10.1f %9.5f %7.2f %7.2f %7.2f %7.2f %8.0f %8.3f\n",
                        LAB4[c], d.inc[c], d.incpc[c], d.t0[c], d.t1[c],
                        d.tpk[c], d.tbar[c], d.wait[c], d.served[c])
            end
            println(io)
            for c in 1:4
                for (iw, w) in enumerate(d.win[c])
                    @printf(io, "    window %s #%d : [%.3f, %.3f] h  dur %.3f  area %.1f  peak %.1f at %.3f\n",
                            LAB4[c], iw, w.t0, w.t1, w.dur, w.area, w.dpk, w.tpk)
                end
            end
            println(io)
        end
        println(io, "="^78)
        println(io, "ELASTICITY REGRESSION  ln I = b0 + b1 ln(seat-hours) + b2 ln(γ_road) + b3·1[low]")
        @printf(io, "  b0 = %+.4f\n  b1 = %+.4f   (elasticity w.r.t. scheduled seat-hours)\n",
                el.b0, el.b1)
        @printf(io, "  b2 = %+.4f   (elasticity w.r.t. peak road trip generation)\n", el.b2)
        @printf(io, "  b3 = %+.4f   (low-income differential, log points)\n", el.b3)
        @printf(io, "  R² = %.4f    n = %d    cond(A) = %.1f\n", el.r2, el.n, el.cond)
        println(io, "="^78)
    end
    @info "wrote" report = joinpath(outdir, "report.txt")
end

"Timestamp helper that avoids a hard dependency on `Dates` being imported."
Dates_now() = string(round(Int, time()))   # epoch seconds; swap for `Dates.now()` if preferred


# =============================================================================
# 10.  MAIN WORKFLOW
# =============================================================================

"""
    main(; outdir = OUT) -> Dict

Full pipeline:

1. create the artefact directory (`<repo>/results` by default);
2. loop over `SCEN`, building parameters, solving, and reducing to diagnostics,
   storing everything under `results[scenario.key]`;
3. emit the four figures (PNG + PDF);
4. export the CSV metric table and the elasticity regression;
5. write the text report.

Returns the results dictionary so the script is usable interactively
(`R = main(); R["baseline"].d.t0`).
"""
function main(; outdir = OUT)
    mkpath(outdir)
    setup_plots()
    R = Dict{String, Any}()

    for s in SCEN                                      # ---- scenario loop ----
        p = mkp(s.ov)
        @info "solving" scenario = s.name
        sol = solve_scn(p; days = 5, dt = 0.01)
        d   = diagnostics(sol, p; day = 4)
        R[s.key] = (; s, p, sol, d)
        @printf("  %-20s  I_tot = %8.0f people   CO2 = %8.0f kg/day   drift = %.1e\n",
                s.name, sum(d.inc), d.co2, max(d.dpop, d.dveh))
    end

    # ---- figures ------------------------------------------------------------
    savefig2(fig_concept(R["baseline"].d, SCEN[1]), "fig6_inconvenience_concept";   outdir)
    savefig2(fig_scenarios(R),                      "fig7_inconvenience_scenarios"; outdir)
    savefig2(fig_alternatives(R),                   "fig8_indicator_alternatives";  outdir)
    savefig2(fig_windows(R),                        "fig9_windows_and_cost";        outdir)

    # ---- tables and report --------------------------------------------------
    export_csv(R; outdir)
    el = elasticities(R)
    report(R, el; outdir)

    @info "done" dir = outdir
    return R
end

# Run when executed as a script, stay silent when `include`d from the REPL.
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end