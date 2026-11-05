# =============================================================================
#  choice.jl — mode-choice utility and generalised-cost functions
#  ---------------------------------------------------------------------------
#  Aggregate (non-agent-based) choice between private car and public transit as
#  a random-utility model with a small number of traveller classes.
#
#  Systematic utility of mode m for class g — money and time are both costs:
#      V_gm = α_gm − βC_g C_m − βT_g T_m                                   (1)
#           = α_gm − λ_g ( C_m + v_g T_m ),   λ_g = βC_g,  v_g = βT_g / βC_g  (2)
#  α_gm   mode-specific constant: comfort, convenience, reliability, car availability
#  C_m    monetary cost of a trip [$/person-trip]
#  T_m    door-to-door travel time [h]
#  v_g    the class's value of time [$/h];  λ_g  its sensitivity to generalised cost
#
#  Random utility U_ngm = V_gm + ε_ngm with ε i.i.d. Type-I extreme value (Gumbel)
#  gives the multinomial logit shares  p_gm = exp(V_gm) / Σ_k exp(V_gk); for two
#  modes the Gumbel difference is logistic,  p_car = 1 / (1 + exp(−(V_car − V_tr))).
#  Basic logit captures heterogeneity only in the intercept α_gm + ε_ngm; a
#  heterogeneous value of time enters through the classes (latent-class logit)
#  or a mixing distribution over v (mixed logit).
#
#  Aggregation and feedback (the kernel of the dynamic model):
#      F_m = Σ_g D_g p_gm  →  T_car(F_car, K)  →  p_gm  →  F_m …
#  closed either instantaneously (algebraic fixed point, `equilibrium`) or
#  adaptively,  ṡ_gm = λ_g (p_gm − s_gm)  (`dshares!`).
#
#  Travel times and costs are taken from the corridor model when it is coupled
#  (`ttime_road` is the inverse of the congested exit rate μ e^{−βc}; `mode_split`
#  turns a corridor state into endogenous shares ρroad, ρtrain for `fluxes`).
#
#  Dependencies : Random (Monte-Carlo check). Standalone; the `mode_split` hook
#                 only reads fields of the `base_params()` NamedTuple.
#  Include order: src/choice.jl may be included alone or after src/model.jl.
# =============================================================================

using Random

const MODES = (:car, :transit)                      # mode index m = 1 (car), 2 (transit)

# -----------------------------------------------------------------------------
# 1. Utility, generalised cost and logit shares
# -----------------------------------------------------------------------------
"""
    utility(α, βC, βT, C, T) -> Real

Systematic utility (1), V = α − βC·C − βT·T, with monetary cost `C` [\$/trip]
and travel time `T` [h]. Both coefficients enter with a minus sign, so a positive
`βT` makes travel time a disutility and `βT/βC` is the value of time. Broadcasts.
"""
@inline utility(α, βC, βT, C, T) = α - βC * C - βT * T

"""
    gencost(C, T, v) -> Real

Generalised cost C + v·T in money units for value of time `v` [\$/h]; the
transparent parameterisation (2) reads V = α − λ·gencost(C, T, v).
"""
@inline gencost(C, T, v) = C + v * T

"""
    vot(βT, βC) -> Real

Implied value of time βT/βC [\$ per hour of travel].
"""
@inline vot(βT, βC) = βT / βC

"""
    logit(V) -> Tuple

Multinomial logit shares p_m = exp(V_m) / Σ_k exp(V_k), computed with the
maximum subtracted for numerical stability. `V` is a tuple of utilities.
"""
function logit(V)
    Vmax = maximum(V)
    e    = map(x -> exp(x - Vmax), V)
    s    = sum(e)
    return map(x -> x / s, e)
end

"""
    blogit(ΔV) -> Real

Binary logit: share of the first alternative given ΔV = V₁ − V₂. This is the
logistic cdf, because the difference of two independent Gumbel variables is
logistic.
"""
@inline blogit(ΔV) = 1 / (1 + exp(-ΔV))

"""
    utilities(g, C, T) -> NTuple{2}

Utilities (1) of both modes for class `g = (; name, w, α, βC, βT)`, with
`α` a 2-tuple of mode constants and `C`, `T` 2-tuples ordered as `MODES`.
"""
utilities(g, C, T) = ntuple(m -> utility(g.α[m], g.βC, g.βT, C[m], T[m]), 2)

"""
    shares(g, C, T) -> NTuple{2}

Logit mode shares of class `g`, p_gm = logit(V_g).
"""
shares(g, C, T) = logit(utilities(g, C, T))

"""
    aggregate(classes, C, T; D = 1.0) -> NamedTuple

Latent-class aggregation over `classes` with population weights `w` (Σ w = 1):
p_m = Σ_g w_g p_gm, and the flows F_m = D·p_m for total travel demand `D`
[person-trips/h]. Returns `(; p, pg, F)` with `pg` the class-wise shares.
"""
function aggregate(classes, C, T; D = 1.0)
    pg = map(g -> shares(g, C, T), classes)
    w  = map(g -> g.w, classes)
    p  = ntuple(m -> sum(w[i] * pg[i][m] for i in eachindex(classes)), 2)
    F  = ntuple(m -> D * p[m], 2)
    return (; p, pg, F)
end

"""
    elasticity(p, β, x) -> NamedTuple

Logit point elasticities of a mode's share with respect to one of its own
attributes `x` (cost or time) with coefficient `β` in V = … − β x:

    own   = ∂ln p_m / ∂ln x_m = −β x (1 − p_m)
    cross = ∂ln p_k / ∂ln x_m = +β x p_m     (k ≠ m)

so a 1 % longer car trip changes the car share by `own` % and the transit share
by `cross` %.
"""
elasticity(p, β, x) = (; own = -β * x * (1 - p), cross = β * x * p)

"""
    mixed_shares(α, λ, vs, ws, C, T) -> NTuple{2}

Mixed logit over a distribution of values of time: with V(v) = α − λ (C + v T),
the shares are ∫ logit(V(v)) f(v) dv, approximated by quadrature nodes `vs`
and weights `ws` (Σ ws = 1). Classes with distinct (λ, v) are the discrete
special case (latent-class logit).
"""
function mixed_shares(α, λ, vs, ws, C, T)
    p = (0.0, 0.0)
    for (v, w) in zip(vs, ws)
        q = logit(ntuple(m -> α[m] - λ * gencost(C[m], T[m], v), 2))
        p = (p[1] + w * q[1], p[2] + w * q[2])
    end
    return p
end

# -----------------------------------------------------------------------------
# 2. Travel times and costs from corridor quantities
# -----------------------------------------------------------------------------
"""
    ttime_road(L, Vf, β, c) -> Real

Door-to-door road time L / (Vf e^{−β c}) = e^{β c}/μ [h], the inverse of the
corridor model's congested exit rate for occupancy `c`.
"""
@inline ttime_road(L, Vf, β, c) = L / (Vf * exp(-β * c))

"""
    ttime_rail(wait, μtr) -> Real

Rail time = platform wait + in-vehicle time 1/μtr [h]. The wait is Q/B by
Little's law when the queue is simulated, or 1/κ (its uncongested value).
"""
@inline ttime_rail(wait, μtr) = wait + 1 / μtr

"""
    cost_road(L, cpm, park, θ) -> Real

Car cost per person-trip: (operating cost `cpm` [\$/mi] × `L` + parking/toll
`park`) shared by the `θ` occupants of the vehicle.
"""
@inline cost_road(L, cpm, park, θ) = (cpm * L + park) / θ

"""
    cost_rail(fare) -> Real

Transit cost per person-trip: the fare.
"""
@inline cost_rail(fare) = fare

"""
    bpr(Tfree, F, K; a = 0.15, b = 4.0) -> Real

BPR congestion function T = Tfree [1 + a (F/K)^b] for flow `F` and capacity `K`
[veh/h]; the usual static alternative to the corridor dynamics.
"""
@inline bpr(Tfree, F, K; a = 0.15, b = 4.0) = Tfree * (1 + a * (F / K)^b)

# -----------------------------------------------------------------------------
# 3. Defaults
# -----------------------------------------------------------------------------
"""
    default_classes() -> Vector{NamedTuple}

Two income classes. The higher-income class values time more and money less,
the lower-income class the opposite, so that βT_H > βT_L, βC_H < βC_L and
v_H = 30 \$/h > v_L = 10 \$/h. The car constant α_car is higher for the
higher-income class (car availability, comfort); α_transit = 0 is the
normalisation.
"""
default_classes() = [
    (name = "H", label = "higher income", w = 0.40, own = 1.0, α = (1.0, 0.0), βC = 0.04, βT = 1.20),
    (name = "L", label = "lower income",  w = 0.60, own = 0.5, α = (0.0, 0.0), βC = 0.10, βT = 1.00),
]

"""
    default_econ() -> NamedTuple

Corridor economics consistent with `base_params()` of the patch model
(L = 12 mi, Vf = 75 mi/h, θ = 1.25, uncongested wait 1/κ with κ = 1.8 /h,
μtr = 1.8 /h) plus the monetary and capacity assumptions of the choice model:
operating cost 0.60 \$/mi, parking 4 \$, fare 3 \$, BPR capacity 3 000 veh/h.
"""
default_econ() = (; L = 12.0, Vf = 75.0, θ = 1.25, wait = 1 / 1.8, μtr = 1.8,
                    cpm = 0.60, park = 4.0, fare = 3.0, K = 3_000.0, a = 0.15, b = 4.0)

"""
    costs(econ) -> (C, Ttr, Tfree)

Monetary costs of both modes, the transit time and the free-flow car time
implied by `econ`.
"""
function costs(econ)
    C     = (cost_road(econ.L, econ.cpm, econ.park, econ.θ), cost_rail(econ.fare))
    Ttr   = ttime_rail(econ.wait, econ.μtr)
    Tfree = econ.L / econ.Vf
    return C, Ttr, Tfree
end

# -----------------------------------------------------------------------------
# 4. Closing the loop: instantaneous equilibrium and adaptive dynamics
# -----------------------------------------------------------------------------
"""
    equilibrium(classes, econ, D; ω = 0.5, tol = 1e-10, maxit = 1000) -> NamedTuple

Instantaneous choice: the algebraic fixed point s = p(T(F(s))) for total
demand `D` [person-trips/h]. Car flow F_car = D Σ_g w_g s_g / θ [veh/h] sets the
car time through `bpr`, which resets the class shares. Solved by damped
iteration s ← (1 − ω) s + ω p(s). Returns `(; s, sg, Tcar, Ttr, Fcar, C, iters,
converged)` with `s` the aggregate car share and `sg` the class car shares.
"""
function equilibrium(classes, econ, D; ω = 0.5, tol = 1e-10, maxit = 1000)
    C, Ttr, Tfree = costs(econ)
    sg   = fill(0.5, length(classes))
    Tcar = Tfree;  Fcar = 0.0;  it = 0;  converged = false
    while it < maxit
        it  += 1
        Fcar = D * sum(g.w * sg[i] for (i, g) in enumerate(classes)) / econ.θ   # [veh/h]
        Tcar = bpr(Tfree, Fcar, econ.K; a = econ.a, b = econ.b)
        pg   = [shares(g, C, (Tcar, Ttr))[1] for g in classes]
        Δ    = maximum(abs, pg .- sg)
        sg  .= (1 - ω) .* sg .+ ω .* pg
        if Δ < tol
            converged = true
            break
        end
    end
    s = sum(g.w * sg[i] for (i, g) in enumerate(classes))
    return (; s, sg, Tcar, Ttr, Fcar, C, iters = it, converged)
end

"""
    dshares!(ds, s, p, t)

In-place right-hand side of the adaptive choice dynamics ṡ_g = λ_g (p_g(s) − s_g):
households move gradually toward the current logit shares instead of adopting
them instantly. State `s` = class car shares; `p = (; classes, econ, D, λ)`. The
car time is evaluated from the current flow exactly as in `equilibrium`, so the
fixed points of this ODE are the instantaneous equilibria.
"""
function dshares!(ds, s, p, t)
    econ = p.econ
    C, Ttr, Tfree = costs(econ)
    Fcar = p.D * sum(g.w * s[i] for (i, g) in enumerate(p.classes)) / econ.θ
    Tcar = bpr(Tfree, Fcar, econ.K; a = econ.a, b = econ.b)
    @inbounds for (i, g) in enumerate(p.classes)
        ds[i] = p.λ[i] * (shares(g, C, (Tcar, Ttr))[1] - s[i])   # relaxation toward p_g
    end
    return nothing
end

"""
    mode_split(c, Q, B, p, k, classes, econ) -> NamedTuple

Coupling hook for the patch model: endogenous mode shares for direction `k`
from the corridor occupancy `c`, station queue `Q` and boarding flux `B`.
Road time is `ttime_road(L_k, Vf_k, β_k, c)`; the rail wait is Q/B (Little's
law, falling back to 1/κ when boarding vanishes). The non-staying share
ρroad_k + ρtrain_k of `p` is split by the aggregate logit shares, so replacing
`p.ρroad[k]`, `p.ρtrain[k]` in `fluxes` by the returned values closes the
mode-choice feedback inside the ODE. Returns `(; ρroad, ρtrain, Troad, Ttr, pa)`.
"""
function mode_split(c, Q, B, p, k, classes, econ)
    Troad = ttime_road(p.L[k], p.Vf[k], p.β[k], c)
    wait  = B > 1e-12 ? Q / B : 1 / p.κ
    Ttr   = ttime_rail(wait, p.μtr[k])
    C     = (cost_road(p.L[k], econ.cpm, econ.park, p.θ[k]), cost_rail(econ.fare))
    pa    = aggregate(classes, C, (Troad, Ttr)).p
    trav  = p.ρroad[k] + p.ρtrain[k]
    return (; ρroad = trav * pa[1], ρtrain = trav * pa[2], Troad, Ttr, pa)
end

# -----------------------------------------------------------------------------
# 5. Random-utility check
# -----------------------------------------------------------------------------
"""
    rum_shares(V, n; rng = Random.default_rng()) -> Tuple

Monte-Carlo random-utility simulation: `n` travellers with U_m = V_m + ε_m and
ε i.i.d. standard Gumbel, drawn as −log(−log u) with u uniform. The fraction
choosing each mode converges to `logit(V)` — the distributional content of the
logit model. (The basic logit therefore represents heterogeneity in the
intercept only; sensitivities βC, βT are common within a class.)
"""
function rum_shares(V, n; rng = Random.default_rng())
    cnt = zeros(Int, length(V))
    for _ in 1:n
        best = 0;  ubest = -Inf
        for (m, v) in enumerate(V)
            u = v - log(-log(rand(rng)))                 # Gumbel(0, 1) draw
            if u > ubest
                ubest = u;  best = m
            end
        end
        cnt[best] += 1
    end
    return ntuple(m -> cnt[m] / n, length(V))
end
