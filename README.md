# A Coupled Dynamic Traffic–Air-Pollution Model with Private and Public Transportation

Julia implementation (DifferentialEquations.jl) of a two-patch, two-mode transportation
model: vehicles move between patches through congested corridors, people choose between
road, rail and staying, demand follows a 24-h clock, and CO₂ emissions are computed as a
post-processing observable. Four policy scenarios are compared through daily totals,
operational metrics, a Cobb–Douglas welfare index and log–log regression elasticities.

---

## Contents

1. [Context](#1-context)
2. [Public transportation](#2-public-transportation)
3. [The implemented two-patch system](#3-the-implemented-two-patch-system)
4. [Scenario design](#4-scenario-design)
5. [Code organization](#5-code-organization)
6. [Running the model](#6-running-the-model)
7. [Results](#7-results)
8. [Post-processing and econometrics](#8-post-processing-and-econometrics)
9. [References](#9-references)

---

## 1. Context

The transportation system of the National Capital Territory (NCT) of Delhi, India, is a
complex network of vehicles, transit lines and users of many types. The air pollution
associated with it is a major public-health challenge: recent estimates attribute to poor
air quality a reduction of about six years in the life expectancy of Delhi residents
(Ghude et al., 2016). The system is bounded by the municipal limits of NCT, but those
limits are permeable to the movement of air, vehicles and people.

We conceptualize the transportation system as **vehicles** (cars, trains, motorcycles,
auto-rickshaws, pedestrians) travelling between **patches** (residential areas, business
districts) along **corridors** (highways, rail lines), emitting pollutants at a rate that
depends on travel speed and congestion (Anderies, 2015). This repository contains the
two-patch version of that model — one road corridor and one rail line in each direction —
together with the scenario analysis and the econometric post-processing.

The motivating base is [https://github.com/janderie/traffic_air_quality_modeling](https://github.com/janderie/traffic_air_quality_modeling/tree/main). 
This independent implementation uses capacity-constrained compartment flows and an illustrative two-box air model. 
Parameters and income profiles are assumptions, not a calibration to a particular city, observed income distribution, emissions inventory, or health response.

 

### 2. Public transportation

Public transport is a shared infrastructure moving hundreds of residents per hour between
patches. Its components are the station queue $`Q_{ij}`$, the train $`T_{ij}`$ and the people
$`X_i`$ in the origin patch. Residents of patch $`i`$ either travel by train, travel by road or
stay, with shares $`\rho^{\mathrm{train}} + \rho^{\mathrm{road}} + \rho^{\mathrm{stay}} = 1`$.
 
* **Demand** for rail is the rail-eligible population times a rush-hour rate with the same
  raised-cosine form as the road demand:
  $`\mathrm{Dem}_{ij} = \gamma^{\mathrm{train}}_{ij}(t)\,\rho^{\mathrm{train}}_{ij}X_i`$.
* **Boarding** is limited both by the platform process (rate constant $`\kappa`$) and by the
  scheduled seat capacity, $`n_{ij}(t)`$ trains per hour carrying $`K^*_{ij}`$ passengers each,
  normalised by the population:
  $`\mathrm{B}_{ij} = \min\{\kappa Q_{ij},\, n_{ij}(t)K^*_{ij}/M\}`$. Service frequency
  $`n_{ij}(t)`$ rises in the rush hours.
* **Arrivals** are set by the train travel time: $`\mathrm{Arr}_{ij} = \mu^{\mathrm{train}}_{ij}T_{ij}`$.
  Trains run on dedicated infrastructure, so they are not subject to road congestion.
* **Vehicle availability.** Road departures from patch $`i`$ can exceed neither the vehicles
  parked there nor the vehicles needed by its road-eligible residents,
  $`\min\{P_i,\, X_i/\theta_{ij}\}`$ with $`\theta`$ the occupancy (people per vehicle).
* **Rail emissions** depend on the traction energy source:
  $`E^{\mathrm{rail}}_{ij}(t) = L^{\mathrm{rail}}_{ij}\, n_{ij}(t)\, \epsilon^{\mathrm{train}}_{ij}`$.


### 2.1 Inconvenience metric (unmet rail demand)
 
`scripts/inconvenienceDef.jl` adds a service-quality observable built from the rail demand
and the **scheduled seat capacity**. Like the emission observables of §2.8–2.9 it is a
**post-processing map on the state**: it changes no dynamics and introduces no new
parameters. For direction $`k`$ (1: patch 1→2, 2: patch 2→1), over one post-transient
day $`T`$,

$$
I_k \;=\; \int_T \bigl[\,\mathrm{Dem}_k(t) - K_k(t)\,\bigr]_{+}\,dt
\qquad [\text{people per day}], \qquad K_k(t) = \frac{n_k(t)\,K^{*}_k}{M},
$$

where $`\mathrm{Dem}_k(t)`$ and $`K_k(t)`$ are **rates** (people per hour; $`K_k`$ is the number of
seats per hour the timetable offers). The integral of a rate over time is a count, so $`I_k`$ is a
**number of people** (over one day), not a rate. $`I_k`$ counts the
travellers who want to leave at an hour when every seat is already taken: they cannot
board when they want, join the platform queue and wait for a later train. It is therefore a
**supply-planning quantity** (timetable against the demand it faces). It uses neither the
boarding rate $`\kappa`$, nor the queue, nor the realised boarding
$`\mathrm{B}_k = \min(\kappa Q_k, K_k)`$.

> $`\int[\mathrm{Dem}-K]_+ \ne \int\mathrm{Dem} - \int K`$: the positive part discards the
> off-peak hours in which seats go unused, and seats offered at 11:00 cannot carry a
> traveller who wants to leave at 05:38. A corridor can run a daily seat surplus and still
> show a large $`I`$ (transit-oriented: seats are 122–123 % of daily demand, yet
> $`I = 27\,000`$–$`32\,000`$ people/day).

> $`I`$ **measures deferral, not loss.** The queue drains later in the day, so nobody is
> permanently denied a trip: they are displaced in time. A *loss* metric would require an
> abandonment term in $`\dot Q`$; as the model stands, $`I`$ is to be read as
> "people displaced in time". The time-denominated companions $`\int Q\,dt`$ and the
> Little's-law mean wait $`\overline{W}_q = \int Q\,dt / \int \mathrm{B}\,dt`$ remain in
> `diagnostics`, but in the **single-class** model the platform queue does not clear within
> the day for most scenarios (`model_report.txt`: mean waits of several hours), so they
> should not be read as realistic waiting times. The two-class model (§2.11), where mode
> choice responds to the wait, gives maximum waits of 25–127 min (`class_report.txt`).

**Support of the shortfall.** `shortfall(h, dem, ref)` decomposes
$`g(t) = \mathrm{Dem}(t) - K(t)`$ (`ref` is the seat capacity) into its maximal positive
components and returns,
per window:
 
| field | meaning |
|---|---|
| `t0` | opening crossing, $`g(t_0^-) \le 0 < g(t_0^+)`$ |
| `t1` | closing crossing, $`g(t_1^-) > 0 \ge g(t_1^+)`$ |
| `dur` | $`t_1 - t_0`$, duration of unmet demand [h] |
| `area` | $`\int_{t_0}^{t_1} g\,dt`$, people deferred inside this window |
| `tpk` | $`\arg\max g`$, the instant of worst service |
| `dpk` | $`\max g`$, the worst instantaneous shortfall [people/h] |
| `tbar` | $`\int t\,g\,dt / \int g\,dt`$, the centroid of the shortfall |
| `wrap` | `true` if the window crosses midnight |
 
Crossings are located by linear interpolation between the two bracketing samples, which is
second-order accurate on a uniform grid. Areas are trapezoidal on the augmented node set
$`[t_0, h_i \ldots h_j, t_1]`$ with the endpoint values pinned to zero, so the triangular
end caps are integrated exactly rather than truncated at the nearest sample. Report
$`\bar t`$ rather than $`t_{\mathrm{pk}}`$ when comparing scenarios: $`t_{\mathrm{pk}}`$
jitters with the shape of the peak, whereas the centroid moves smoothly under parameter
change.
 
**Midnight wrap.** The analysis day is one period of a 24-h limit cycle, so a component
touching both ends of the grid is a single window crossing midnight, not two. Such a pair
is merged, its area and first moment summed, and $`t_0`$ reported on the previous day
(plotted at $`t_0 \bmod 24`$). Without the merge a wrapping window would be split in two,
under-reporting its duration and misplacing the centroid. (With the current parameters no
scenario wraps: all windows lie inside the day.)
 
**Implementation note.** `rail_series` re-integrates the parameter set with
`saveat = 0.005` h (18 s) rather than reusing the stored solution. The production run uses
`saveat = DT = 0.1` h, which is ample for the composite figures but coarse for locating a
crossing time, and `solve_scenario` switches dense output off when `saveat` is supplied, so
the stored solution cannot be interpolated reliably. Re-solving costs milliseconds at this
dimension and puts the interpolation error on $`t_0, t_1`$ at $`O(dt^2) \approx 3\cdot10^{-5}`$ h.
 
 
  ### 2.1 Mode choice as a random-utility logit
 
The fixed mode shares $`\rho`$ of §2.9 are replaced, in `src/choice.jl`, by an
aggregate discrete-choice model: travellers trade off travel time against monetary
cost, and because the choice is discrete (car or transit) the natural model is a
logit whose inputs are cost and travel time. For traveller class $`g`$ and mode
$m$ the systematic utility is
 
$$
V_{gm} = \alpha_{gm} - \beta^{C}_{g}\,C_{m} - \beta^{T}_{g}\,T_{m}
       = \alpha_{gm} - \lambda_{g}\bigl(C_{m} + v_{g}T_{m}\bigr), \qquad
\lambda_{g} = \beta^{C}_{g}, \quad v_{g} = \beta^{T}_{g}/\beta^{C}_{g},
$$
 
where $`C_m`$ is the monetary cost of the trip, $`T_m`$ the door-to-door travel
time, $`\alpha_{gm}`$ a mode-specific constant (comfort, convenience, reliability,
car availability) and $`v_g`$ the class's **value of time** in money per hour; the
second form separates the value of time from the sensitivity $`\lambda_g`$ to
generalised cost $`C_m + v_g T_m`$, which is useful for calibration.
 
The logit arises from the random-utility model $`U_{ngm} = V_{gm} + \varepsilon_{ngm}`$
with $`\varepsilon`$ i.i.d. Type-I extreme value (Gumbel): the probability that mode
$`m`$ has the highest utility is
 
$$
p_{gm} = \frac{e^{V_{gm}}}{\sum_k e^{V_{gk}}}, \qquad
p_{g,\mathrm{car}} = \frac{1}{1 + \exp\!\bigl[-(V_{g,\mathrm{car}} - V_{g,\mathrm{transit}})\bigr]},
$$
 
the binary form following because the difference of two Gumbel variables is logistic.
The basic logit therefore captures heterogeneity only in the intercept,
$`\alpha_{gm} + \varepsilon_{ngm}`$, and assumes a common $`\beta^C, \beta^T`$ within a
class. Heterogeneous values of time enter through a small number of classes — here two
income classes with $`\beta^T_H > \beta^T_L`$, $`\beta^C_H < \beta^C_L`$ and hence
$`v_H > v_L`$ (a latent-class logit) — or by integrating over a distribution of
$`v`$ (mixed logit, `mixed_shares`). Aggregate flows are $`F_m = \sum_g D_g\, p_{gm}`$.
 
The essential feedback is that travel times are endogenous: the road time is the
inverse of the corridor's congested exit rate, $`T_{\mathrm{car}} = e^{\beta C}/\mu`$
(or the BPR function $`T_{\mathrm{free}}[1 + a(F/K)^b]`$ in the static demo), and the
rail time is the platform wait $`Q/B`$ plus the ride $`1/\mu^{\mathrm{train}}`$, so
 
$$
\text{mode shares} \longrightarrow \text{corridor flows} \longrightarrow \text{travel times} \longrightarrow \text{mode shares}.
$$
 
The loop is closed either *instantaneously* — travellers adopt the current logit
shares, an algebraic fixed point solved by damped iteration (`equilibrium`) — or
*adaptively*, which is more natural in a dynamic model because households do not
instantly change cars, routines or locations:
 
$$
\dot s_{gm} = \lambda_g\,(p_{gm} - s_{gm}) \qquad (\texttt{dshares!}).
$$
 
`mode_split` is the hook that turns a corridor state $`(C_k, Q_k, B_k)`$ into endogenous
shares $`\rho^{\mathrm{road}}_k, \rho^{\mathrm{train}}_k`$ for `fluxes`.

## 3. The implemented two-patch system

`src/model.jl` implements the simplest network with both kinds of shared infrastructure:
two patches (1 residential, 2 commercial), road corridors $C_{12}, C_{21}$ and rail lines in
both directions. Directions are indexed $k = 1$ (1→2) and $k = 2$ (2→1); the origin patch of
direction $k$ is $o(k) = k$ and $k'$ denotes the reverse direction. Vehicle states are
fractions of the fleet $N_{\mathrm{veh}}$, people states are fractions of the population
$M$, and $\vartheta_k = \theta_k N_{\mathrm{veh}}/M$ converts between the two.

**State vector** (12 components, indices `iP1 … iV` in `model.jl`):

| block | states | meaning |
|---|---|---|
| vehicles | $P_1, P_2$ | vehicles parked in each patch (fleet fraction) |
| vehicles | $C_{12}, C_{21}$ | vehicles in transit on each corridor (fleet fraction) |
| people | $X_1, X_2$ | people located in each patch (population fraction) |
| people | $Q_{12}, Q_{21}$ | people queueing at each station |
| people | $T_{12}, T_{21}$ | people aboard trains |
| clock | $u, v$ | Hopf oscillator, $u^2 + v^2 = 1$ |

**Fluxes** (`fluxes(y, p)`, the single source of truth shared by `rhs!` and `diagnostics`):

$$
\begin{aligned}
D_k &= \gamma^{\mathrm{road}}_k(u,v)\, e^{-\alpha_k\beta_k C_k}\, \min\{P_{o(k)},\ \rho^{\mathrm{road}}_k X_{o(k)}/\vartheta_k\} && \text{road departures [fleet/h]}\\
A_k &= \mu_k C_k e^{-\beta_k C_k}, \qquad \mu_k = V^{\mathrm f}_k/L_k && \text{road arrivals [fleet/h]}\\
\mathrm{Dem}_k &= \gamma^{\mathrm{train}}_k(u,v)\,\rho^{\mathrm{train}}_k X_{o(k)} && \text{rail demand [pop/h]}\\
B_k &= \min\{\kappa Q_k,\ n_k(u,v)K^*_k/M\} && \text{boarding [pop/h]}\\
\mathrm{Arr}_k &= \mu^{\mathrm{train}}_k T_k && \text{rail arrivals [pop/h]}
\end{aligned}
$$

**Dynamics** (`rhs!(du, y, p, t)`):

$$
\begin{aligned}
\dot P_{o(k)} &= A_{k'} - D_k, & \dot C_k &= D_k - A_k,\\
\dot X_{o(k)} &= \vartheta_{k'}A_{k'} - \vartheta_k D_k + \mathrm{Arr}_{k'} - \mathrm{Dem}_k,\\
\dot Q_k &= \mathrm{Dem}_k - B_k, & \dot T_k &= B_k - \mathrm{Arr}_k,\\
\dot u &= u(1-r^2) - \Omega v, & \dot v &= v(1-r^2) + \Omega u, \qquad r^2 = u^2+v^2 .
\end{aligned}
$$

**Observables** (no feedback): $V_k = V^{\mathrm f}_k e^{-\beta_k C_k}$,
$E^{\mathrm{road}}_k = \epsilon^0_k L_k\mu_k N_{\mathrm{veh}} C_k e^{-(1-\eta_k)\beta_k C_k}$,
$E^{\mathrm{rail}}_k = \epsilon^{\mathrm{rail}}_k L^{\mathrm{rail}}_k n_k(u,v)$.

**Conservation.** Every flux enters the system once with each sign, so

$$
P_1 + P_2 + C_{12} + C_{21} = 1, \qquad
X_1 + X_2 + Q_{12} + Q_{21} + T_{12} + T_{21} + \vartheta_{12}C_{12} + \vartheta_{21}C_{21} = 1
$$

hold identically; the integrator reproduces them to round-off (Fig. 4d).

**Initial condition.** Midnight: 90 % of the fleet and 85 % of the population in the
residential patch, empty corridors, queues and trains, clock phase $\vartheta_0 = 0$ so that
simulation time is the hour of day modulo 24. Five days are integrated with `Tsit5()`
(`reltol = 1e-8`, `abstol = 1e-10`, output every 0.1 h) and the final day is analysed.

Three conventions make the implementation exactly conservative where the draft left them
implicit: road person-flows $\pm\vartheta_k\cdot(\text{vehicle flux})$ appear in $\dot X$;
$\theta$ is the occupancy in people per vehicle, with the fleet/population conversion made
explicit through $\vartheta$; and the destination split is identically 1 because each patch
has a single destination.

## 4. Scenario design

All scenarios share the structural equations, the population, the fleet, the initial
condition, corridor lengths and speed limits; they differ only in the parameters below
(`scripts/scenarios.jl`, overrides merged into `base_params()`).

| parameter | Baseline | Transit-oriented | Rail disruption |
|---|---|---|---|
| rail-eligible share ρtrain | 0.30 | 0.60 | 0.05 |
| road-eligible share ρroad | 0.65 | 0.35 | 0.85 |
| train frequency base / peak amplitude (trains/h) | 4 / 8 | 8 / 14 | 2 / 2 |
| seats per train K* | 200 | 260 | 200 |
| boarding rate κ (1/h) | 1.8 | 2.4 | 1.2 |
| peak road trip-generation Δroad (1/h) | 0.30 | 0.18 | 0.45 |
| congestion sensitivity β₁₂, β₂₁ | 13.5, 12.0 | 9.0, 8.0 | 18.0, 16.0 |
| occupancy θ₁₂, θ₂₁ (people/vehicle) | 1.25, 1.20 | 1.35, 1.30 | 1.10, 1.10 |
| rail emission factor (g CO₂ / train-mi) | 12 000 | 6 000 | 12 000 |
| congestion aversion α₁₂, α₂₁ | 3.0, 5.0 | 3.0, 5.0 | 3.0, 5.0 |
| road peak sharpness m | 8 | 8 | 8 |

Held fixed: $M = 60{,}000$ people, $N_{\mathrm{veh}} = 54{,}000$ vehicles, $L = 12$ mi,
$V^{\mathrm f} = 75$ mi/h, $L^{\mathrm{rail}} = 13$ mi, $\mu^{\mathrm{train}} = 1.8$ /h,
$\epsilon^0 = 400$ g/veh-mi, $\eta = 0.5$, AM/PM peaks at 08:00 and 17:00, rail demand
amplitude 2.35 /h, off-peak floors 0.005 /h.

* **Baseline weekday commute.** A typical, road-favouring corridor where a meaningful minority
  has access to rail; commuter-rail service ramps from 4 to about 12 trains/h at the peak. The
  reference against which the others are read.
* **Transit-oriented.** Rail capacity investment that succeeds in shifting commuters: higher
  rail share, nearly doubled frequency, larger consists and faster boarding, lighter road
  demand and congestion sensitivity, slightly higher carpooling, and newer or partially
  electrified rolling stock. *If a corridor shifts commuters to rail and modernises its fleet,
  how much do congestion and system-wide emissions actually improve?*
* **Rail disruption.** A stress test of resilience to a service failure: minimal frequency,
  collapsed rail share, and — unlike a naïve implementation in which lost rail demand simply
  vanishes — the displaced demand is reallocated to the road, with higher congestion
  sensitivity, lower occupancy (displaced commuters drive alone) and platform crowding.
  *Does the congestion feedback produce a self-limiting outcome rather than a linear scaling of
  baseline congestion?*

## 5. Code organization
 
```
├── src/
│   ├── model.jl        constants, state layout, base_params, transfer functions, fluxes, rhs!, solve_scenario
│   ├── utils.jl        trapz, mstat, elasticity (pinv), utility_features, diagnostics, export_csv, write_report
│   ├── plots.jl        shared style (PLT_KW), panel/series helpers, compose / compose_row, the single-class
│   │                   figures (1, 1b, 2, 3, 3b, 4, 5 single-class, 9), plot_all
│   ├── choice.jl       random-utility logit mode choice: utility, generalised cost, value of time,
│   │                   elasticities, equilibrium, adaptive dshares!, mixed logit, mode_split hook
│   └── classes.jl      two-income-class model with endogenous mode choice: fluxes2, rhs2!, diagnostics2,
│                       logsum welfare by class, export_csv2, write_report2
├── scripts/
│   ├── scenarios.jl          entry point (single-class): SCENARIOS, run_scenario, main()
│   ├── scenarios_classes.jl  the three scenarios with two income classes (run_scenario2, main2)
│   ├── plots_classes.jl      two-class figures 5–8 and the travel-time figures 8b–8g
│   ├── inconvenienceDef.jl   unmet-rail-demand metric and its figures (rail 1→2 / 2→1, all scenarios, concept)
│   ├── two_patch_inconvenience.jl  stand-alone two-class inconvenience study (fig6–fig9 *_inconvenience*)
│   └── mode_choice_demo.jl   standalone mode-choice demonstration (fig6_mode_choice_demo, demo_choice)
├── test/
│   ├── reference_metrics_scipy.csv         SciPy twin of scenario_comparison.csv (regression check)
│   └── reference_class_metrics_scipy.csv   SciPy twin of class_metrics.csv
└── results/            generated artifacts; only some figures are tracked (see .gitignore)
```
 
Dependency chain: `src/model.jl → src/utils.jl → src/plots.jl → scripts/scenarios.jl`. Only
the driver knows the scenario list and the output directory; every post-processing and plotting
routine takes `(results, scen; outdir)` explicitly.
 
| equation (section) | routine | file |
|---|---|---|
| raised-cosine window, bimodal profile (2.7) | `bump`, `diurnal` | `src/model.jl` |
| congested exit rate and arrival flux (2.4) | `exitrate`, `arrive`, `speed` | `src/model.jl` |
| congestion-aversion survival function (2.5) | `aversion` | `src/model.jl` |
| road and rail emission rates (2.8, 2.9) | `eroad`, `erail` | `src/model.jl` |
| seat capacity and boarding (2.9) | `capacity`, `boarding` | `src/model.jl` |
| all fluxes of §3 | `fluxes` | `src/model.jl` |
| the 12-state ODE system of §3 | `rhs!`, `init_state`, `solve_scenario` | `src/model.jl` |
| daily totals, speeds, queues, conservation (§8) | `diagnostics` | `src/utils.jl` |
| Cobb–Douglas features (§8) | `utility_features` | `src/utils.jl` |
| pseudo-inverse OLS and elasticities (§8) | `elasticity`, `pooled_elasticity`, `cross_elasticity` | `src/utils.jl` |
| CSV tables and text report | `export_csv`, `write_report` | `src/utils.jl` |
| Figures 1, 1b, 2, 3, 3b, 4, 5 (single class), 9 | `plot_forcing`, `plot_mode_shares_co2`, `plot_occupancy`, `plot_speed_emissions`, `plot_emissions`, `plot_rail`, `plot_welfare`, `plot_demand`, `plot_all` | `src/plots.jl` |
| scenarios and workflow (§4) | `SCENARIOS`, `run_scenario`, `main` | `scripts/scenarios.jl` |
| systematic utility, generalised cost, value of time (2.10) | `utility`, `gencost`, `vot` | `src/choice.jl` |
| logit shares, class aggregation, elasticities (2.10) | `logit`, `blogit`, `shares`, `aggregate`, `elasticity`, `mixed_shares` | `src/choice.jl` |
| endogenous times and costs (2.10) | `ttime_road`, `ttime_rail`, `cost_road`, `cost_rail`, `bpr` | `src/choice.jl` |
| instantaneous / adaptive closure, coupling hook (2.10) | `equilibrium`, `dshares!`, `mode_split`, `rum_shares` | `src/choice.jl` |
| mode-choice demonstration | `demo_choice` | `scripts/mode_choice_demo.jl` |
| two-class state layout and parameters (2.11) | `ix`, `ixs`, `base_params2` | `src/classes.jl` |
| two-class fluxes, dynamics, solver (2.11) | `fluxes2`, `rhs2!`, `init_state2`, `solve_scenario2` | `src/classes.jl` |
| class diagnostics, logsum welfare, export (2.11) | `lse`, `diagnostics2`, `export_csv2`, `write_report2` | `src/classes.jl` |
| Figures 5–8 (two classes) | `class_bars!`, `plot_class_welfare`, `plot_class_mode_choice`, `plot_class_choice`, `plot_class_outcomes`, `plot_all2` | `scripts/plots_classes.jl` |
| Figures 8b–8g (travel times, delay, time budget, person-hours) | `class_travel_times`, `plot_class_travel_time`, `plot_class_travel_time_modes`, `plot_class_travel_time_classes`, `plot_class_delay`, `plot_class_time_budget`, `plot_class_person_hours` | `scripts/plots_classes.jl` |
| inconvenience metric and figures (§2.1) | `shortfall`, `rail_series`, `inc_panel`, `plot_inconvenience`, `plot_inconvenience_scenarios`, `plot_inconvenience_concept` | `scripts/inconvenienceDef.jl` |
| two-class scenarios and workflow | `CHOICE_OVR`, `run_scenario2`, `main2` | `scripts/scenarios_classes.jl` |
 
## 6. Running the model
 
```bash
julia scripts/scenarios.jl
```

The first run installs `DifferentialEquations`, `Plots` and `DelimitedFiles` if they are
missing (opt out with `TWOPATCH_NO_INSTALL=1`), solves the three scenarios with the
single-class model and writes to `results/`:

| artifact | content |
|---|---|
| `fig1_forcing.{png,pdf}` | top: road trip-generation rate 1→2 and 2→1; bottom: scheduled train frequency 1→2 and 2→1 |
| `fig1b_mode_shares_co2.{png,pdf}` | mode-eligible population shares ρ (stay / road / rail) and daily CO₂ by mode [t/day] |
| `fig2_occupancy.{png,pdf}` | patch populations, the rail users (platform queue + train) in each direction, and the corridor vehicle densities |
| `fig3_speed_emissions.{png,pdf}` | one row of three panels: corridor speeds 1→2 and 2→1, road CO₂ emission rate |
| `fig3b_emissions.{png,pdf}` | road emission rate, rail emission rate, daily CO₂ by road and rail per scenario |
| `fig4_rail_performance.{png,pdf}` | rail demand, boarding, seat capacity and arrivals per scenario, both directions |
| `fig5_welfare_elasticity_singleclass.{png,pdf}` | Cobb–Douglas indifference map, U, MRS, pooled elasticity fit (single class; `fig5_welfare_elasticity` is its two-class version) |
| `fig9_demand.{png,pdf}` | demand functions by mode, realised road and rail demand flows, daily demand per mode |
| `fig6_mode_choice_demo.{png,pdf}` (demo) | generalised costs, class shares, equilibrium with feedback, adaptive adjustment (`fig6_mode_choice` is the coupled two-class version) |
| `fig7_class_choice.{png,pdf}`, `fig8_class_outcomes.{png,pdf}` (two-class run) | class car shares, rail wait, consumer surplus; rail share, minutes, money, CO₂ by class |
| `fig8b`–`fig8g` (two-class run) | travel time per trip, by mode, by class; delay above uncongested; time budget; person-hours (see §7, Figures 8b–8g) |
| `fig_<name>_rail_12/21`, `fig_inconvenience_scenarios`, `fig_inconvenience_concept` | inconvenience degree (§2.1); see Figures 4.1–4.4 |
| `scenario_comparison.csv` | one row per scenario: daily totals, operational, welfare and elasticity metrics |
| `timeseries_stats.csv`, `elasticities.csv`, `timeseries_<scenario>.csv` | statistics, regressions, full series |
| `model_report.txt` | model properties, parameter overrides, metrics and the conservation check |
 
**Inconvenience figures** (§2.1) are drawn from `scripts/inconvenienceDef.jl`, after
`scripts/scenarios.jl`:

```julia
julia> include("scripts/scenarios.jl"); include("scripts/inconvenienceDef.jl")
julia> results = main()
julia> plot_inconvenience(results, SCENARIOS; name = "transit", outdir = OUTDIR)   # rail 1→2 and 2→1
julia> plot_inconvenience_scenarios(SCENARIOS; outdir = OUTDIR)                    # all scenarios, both directions
julia> plot_inconvenience_concept(SCENARIOS; name = "baseline", k = 2, outdir = OUTDIR)  # annotated explanation
```

`name` accepts any scenario key (`"baseline"`, `"transit"`, `"disruption"`).
They write `fig_<name>_rail_12`, `fig_<name>_rail_21`, `fig_inconvenience_scenarios` and
`fig_inconvenience_concept` (`.png` and `.pdf`); `plot_inconvenience` also prints a summary
table and returns `(; p12, p21, R12, R21, S)`, whose `shortfall` results go straight into a
manuscript table (`R12.area`, `R12.win[1].t0`, …).

The mode-choice demonstration is a separate driver:
 
```bash
julia scripts/mode_choice_demo.jl
```
 
which writes `fig6_mode_choice_demo.{png,pdf}`, `mode_choice_classes.csv` (class parameters,
values of time, free-flow shares, logit elasticities), `mode_choice_equilibrium.csv`
(fixed point vs. demand) and `mode_choice_rum.csv` (Monte-Carlo Gumbel check).
 
The two-class version of the three scenarios:
 
```bash
julia scripts/scenarios_classes.jl
```
 
which writes `fig5`–`fig8` and `fig8b`–`fig8g` (`.png` and `.pdf`), `class_metrics.csv`
(one row per scenario × class), `class_system.csv` and `class_report.txt`.
 
Interactive use:
 
```julia
julia> include("scripts/scenarios.jl")
julia> results = main()                              # Dict keyed by scenario name
julia> results["baseline"].diag.daily                 # daily metrics NamedTuple
julia> results["baseline"].sol                        # the ODESolution
julia> main(scen = SCENARIOS[1:2], outdir = "results/quick", alg = Rodas5P())
```
 
## 7. Results
 
Figures 1–4 and 9 are produced by `src/plots.jl` and regenerated by every run of
`scripts/scenarios.jl` (single-class model); Figures 5–8 and 8b–8g come from
`scripts/plots_classes.jl` (two-class model with endogenous mode choice, run by
`scripts/scenarios_classes.jl`); the inconvenience figures come from
`scripts/inconvenienceDef.jl`. All series refer to the final simulated day, after the
initial-condition transient.

> **Two pipelines, two sets of numbers.** The single-class model fixes the mode shares ρ, so
> the rail queue cannot be relieved by switching to the car and does not clear within the
> day (waits of hours in `model_report.txt`). The two-class model lets the logit respond to
> the platform wait (maximum waits 25–127 min in `class_report.txt`). State which model a
> figure comes from when quoting times or waits.

Text sizes are set once per pipeline: `PLT_KW` in `src/plots.jl` (title 16, axis labels 14,
ticks 12, legend 11 pt) and `setup_plots()` in `scripts/two_patch_inconvenience.jl`;
annotation text uses 10–12 pt. Sizes are relative to the saved canvas (`size`, `dpi`), so
a figure scaled down in LaTeX shrinks its text in proportion.
 
![Figure 1](results/fig1_forcing.png)
 
**Figure 1 — Demand Functions.** Top row: road trip-generation rate
$`\gamma^{\mathrm{road}}_{k}(u,v)`$ for (a) 1→2 and (b) 2→1. The evening-peaked 2→1 rate
mirrors the morning one. Bottom row:
scheduled train frequency (c) $`n_{12}(u,v)`$ and (d) $`n_{21}(u,v)`$ with the shared
double-peak structure of the commute (peaks of 12, 22 and 4 trains/h for baseline, transit
and disruption). The numerical conservation check — drift of the population and fleet
invariants of order $`10^{-15}`$–$`10^{-13}`$ over the whole run — is reported in
`model_report.txt` and in the `drift_people`, `drift_vehicles` columns of
`scenario_comparison.csv`.

![Figure 1b](results/fig1b_mode_shares_co2.png)

**Figure 1b — Mode-eligible shares and daily CO₂ by mode.** (a) Population shares
$`\rho`$ per scenario, stacked as stay (neither mode), road and rail: baseline
0.05 / 0.65 / 0.30, transit-oriented 0.05 / 0.35 / 0.60 and rail disruption 0.10 / 0.85 / 0.05.
(b) Daily CO₂ in tonnes, stacked by mode (road + rail): 100 t (baseline), 62 t
(transit-oriented) and 218 t (rail disruption).

![Figure 2](results/fig2_occupancy.png)
 
**Figure 2 — Patch occupancy, rail users and corridor densities.** (a, b) Fraction of the
population in the residential and commercial patches over one 24-h cycle: the morning exodus
from patch 1 and the evening return are visible in every scenario. (c, d) Fraction of the
population using public transportation in direction 1→2 and 2→1, i.e. the people waiting on
the platform plus the people on the train, $`Q + T`$. In the single-class model the platform
queue drains slowly (the long, nearly linear decline after each peak), so rail users remain a
large share of the population for most of the day: the peak is about 0.59 (transit-oriented,
1→2) and 0.37 at the baseline. (e, f) Vehicle density on the two corridors. The rail-disruption scenario carries by far the most vehicles, yet its diurnal
swing in patch occupancy is not proportionally larger: the departure-suppression term
$`e^{-\alpha\beta C}`$ partly offsets the reallocation of demand from rail to road rather than
simply relocating the same completed trips onto a different mode.
 
![Figure 3](results/fig3_speed_emissions.png)
 
**Figure 3 — Congestion, speed and emissions.** (a, b) Mean corridor speed
$`V^{\mathrm f}e^{-\beta C}`$ against the 75 mi/h free-flow limit (dashed). The minimum
speed on 1→2 is about 71 mi/h at the baseline and 74 mi/h in the transit-oriented scenario, and falls to about 60 mi/h when rail service is cut and
demand is reallocated to the road. (c) Road CO₂ emission rate on a logarithmic scale.

![Figure 3b](results/fig3b_emissions.png)

**Figure 3b — Emission rates and daily CO₂ by road and rail.** (a) Road emission rate
(logarithmic axis) and (b) rail emission rate (linear axis, kg/h) over the day, one line per
scenario. (c) Daily CO₂ [t/day] by mode, road and rail side by side for each scenario:
the 3.5-fold spread between the transit-oriented (62 t) and rail-disruption (218 t) totals
is driven almost entirely by the road component (22 t against 200 t), whereas the rail
component varies only between 18 t and 42 t.

![Figure 4](results/fig4_rail_performance.png)
 
**Figure 4 — Rail performance.** One panel per scenario: train demand
(grey), realised boarding (solid) and arrivals (dotted) for direction 1→2 in full colour
(morning peak) and for 2→1 in a lighter tone (evening peak), with the scheduled seat capacity
(dashed) drawn once because the schedule is symmetric ($`n_{12} = n_{21}`$, trains shuttle).
The gap between demand and boarding is ridership left on the platform. The windows in which
demand exceeds the scheduled seats are quantified in Figures 4.1–4.4: about 5 h around each
peak at the baseline, 4.3 h with the transit package (which adds more rail demand than
seats) and 6–6.5 h, but for far fewer travellers, under disruption.

![Figure 4.1](results/fig_inconvenience_concept.png)

**Figure 4.1 — What the inconvenience degree is** (illustration with the baseline parameters, one
direction, 2→1). The grey curve is rail demand and the dashed curve the scheduled seat capacity
$`K(t)`$. The shaded area between them is the inconvenience degree
$`I = \int[\mathrm{Dem}-K]_+\,dt = 14\,531`$ people: travellers who want to leave
when no seat is free and wait in the platform queue for a later train. The dots on the
capacity curve are the two crossings, $`t_0 = 12{:}21`$ (demand starts to exceed seats) and
$`t_1 = 17{:}30`$ (seats catch up), which bound a window $`\Delta = 5`$ h 09 m (arrow). The
vertical bracket is the worst instant, a maximum deficit of 5 292 people/h at 15:04.

![Figure 10](results/fig_transit_rail_12.png)

**Figure 4.2 — Transit-oriented scenario, direction 1→2.** The same construction for the
morning peak: $`I_{12} = 31\,964`$ people over [03:09, 07:28] (4 h 19 m), with a peak
deficit of 13 650 people/h at 05:38.

![Figure 11](results/fig_transit_rail_21.png)

**Figure 4.3 — Transit-oriented scenario, direction 2→1.** The evening mirror image:
$`I_{21} = 27\,439`$ people over [12:16, 16:37] (4 h 22 m), peak deficit 11 575 people/h
at 14:38. The figure keeps only demand, seat capacity and the shaded unmet demand; the centroid
and the other summary numbers are in the table below, and the realised boarding is in Figure 4.

![Figure 4.4](results/fig_inconvenience_scenarios.png)

**Figure 4.4 — Inconvenience degree by scenario.** Rows are the directions, columns the
scenarios; the y-axis is shared along a row, so the panel sizes are comparable, and each
panel reports its $`I`$ [people]. The transit package has the largest $`I`$ because rail
demand rises more than the seats do; rail disruption has the smallest because few people
want rail.

| scenario | direction | $`I`$ (people) | $`t_0`$ | $`t_1`$ | duration | $`t_{\mathrm{pk}}`$ | $`\bar t`$ | $`d_{\mathrm{pk}}`$ (people/h) | seats / demand |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 1 → 2 | 13 672 | 03:23 | 08:27 | 5 h 04 m | 06:03 | 06:00 | 5 035 | 102 % |
| Baseline | 2 → 1 | 14 531 | 12:21 | 17:30 | 5 h 09 m | 15:04 | 15:01 | 5 292 | 98 % |
| Transit-oriented | 1 → 2 | 31 964 | 03:09 | 07:28 | 4 h 19 m | 05:38 | 05:30 | 13 650 | 123 % |
| Transit-oriented | 2 → 1 | 27 439 | 12:16 | 16:37 | 4 h 22 m | 14:38 | 14:34 | 11 575 | 122 % |
| Rail disruption | 1 → 2 | 5 173 | 04:05 | 10:09 | 6 h 05 m | 06:57 | 07:01 | 1 545 | 112 % |
| Rail disruption | 2 → 1 | 6 357 | 13:01 | 19:29 | 6 h 28 m | 16:03 | 16:08 | 1 806 | 99 % |

"seats / demand" is the daily scheduled seats over the daily rail demand.

The shortfall crests **before** demand does in both directions (05:38 against a demand peak
near 05:45; 14:38 against 14:45 in the transit-oriented scenario). This is the quantitative
statement of the schedule-lag problem: rail demand peaks at the commute hours with sharpness
$`m_{\mathrm{train}} = 8`$, while the schedule $`n_k(u,v)`$ ramps on the same hours, so the
gap is widest while the seats are still ramping up. A peak-time number alone would hide
this; the centroid $`\bar t`$ makes it explicit.

** Econometrics**
 
![Figure 5](results/fig5_welfare_elasticity_singleclass.png)
 
**Figure 5 — Welfare and elasticity.** (a) Cobb–Douglas indifference map
$`U = x^{1/2}y^{1/2}`$ over mobility $`x`$ (completed person-trips per capita per day) and clean
air $`y`$ (inverse per-capita CO₂), with the three scenario points: rail disruption buys the most
mobility at the lowest environmental quality, the transit-oriented scenario the reverse.
(b) Welfare index and (c) marginal rate of substitution by scenario. (d) Hourly road CO₂
against corridor occupancy on log axes with the pooled fit: the elasticity of emissions with
respect to occupancy is 0.98 — slightly below the unit elasticity of free flow because the
congestion term $`e^{-(1-\eta)\beta C}`$ reduces per-vehicle throughput faster than the
emission factor rises.
 
| scenario | road CO₂ (t/day) | rail CO₂ (t/day) | total (t/day) | per capita (kg/day) | trips/capita | rail share | min speed 1→2 (mi/h) | max queue (people) | U | MRS |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline commute | 58.3 | 41.7 | 100.0 | 1.67 | 1.135 | 79 % | 71.0 | 25 219 | 0.825 | 0.528 |
| Transit-oriented | 22.2 | 40.2 | 62.4 | 1.04 | 1.918 | 95 % | 73.8 | 32 685 | 1.358 | 0.501 |
| Rail disruption | 200.4 | 17.9 | 218.3 | 3.64 | 1.078 | 34 % | 59.6 | 15 287 | 0.544 | 0.255 |

(`results/scenario_comparison.csv`, single-class model. The maximum queue of tens of thousands
of people is the unrelieved rail queue discussed in §7.)

![Figure 6](results/fig6_mode_choice_demo.png)
 
**Figure 6 — Mode choice as a random-utility logit (two income classes).** (a) Generalised
cost $`C + vT`$ of car (solid) and transit (dashed) against car travel time, with
$`v_H = 30`$ and $`v_L = 10`$ \$/h; the markers are the indifference times — about 31 min
for the lower-income class and 55 min for the higher-income class, which values the time
lost on the slower transit trip far more. (b) Car share by class, the latent-class aggregate
and, dotted, a mixed logit integrating over a lognormal value of time for the lower-income
class. (c) Instantaneous equilibrium $`s = p(T(F(s)))`$ against travel demand with the
congestion feedback through the BPR function: the aggregate car share falls from 0.70 to
0.56 as demand grows to 15 000 trips/h while the no-feedback share stays flat. (d) Adaptive
adjustment $`\dot s = \lambda(p - s)`$ after the parking charge rises from 4 to 10 \$: both
classes relax to the new equilibrium (dotted), the lower-income class moving more because
its cost sensitivity is higher.
 
| class | weight | $`\beta^C`$ (1/\$) | $`\beta^T`$ (1/h) | value of time (\$/h) | $`\alpha_{\mathrm{car}}`$ | car share at free flow | own time elasticity | own cost elasticity |
|---|---|---|---|---|---|---|---|---|
| higher income | 0.40 | 0.04 | 1.20 | 30 | 1.0 | 0.870 | −0.025 | −0.047 |
| lower income | 0.60 | 0.10 | 1.00 | 10 | 0.0 | 0.588 | −0.066 | −0.369 |
 
![Figure 7](results/fig7_class_choice.png)
 
**Figure 7 — Mode choice by income class across scenarios.** (a, b) Adaptive car share
$`s_{g,12}(t)`$ of the higher- and lower-income class. Outside the disruption the shares
are almost flat over the day because the baseline road time barely moves the utilities;
the policies shift the *level*: the transit package lowers the lower-income car share from
0.59 to 0.43 and the higher-income share from 0.87 to 0.78. (c) Endogenous platform wait $`Q/B`$ in direction 1→2: 33 min at the
baseline ($`1/\kappa`$), 25 min with the transit package, and a morning peak of about
110 min when rail service is cut — which is what pushes both classes to the car within the
day in (a, b), the self-limiting response of ridership to crowding. (d) Change in the
trip-weighted consumer surplus by class relative to the baseline: the transit package is
worth about 3.9 \$ per trip to both classes and the disruption costs 4.5–4.8 \$ per trip.
 
![Figure 8](results/fig8_class_outcomes.png)
 
**Figure 8 — Class outcomes by scenario.** (a) Realised rail share of trips: 15 % vs. 45 %
at the baseline for the higher- and lower-income class, 23 % vs. 58 % with the transit
package, 5 % vs. 23 % under disruption. (b) Door-to-door time per trip: the lower-income
class spends about twice as long travelling (36–40 min vs. 17–21 min) because it rides the
slower mode. (c) Money spent on travel per capita per day and (d) attributable CO₂ per
capita per day: the transit package lowers both for both classes; the disruption raises
spending and emissions most for the lower-income class in relative terms.
 
| scenario | class | trips / capita | rail share | car share $`s_{12}`$ | CS (\$/trip) | ΔCS vs. baseline | min / trip | \$ / capita / day | kg CO₂ / capita / day |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | higher income | 1.28 | 15 % | 0.87 | 14.14 | — | 19 | 10.49 | 4.84 |
| Baseline | lower income | 1.34 | 45 % | 0.59 | −5.45 | — | 36 | 8.56 | 4.25 |
| Transit-oriented | higher income | 0.94 | 23 % | 0.78 | 18.00 | +3.86 | 21 | 6.62 | 3.09 |
| Transit-oriented | lower income | 0.94 | 58 % | 0.43 | −1.63 | +3.82 | 38 | 4.72 | 2.57 |
| Rail disruption | higher income | 1.56 | 5 % | 0.95 | 9.63 | −4.51 | 17 | 15.37 | 7.45 |
| Rail disruption | lower income | 1.55 | 23 % | 0.77 | −10.22 | −4.77 | 36 | 13.23 | 6.42 |
 
The level of the consumer surplus is only defined up to the normalisation of the mode
constants; differences across scenarios within a class are the meaningful quantity.

### Travel times, delay and time budget (two-class model, Figures 8b–8g)

All times are door-to-door minutes for the final day, computed from the two-class
diagnostics (`class_travel_times` in `scripts/plots_classes.jl`).

* **Road time** $`= 60\,L/V`$, with $`V = V^{\mathrm f}e^{-\beta C}`$ the corridor speed set by
  the *total* road occupancy $`C`$ of both classes. Free flow is $`60 \cdot 12/75 = 9.6`$ min.
  It is in-vehicle time only (no access or parking time).
* **Rail time** $`= 60\,(w + 1/\mu^{\mathrm{train}})`$: platform wait plus ride. The wait is
  $`w = \max(1/\kappa,\; Q/\mathrm{cap})`$ (Little's law, floored at the mean boarding time
  $`1/\kappa`$); the ride is $`1/\mu^{\mathrm{train}} = 33`$ min and does not vary. The flat rail segments are
  therefore the floor $`60(1/\kappa + 1/\mu^{\mathrm{train}})`$: 67 min for the baseline,
  58 min transit-oriented, 83 min rail disruption. A rail curve rises above its
  floor only while $`Q/\mathrm{cap}`$ exceeds $`1/\kappa`$; capacity itself follows the timetable
  $`n_k(t)`$, which is why the rail curves bump at different hours in 2→1.
* **Mean time per trip** (Figure 8b) is the average of the two, weighted by the people
  starting a trip by each mode in that hour: road $`\vartheta\sum_g D_g`$, rail $`\sum_g \mathrm{Dem}_g`$.
  Worked example, baseline 1→2 at 07:30: road 11.2 min (57 % of trips), rail 66.7 min (43 %),
  mean $`0.57 \cdot 11.2 + 0.43 \cdot 66.7 = 34.8`$ min. This mix effect is why rail disruption
  looks fastest off-peak (79 % of travellers drive) although no rail rider is faster.

| figure | content |
|---|---|
| `fig8b_travel_time` | mean travel time per trip by scenario, 1→2 and 2→1, with the free-flow road time |
| `fig8c_travel_time_by_mode` | road time (top) and rail time (bottom) by direction, so the mode mix does not move the curves |
| `fig8d_travel_time_by_class` | mean time per trip by income class (rows) and direction (columns) |
| `fig8e_delay` | mean delay per trip: time of the mode used minus its uncongested time (road $`60L/V^{\mathrm f}`$; rail $`60(1/\kappa + 1/\mu^{\mathrm{train}})`$), weighted by departures. It does not charge anyone for switching mode. Example: rail disruption at the AM peak, road 3.1 min × 78 % + rail 60.8 min × 22 % = 15.9 min |
| `fig8f_time_budget` | stacked time per capita per day and per trip: driving, waiting, riding |
| `fig8g_person_hours` | total person-hours, vehicle-hours, platform-hours and train-hours |

All of these are averages over the departing population, not the experience of a typical
traveller: each person has the road time or the rail time. The rail ride of 33 min follows
from $`1/\mu^{\mathrm{train}}`$ (about 23 mph over the 13-mi route), so the road–rail gap partly reflects that
assumption.
 
![Figure 9](results/fig9_demand.png)
 
**Figure 9 — Demand functions for private and public transportation.** (a) The per-capita
trip-generation rates of §2.7 in direction 1→2: the road demand function
$`\gamma^{\mathrm{road}}(u,v)`$ by scenario (peak 0.30 /h at the baseline, 0.46 under
disruption, 0.19 with the transit package) and
the rail demand function $`\gamma^{\mathrm{train}}(u,v)`$ (black, peak 0.36 /h, common to
all scenarios). (b) The private demand these functions generate, people departing by car
per hour, $`\vartheta_{12} D_{12} M`$: about 4 300 /h at the baseline peak, 6 300 under
disruption, 2 100 with the transit package. (c) The public
demand, people joining the station queue per hour, $`\mathrm{Dem}_{12} M`$: 2 700 /h at the
baseline, 4 700 with the transit package, 460 under disruption. The realised flows in (b, c)
peak around 07:00 although the functions in (a) peak at 08:00, because demand is the rate
times the people still in the residential patch, which is drained as the morning goes on.
(d) Daily person-trips demanded per capita by mode: 0.85 road and 0.52 rail at the baseline,
0.41 and 0.88 with the transit package, 1.42 and 0.09 under disruption. Direction 2→1 mirrors 1→2 with the evening peak. In the two-class model
(§2.11) the split between (b) and (c) is no longer imposed through $`\rho`$ but produced by
the logit of each class.
 
## 8. Post-processing and econometrics
 
`diagnostics(sol, p)` re-evaluates `fluxes` on the saved states of the final day and returns
one NamedTuple with the time series, the daily totals, statistical reductions, regression
elasticities, welfare features and the conservation check:
 
* **Daily totals** by trapezoidal quadrature: road and rail CO₂, completed person-trips
  (road: $`\int\sum_k\vartheta_k A_k\,dt`$; rail: $`\int\sum_k\mathrm{Arr}_k\,dt`$), realised rail
  share, vehicle-miles travelled, mean, minimum and space-mean speeds.
* **Rail operations**: maximum queue, mean platform wait by Little's law
  $`W_q = \overline{Q}/\overline{B}`$, the fraction of the day in which demand exceeds seat
  capacity, and the fraction in which road departures are vehicle-limited (the `min` in $`D_k`$
  is active in the evening return from the commercial patch, where only the vehicles that
  drove in are available).
* **Cobb–Douglas welfare** (`utility_features(x, y; alpha)`): $`U = x^\alpha y^{1-\alpha}`$,
  marginal utilities $`U_x = \alpha U/x`$, $`U_y = (1-\alpha)U/y`$, marginal rate of substitution
  $`\mathrm{MRS} = U_x/U_y = \alpha y/((1-\alpha)x)`$, second derivatives $`U_{xx}, U_{yy} \le 0`$,
  $`U_{xy} \ge 0`$, and the constant elasticities $`\alpha`$ and $`1-\alpha`$. The function is fully
  broadcast, so it also evaluates the indifference map on a grid.
* **Elasticities** (`elasticity(X, y)`): OLS through the Moore–Penrose pseudo-inverse,
  $`b = X^{+}y`$. Within each scenario, $`\ln E^{\mathrm{road}} = b_0 + b_1\ln C`$ gives the
  emission–occupancy elasticity (0.95–0.99) and $`\ln\bar V = b_0 + b_1 \ln C`$ the
  speed–occupancy elasticity; the pooled fit stacks all scenarios; the cross-scenario
  regression $`\ln E^{\mathrm{daily}} = b_0 + b_1\ln\rho^{\mathrm{road}} + b_2\ln\Delta^{\mathrm{road}}`$
  is exactly identified with three scenarios (no residual degrees of freedom, $`R^2 = 1`$ by construction), so it is
  reported with its condition number as a sensitivity indicator only, not as a test.
* **Conservation** over the full run: maximum drift of both invariants, clock radius error
  and minimum state value, all written to `model_report.txt`.
**Validation.** `test/reference_metrics_scipy.csv` was produced by an independent SciPy
implementation of the same equations at the same tolerances; its columns match
`results/scenario_comparison.csv` and the two agree to about five significant digits;
`test/reference_class_metrics_scipy.csv` plays the same role for `results/class_metrics.csv`.
 
## 9. References
 
* Anderies, J. M. (2015). Understanding the dynamics of sustainable social-ecological systems:
  human behavior, institutions, and regulatory feedback networks. *Bulletin of Mathematical
  Biology*, 77, 259–280.
* Ghude, S. D., Chate, D. M., Jena, C., Beig, G., Kumar, R., Barth, M. C., Pfister, G. G.,
  Fadnavis, S., & Pithani, P. (2016). Premature mortality in India due to PM2.5 and ozone
  exposure. *Geophysical Research Letters*, 43, 4650–4658.
* Underwood, R. T. (1961). Speed, volume and density relationships. *Quality and Theory of
  Traffic Flow*, Yale Bureau of Highway Traffic, 141–188.
* Rackauckas, C., & Nie, Q. (2017). DifferentialEquations.jl – a performant and feature-rich
  ecosystem for solving differential equations in Julia. *Journal of Open Research Software*,
  5(1), 15.
