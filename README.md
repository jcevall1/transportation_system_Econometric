# Two-patch road and rail dynamics in Julia

A Julia simulation of a residential patch and a commercial patch connected by **two directional road corridors and two directional rail links**. Link 1 carries trips from residential to commercial; link 2 carries the reverse direction. People can remain in a patch, drive, wait at a station, or ride a train. Cars are parked in a patch or traveling on a corridor.

This project is motivated by [acossairt/traffic_air_quality_modeling](https://github.com/acossairt/traffic_air_quality_modeling), particularly its two-patch public-transport model. The implementation is independent, with conserved populations and vehicles, capacity-limited transport, and demand that responds to congestion and queues. Its assumptions are an illustrative commuting scenario, not calibrated observations or a reproduction of the reference project's results.

Here **density means a dimensionless proportion**, not people per area, vehicles per mile, or train passengers per rail mile. The residential patch begins with substantially more people than the commercial patch.

## Run

Use Julia 1.10 or newer. The model and plotting driver use Julia and standard libraries only; no Julia package downloads are required. Figures are rendered by [GNUplot](http://www.gnuplot.info/) with its SVG, `pngcairo`, and `pdfcairo` terminals; GNUplot 5.4 or newer is recommended. Make `gnuplot` available on `PATH`, or set the `GNUPLOT` environment variable to its executable path. If GNUplot is missing, figure generation reports the missing renderer; `--no-plots` still runs the model and data export.

In the prepared cloud environment, activate the installed tools in your shell:

```bash
export PATH="/workspace/.tools/two-patch-julia/bin:/workspace/.tools/gnuplot/bin:$PATH"
export JULIA_DEPOT_PATH="/workspace/.tools/julia-depot"
```

From this repository:

```bash
julia --project=. scripts/run.jl --config configs/default.toml --output outputs
julia --project=. test/runtests.jl
```

The default is a 24-hour simulation starting at midnight, with a 10-second integration step. Edit a copy of [`configs/default.toml`](configs/default.toml) to change parameters; two-entry arrays always mean **residential origin, commercial origin**. A scenario file can override a subset of the defaults, for example:

```toml
initial_patch_people = [17000.0, 3000.0]
trains_per_hour = [6.0, 6.0]
seats_per_train = [240.0, 240.0]
```

```bash
julia --project=. scripts/run.jl --config scenario.toml --hours 24 --dt-seconds 5 --output scenario_outputs
julia --project=. scripts/run.jl --output data_only --no-plots
```

The explicit integrator limits transfers at their sources, rather than clipping negative stocks after a step. Configuration validation rejects invalid stocks, capacities, and excessively large time steps. Compare 10- and 5-second results after a substantial scenario change to check sensitivity to the first-order time integration.

## Figures and data

The run writes `parameters.toml` with the assumptions used, `summary.toml` with conservation diagnostics and integrated flows/emissions, and `timeseries.csv` with counts, proportions, demand, costs, flows, and emission rates. The four figure stems are exported as SVG, PNG, and PDF:

| Figure / PDF | Panels |
| --- | --- |
| [Occupancies](outputs/01_occupancies.pdf) | Patch people and parked-car proportions; road passenger and vehicle proportions; onboard train passenger proportions and seat bounds; queue proportions |
| [Endogenous demand](outputs/02_endogenous_demand.pdf) | Train and car departure intensities, with γ₁ and γ₂ in separate mode panels |
| [Speeds and emissions](outputs/03_speed_and_emissions.pdf) | Mean corridor speeds and the 75 mi/h limit; running, cold-start, and total CO₂ rate per origin patch |
| [Train flows](outputs/04_train_flows.pdf) | Percentage of intended trips choosing train; platform arrivals, boardings, destination arrivals, and offered seats/hour for each direction |

“Train percentage” means the share of **intended trips** choosing rail, not the percentage of all residents traveling. Platform arrivals are new train demand; destination arrivals are passengers finishing their journey. Offered seats/hour is a service rate, distinct from seats onboard the links.

![Patch, corridor, train, and queue proportions](outputs/01_occupancies.png)

![Endogenous train and car demand](outputs/02_endogenous_demand.png)

![Corridor speeds and patch emission rates](outputs/03_speed_and_emissions.png)

![Train mode share, passenger flows, and seat capacity](outputs/04_train_flows.png)

## Dimensionless densities and initial conditions

The integration conserves counts internally. All person compartments use the same denominator, the initial **total population** `N₀ = 20,478`, including people in patches, car passengers, queues, and trains. All vehicle compartments use initial **total vehicles** `V₀ = 8,970`, including parked and traveling cars. These denominators remain fixed throughout the run:

| State | Dimensionless density |
| --- | --- |
| People in patch `i` | `xᵢ = Xᵢ/N₀` |
| Parked cars | `pᵢ = Pᵢ/V₀` |
| Cars on outgoing corridor | `cᵢ = Cᵢ/V₀` |
| People in cars on outgoing corridor | `θCᵢ/N₀`, with `θ = 1.4` people/car |
| People in station queue | `qᵢ = Qᵢ/N₀` |
| People onboard outgoing train link | `tᵢ = Tᵢ/N₀` |

Every plotted occupancy proportion lies between zero and one. A train proportion is a fraction of **all system people**, not a load factor relative to seats. The corresponding onboard seat bound uses `Hᵢ/N₀`. A corridor's vehicle proportion is a fraction of **all system vehicles**; its passenger proportion uses **all system people**. Physical link lengths still set travel times and emissions, but are never occupancy denominators.

| Initial count at midnight | Residential origin / patch 1 | Commercial origin / patch 2 |
| --- | ---: | ---: |
| People in patch | 17,000 | 3,000 |
| Parked cars | 7,500 | 1,300 |
| Cars on outgoing corridor | 110 | 60 |
| People in station queue | 60 | 20 |
| People onboard outgoing rail link | 100 | 60 |

Thus the residential and commercial patches start at approximately **0.8302 and 0.1465 of the total population**. Among people initially inside the two patches, the split is **85% residential and 15% commercial**. The remaining system population is already traveling or queuing. Patch counts exclude these travelers. Fixed average occupancy is 1.4 people/car, so aggregate counts and flows may be fractional.

## Default assumptions

The residential-origin departure preference peaks in the morning; the commercial-origin preference peaks in the evening. Road exit bottlenecks generate congestion below the 75 mi/h free-flow limit. Each rail direction has a 12-minute mean journey and a 12-minute service headway.

| Parameter | Residential → commercial | Commercial → residential |
| --- | ---: | ---: |
| Road length | 6 mi | 6 mi |
| Free-flow speed / speed limit | 75 mi/h | 75 mi/h |
| Road storage | 1,080 vehicles | 1,080 vehicles |
| Road flow capacity | 2,250 vehicles/h | 2,250 vehicles/h |
| Receiving response rate | 2.5 h⁻¹ | 2.5 h⁻¹ |
| Road exit bottleneck | 1,650 vehicles/h | 1,500 vehicles/h |
| Rail length and mean speed | 9 mi, 45 mi/h | 9 mi, 45 mi/h |
| Train service | 5 trains/h × 240 seats | 5 trains/h × 240 seats |
| Offered rail capacity | 1,200 people/h | 1,200 people/h |
| Effective onboard capacity | 240 people | 240 people |
| Boarding response rate | 12 h⁻¹ | 12 h⁻¹ |
| Base departure intensity | 0.012 h⁻¹ | 0.012 h⁻¹ |
| Morning departure amplitude | 0.700 h⁻¹ | 0.055 h⁻¹ |
| Evening departure amplitude | 0.055 h⁻¹ | 0.650 h⁻¹ |
| Parking time | 8 min | 5 min |
| Rail access time | 4 min | 4 min |
| Car trip cost / train fare | $4 / $2.50 | $4 / $2.50 |

Shared assumptions are a $24/hour value of time, 60% baseline car preference, a 12-minute mode-choice cost scale, and a 60-minute trip-suppression cost scale. Daily morning/evening peaks occur at 07:30/17:00, with Gaussian widths of 1.2/1.5 hours. The reference generalized cost is 20 minutes.

## Dynamics and conservation

Let `j` be the patch opposite origin `i`. Counts are patch people `Xᵢ`, parked cars `Pᵢ`, road cars `Cᵢ`, queued people `Qᵢ`, and onboard people `Tᵢ`. Flows are car departures `Fᵢ`, car arrivals `Gᵢ`, platform arrivals `Aᵢ`, boardings `Bᵢ`, and rail destination arrivals `Dᵢ`. Car flows are vehicles/hour; rail flows are people/hour. With `θ = 1.4` people/car:

$$
\begin{aligned}
\dot X_i &= -\theta F_i-A_i+\theta G_j+D_j, &
\dot P_i &= -F_i+G_j,\\
\dot C_i &= F_i-G_i, &
\dot Q_i &= A_i-B_i, &
\dot T_i &= B_i-D_i.
\end{aligned}
$$

Hence total people `Σᵢ(Xᵢ + θCᵢ + Qᵢ + Tᵢ)` and total vehicles `Σᵢ(Pᵢ + Cᵢ)` are conserved. In the dimensionless densities above, with `ρ = θV₀/N₀`, this is:

$$
\sum_i(x_i+\rho c_i+q_i+t_i)=1,\qquad
\sum_i(p_i+c_i)=1.
$$

Car passengers must be included with `ρcᵢ` in the population balance; directly adding car and person proportions would mix denominators. Every step subtracts a transfer from its source and adds it to its destination.

### Roads and speeds

The corridor is a single storage compartment. Let `Kᵢ` be vehicle storage, `μᵢ` the receiving response rate, `qmax,ᵢ` road capacity, `ḡᵢ` the exit bottleneck, and `Lᵢ` road length:

$$
G_i=\min\left(\frac{v_{\max,i}}{L_i}C_i,\;q_{\max,i},\;\bar g_i\right),\qquad
R_i=\min\left(q_{\max,i},\;\mu_i[K_i-C_i]_+\right),\qquad
v_i=\frac{L_iG_i}{C_i}.
$$

An empty road is assigned free-flow speed, so `0 ≤ vᵢ ≤ 75 mi/h`. Admitted departures are limited by receiving supply `Rᵢ`, intended demand, available parked cars, and storage. People whose intended car trip cannot enter remain in their patch and reconsider later. There is no separate car-queue compartment.

### Endogenous demand: γ₁ and γ₂

γ₁ denotes **residential-origin departure intensity** and γ₂ **commercial-origin departure intensity**, with separate car and train values in h⁻¹. They are rates, not occupancy proportions.

A periodic activity curve `aᵢ(t)` is the base rate plus morning and evening Gaussian peaks. This daily preference is exogenous. The actual departure intensities depend endogenously on current speed, queues, and car availability. Generalized costs are in minutes:

$$
\begin{aligned}
 c_i^{car} &= 60L_i/\max(v_i,0.1)+\text{parking}_i
               +60\,\text{car-cost}_i/\text{value-of-time},\\
 c_i^{train} &= 60\tau_i+\text{access}_i+30/f_i+60Q_i/S_i
               +60\,\text{fare}_i/\text{value-of-time}.
\end{aligned}
$$

Here `τᵢ` is rail travel time in hours, `fᵢ` is trains/hour, and `Sᵢ` is offered seats/hour. Train cost includes half a service headway and the queue/service ratio. The 0.1 mi/h cost floor keeps perceived delay finite at a stopped road without changing simulated speed.

With car availability `rᵢ = min(1, θPᵢ/Xᵢ)`, baseline car preference `p = 0.60`, and mode-cost scale `σ = 12 min`, intended train share is:

$$
s_i=\frac{(1-p)e^{-c_i^{train}/\sigma}}
{p r_i e^{-c_i^{car}/\sigma}+(1-p)e^{-c_i^{train}/\sigma}}.
$$

The implementation evaluates this ratio stably in log space. If no car is available, all intended trips choose train. Let `c*ᵢ` be the cheapest available mode cost and `[x]₊ = max(x, 0)`. Then:

$$
u_i=e^{-[c_i^*-20]_+/60},\qquad
\gamma_i^{train}=a_i(t)u_is_i,\qquad
\gamma_i^{car}=a_i(t)u_i(1-s_i).
$$

Desired platform arrivals are `Aᵢ = γᵢᵗʳᵃⁱⁿXᵢ`; intended car departures are `γᵢᶜᵃʳXᵢ/θ`. Source-stock limits apply to both flows. A high γ therefore does not guarantee immediate service. Changing road congestion or station queues at the same clock time changes these intensities.

### Trains and station queues

Each rail link is a continuous passenger reservoir with `τᵢ = rail length / rail speed`, offered capacity `Sᵢ = fᵢ × seats/train`, and effective onboard seats `Hᵢ = Sᵢτᵢ`. Destination arrivals are `Dᵢ = Tᵢ/τᵢ`. Boardings satisfy:

$$
B_i=\min\left(b_iQ_i,\;S_i,\;Q_i/\Delta t,\;
                [H_i-T_i]_+/\Delta t+D_i\right).
$$

This accounts for station response, offered seats, available waiting people, and onboard space, including seats freed during the step. Default service supplies 1,200 seats/hour with at most 240 passengers onboard each directional link. The occupancy figures divide onboard passengers and the capacity bound by `N₀`, without a distance or area denominator.

### Emission rates

The plotted pollutant is **CO₂**. For speed `vᵢ` in mi/h and road stock `Cᵢ` in vehicles, the illustrative running factor is:

$$
e_i(v)=320\left[1+1.2\left(1-v_i/75\right)\right]
\quad\text{g CO₂/(vehicle-mile)},
$$

$$
E_i^{run}=e_i(v)v_iC_i/1000,\qquad
E_i^{cold}=200\times0.65\times F_i/1000,\qquad
E_i^{total}=E_i^{run}+E_i^{cold}.
$$

Rates are kg CO₂/hour. The cold-start term assumes 65% of admitted car departures incur an excess 200 g CO₂/start. Running emissions use instantaneous vehicle miles/hour rather than assigning a whole trip's emissions at departure. Counts are recovered from the internally conserved system; a dimensionless occupancy proportion alone is not an emission rate.

**Patch allocation:** all running emissions on an outgoing corridor and its cold starts are attributed to its origin patch. This is an accounting convention, not a spatial pollution or exposure calculation. Rail emissions are omitted. These coefficients are scenario assumptions, not a validated emissions inventory. Fleet composition, actual temperature, engine soak time, acceleration, and zero-speed idling are not modeled.

## Scope and interpretation

The system is closed, with fixed vehicle occupancy, corridor storage, and train service. Rail links represent average service rather than discrete trains, timetables, or individual seats. The compartment approach gives distributed/exponential residence times instead of exact travel delays. Station queues have no hard occupancy cap. People have no individual workplace, home identity, or mandatory return journey: daily preferences guide movement without guaranteeing everyone returns home. Demand can be deferred or change mode, but the model does not create population.

Use exported counts and conservation diagnostics alongside the dimensionless density figures. Calibrate trip rates, costs, bottlenecks, service, and fleet emissions against observations before applying results to a real network.
