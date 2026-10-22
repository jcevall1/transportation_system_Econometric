module TwoPatchTransport

using Printf
using TOML

export Config, SimulationResult, simulate, rates, override, initial_state,
       simulation_summary, read_config, write_outputs, save_figures, main

const PATCH_LABELS = ("Residential", "Commercial")
const DIRECTION_LABELS = ("Residential → Commercial", "Commercial → Residential")
const STATE_NAMES = ("patch_people", "parked_cars", "road_cars", "queue_people", "train_people")

"""Illustrative inputs; paired entries always use residential/commercial origin order."""
Base.@kwdef struct Config
    duration_hours::Float64 = 24.0
    time_step_seconds::Float64 = 10.0
    road_length_mi::NTuple{2,Float64} = (6.0, 6.0)
    speed_limit_mph::NTuple{2,Float64} = (75.0, 75.0)
    road_storage_vehicles::NTuple{2,Float64} = (1080.0, 1080.0)
    road_capacity_vehicles_h::NTuple{2,Float64} = (2250.0, 2250.0)
    road_receiving_rate_h::NTuple{2,Float64} = (2.5, 2.5)
    road_exit_capacity_vehicles_h::NTuple{2,Float64} = (1650.0, 1500.0)
    people_per_car::Float64 = 1.4
    rail_length_mi::NTuple{2,Float64} = (9.0, 9.0)
    rail_speed_mph::NTuple{2,Float64} = (45.0, 45.0)
    trains_per_hour::NTuple{2,Float64} = (5.0, 5.0)
    seats_per_train::NTuple{2,Float64} = (240.0, 240.0)
    boarding_rate_per_hour::NTuple{2,Float64} = (12.0, 12.0)
    base_departure_rate_h::NTuple{2,Float64} = (0.012, 0.012)
    morning_departure_rate_h::NTuple{2,Float64} = (0.70, 0.055)
    evening_departure_rate_h::NTuple{2,Float64} = (0.055, 0.65)
    morning_peak_hour::Float64 = 7.5
    evening_peak_hour::Float64 = 17.0
    morning_width_hours::Float64 = 1.2
    evening_width_hours::Float64 = 1.5
    car_preference::Float64 = 0.60
    mode_cost_scale_minutes::Float64 = 12.0
    demand_cost_scale_minutes::Float64 = 60.0
    reference_cost_minutes::Float64 = 20.0
    parking_minutes::NTuple{2,Float64} = (8.0, 5.0)
    rail_access_minutes::NTuple{2,Float64} = (4.0, 4.0)
    car_trip_cost_dollars::NTuple{2,Float64} = (4.0, 4.0)
    train_fare_dollars::NTuple{2,Float64} = (2.5, 2.5)
    value_of_time_dollars_h::Float64 = 24.0
    running_emission_g_vehicle_mile::Float64 = 320.0
    low_speed_emission_penalty::Float64 = 1.2
    cold_start_excess_g_per_start::Float64 = 200.0
    cold_start_fraction::Float64 = 0.65
    initial_patch_people::NTuple{2,Float64} = (17000.0, 3000.0)
    initial_parked_cars::NTuple{2,Float64} = (7500.0, 1300.0)
    initial_road_cars::NTuple{2,Float64} = (110.0, 60.0)
    initial_queue_people::NTuple{2,Float64} = (60.0, 20.0)
    initial_train_people::NTuple{2,Float64} = (100.0, 60.0)
end

"""Copy a configuration with named parameter overrides, preserving other settings."""
function override(c::Config; kwargs...)
    original = (; (name => getfield(c, name) for name in fieldnames(Config))...)
    unknown = setdiff(collect(keys(kwargs)), collect(fieldnames(Config)))
    isempty(unknown) || throw(ArgumentError("Unknown configuration fields: $(join(unknown, ", "))"))
    Config(; merge(original, (; kwargs...))...)
end

rail_travel_hours(c::Config) = collect(c.rail_length_mi ./ c.rail_speed_mph)
seat_capacity_people_h(c::Config) = collect(c.trains_per_hour .* c.seats_per_train)
onboard_capacity_people(c::Config) = seat_capacity_people_h(c) .* rail_travel_hours(c)

function initial_state(c::Config)
    [c.initial_patch_people[1] c.initial_patch_people[2];
     c.initial_parked_cars[1] c.initial_parked_cars[2];
     c.initial_road_cars[1] c.initial_road_cars[2];
     c.initial_queue_people[1] c.initial_queue_people[2];
     c.initial_train_people[1] c.initial_train_people[2]]
end

function validate(c::Config)
    for name in fieldnames(Config)
        raw = getfield(c, name)
        values = raw isa Tuple ? raw : (raw,)
        all(isfinite, values) || throw(ArgumentError("$name must contain only finite numbers"))
        all(x -> x >= 0, values) || throw(ArgumentError("$name cannot be negative"))
    end
    positive = (:duration_hours, :time_step_seconds, :road_length_mi, :speed_limit_mph,
                :road_storage_vehicles, :road_capacity_vehicles_h, :road_receiving_rate_h,
                :road_exit_capacity_vehicles_h, :people_per_car, :rail_length_mi,
                :rail_speed_mph, :trains_per_hour, :seats_per_train, :boarding_rate_per_hour,
                :morning_width_hours, :evening_width_hours, :mode_cost_scale_minutes,
                :demand_cost_scale_minutes, :value_of_time_dollars_h)
    for name in positive
        raw = getfield(c, name)
        values = raw isa Tuple ? raw : (raw,)
        all(x -> x > 0, values) || throw(ArgumentError("$name must be positive"))
    end
    c.people_per_car >= 1 || throw(ArgumentError("people_per_car must be at least one"))
    0 < c.car_preference < 1 || throw(ArgumentError("car_preference must be between zero and one"))
    0 <= c.cold_start_fraction <= 1 || throw(ArgumentError("cold_start_fraction must be between zero and one"))
    all(c.initial_road_cars .<= c.road_storage_vehicles) || throw(ArgumentError("Initial cars exceed road storage"))
    all(collect(c.initial_train_people) .<= onboard_capacity_people(c)) || throw(ArgumentError("Initial passengers exceed onboard seats"))
    max_step_h = min(minimum(c.road_length_mi ./ c.speed_limit_mph),
                     minimum(1 ./ c.road_receiving_rate_h), minimum(rail_travel_hours(c)))
    c.time_step_seconds / 3600 <= max_step_h || throw(ArgumentError(
        "time_step_seconds must be <= $(3600max_step_h) for these links"))
    nothing
end

struct SimulationResult
    config::Config
    time_hours::Vector{Float64}
    series::Dict{String,Matrix{Float64}}
end

"""Current origin-specific rates, in people/h or vehicles/h, not spatial densities."""
function rates(time_h::Real, state::AbstractMatrix, c::Config, step_h::Real)
    people, parked, road, queue, onboard = (collect(state[i, :]) for i in 1:5)
    road_arrival = min.(collect(c.speed_limit_mph ./ c.road_length_mi) .* road,
                        collect(c.road_capacity_vehicles_h), collect(c.road_exit_capacity_vehicles_h), road ./ step_h)
    speed = [road[i] > 0 ? min(c.speed_limit_mph[i], road_arrival[i] * c.road_length_mi[i] / road[i]) : c.speed_limit_mph[i] for i in 1:2]
    receiving = min.(collect(c.road_capacity_vehicles_h),
                     collect(c.road_receiving_rate_h) .* max.(collect(c.road_storage_vehicles) .- road, 0))

    travel = rail_travel_hours(c)
    seat_rate = seat_capacity_people_h(c)
    rail_arrival = min.(onboard ./ travel, onboard ./ step_h)
    seat_space_rate = max.(onboard_capacity_people(c) .- onboard, 0) ./ step_h .+ rail_arrival
    boarding = min.(collect(c.boarding_rate_per_hour) .* queue, seat_rate, seat_space_rate, queue ./ step_h)

    car_cost = 60 .* collect(c.road_length_mi) ./ max.(speed, 0.1) .+ collect(c.parking_minutes) .+
               60 .* collect(c.car_trip_cost_dollars) ./ c.value_of_time_dollars_h
    train_cost = 60 .* travel .+ collect(c.rail_access_minutes) .+ 30 ./ collect(c.trains_per_hour) .+
                 60 .* queue ./ seat_rate .+ 60 .* collect(c.train_fare_dollars) ./ c.value_of_time_dollars_h
    access = [people[i] > 0 ? min(1.0, c.people_per_car * parked[i] / people[i]) : 0.0 for i in 1:2]
    least_cost = [min(access[i] > 0 ? car_cost[i] : Inf, train_cost[i]) for i in 1:2]
    car_log_weight = [access[i] > 0 ? log(c.car_preference) + log(access[i]) - car_cost[i] / c.mode_cost_scale_minutes : -Inf for i in 1:2]
    train_log_weight = log1p(-c.car_preference) .- train_cost ./ c.mode_cost_scale_minutes
    largest = max.(car_log_weight, train_log_weight)
    car_weight, train_weight = exp.(car_log_weight .- largest), exp.(train_log_weight .- largest)
    train_share = train_weight ./ (car_weight .+ train_weight)

    hour = mod(time_h, 24.0)
    periodic_distance(peak) = mod(hour - peak + 12, 24) - 12
    morning = exp(-0.5 * (periodic_distance(c.morning_peak_hour) / c.morning_width_hours)^2)
    evening = exp(-0.5 * (periodic_distance(c.evening_peak_hour) / c.evening_width_hours)^2)
    activity = collect(c.base_departure_rate_h) .+ collect(c.morning_departure_rate_h) .* morning .+
               collect(c.evening_departure_rate_h) .* evening
    suppression = exp.(-max.(least_cost .- c.reference_cost_minutes, 0) ./ c.demand_cost_scale_minutes)
    gamma_train = activity .* suppression .* train_share
    gamma_car = activity .* suppression .* (1 .- train_share)
    train_demand = gamma_train .* people
    car_demand = gamma_car .* people ./ c.people_per_car
    car_departures = min.(car_demand, receiving, parked ./ step_h,
                          max.(collect(c.road_storage_vehicles) .- road, 0) ./ step_h .+ road_arrival)
    outgoing_people = c.people_per_car .* car_departures .+ train_demand
    source_scale = [outgoing_people[i] > 0 ? min(1.0, people[i] / (outgoing_people[i] * step_h)) : 1.0 for i in 1:2]
    car_departures .*= source_scale
    train_demand .*= source_scale

    emission_factor = c.running_emission_g_vehicle_mile .* (
        1 .+ c.low_speed_emission_penalty .* (1 .- speed ./ collect(c.speed_limit_mph)))
    running = emission_factor .* speed .* road ./ 1000
    cold = c.cold_start_excess_g_per_start * c.cold_start_fraction .* car_departures ./ 1000
    Dict(
        "speed_mph" => speed,
        "gamma_car" => gamma_car,
        "gamma_train" => gamma_train,
        "train_mode_share" => train_share,
        "train_demand_people_h" => train_demand,
        "car_demand_vehicles_h" => car_demand,
        "car_departures_vehicles_h" => car_departures,
        "road_arrival_vehicles_h" => road_arrival,
        "boarding_people_h" => boarding,
        "rail_arrival_people_h" => rail_arrival,
        "seat_capacity_people_h" => seat_rate,
        "car_generalized_cost_minutes" => car_cost,
        "train_generalized_cost_minutes" => train_cost,
        "running_emissions_kg_h" => running,
        "cold_start_emissions_kg_h" => cold,
        "total_emissions_kg_h" => running .+ cold,
    )
end

"""Conservative two-patch simulation; reported occupancies are dimensionless proportions."""
function simulate(c::Config = Config())
    validate(c)
    steps = ceil(Int, c.duration_hours * 3600 / c.time_step_seconds)
    time = collect(range(0.0, c.duration_hours; length=steps + 1))
    step_h = time[2] - time[1]
    stocks = Array{Float64}(undef, steps + 1, 5, 2)
    stocks[1, :, :] = initial_state(c)
    first_rates = rates(0.0, stocks[1, :, :], c, step_h)
    series = Dict(key => Matrix{Float64}(undef, steps + 1, 2) for key in keys(first_rates))
    for index in eachindex(time)
        current_rates = index == 1 ? first_rates : rates(time[index], stocks[index, :, :], c, step_h)
        for (key, value) in current_rates
            series[key][index, :] = value
        end
        index == steps + 1 && break
        F, G = current_rates["car_departures_vehicles_h"], current_rates["road_arrival_vehicles_h"]
        A, B, D = current_rates["train_demand_people_h"], current_rates["boarding_people_h"], current_rates["rail_arrival_people_h"]
        for i in 1:2
            j = 3 - i
            derivatives = (-c.people_per_car * F[i] - A[i] + c.people_per_car * G[j] + D[j],
                           -F[i] + G[j], F[i] - G[i], A[i] - B[i], B[i] - D[i])
            for k in 1:5
                stocks[index + 1, k, i] = stocks[index, k, i] + step_h * derivatives[k]
            end
        end
    end
    all(isfinite, stocks) && minimum(stocks) >= -1e-8 || error("Nonfinite or negative stock from integration")
    for (index, name) in enumerate(STATE_NAMES)
        series[name] = stocks[:, index, :]
    end
    n0 = sum(stocks[1, 1, :]) + c.people_per_car * sum(stocks[1, 3, :]) + sum(stocks[1, 4:5, :])
    v0 = sum(stocks[1, 2:3, :])
    person_proportion(values) = n0 > 0 ? values ./ n0 : zeros(size(values))
    vehicle_proportion(values) = v0 > 0 ? values ./ v0 : zeros(size(values))
    series["patch_people_proportion"] = person_proportion(series["patch_people"])
    series["parked_car_proportion"] = vehicle_proportion(series["parked_cars"])
    series["corridor_car_proportion"] = vehicle_proportion(series["road_cars"])
    series["corridor_people_proportion"] = person_proportion(c.people_per_car .* series["road_cars"])
    series["queue_people_proportion"] = person_proportion(series["queue_people"])
    series["train_people_proportion"] = person_proportion(series["train_people"])
    series["train_capacity_proportion"] = repeat(permutedims(person_proportion(onboard_capacity_people(c))), steps + 1, 1)
    SimulationResult(c, time, series)
end

function simulation_summary(result::SimulationResult)
    s, c = result.series, result.config
    people = vec(sum(s["patch_people"]; dims=2) .+ c.people_per_car .* sum(s["road_cars"]; dims=2) .+
                 sum(s["queue_people"]; dims=2) .+ sum(s["train_people"]; dims=2))
    vehicles = vec(sum(s["parked_cars"]; dims=2) .+ sum(s["road_cars"]; dims=2))
    people_fraction = vec(sum(s["patch_people_proportion"] .+ s["corridor_people_proportion"] .+
                             s["queue_people_proportion"] .+ s["train_people_proportion"]; dims=2))
    vehicle_fraction = vec(sum(s["parked_car_proportion"] .+ s["corridor_car_proportion"]; dims=2))
    dt = diff(result.time_hours)
    integrate(key) = vec(sum(s[key][1:end-1, :] .* dt; dims=1))
    Dict{String,Any}(
        "implementation" => "Julia",
        "julia_version" => string(VERSION),
        "duration_hours" => result.time_hours[end],
        "integration_steps" => length(dt),
        "time_step_seconds" => first(dt) * 3600,
        "initial_total_people" => people[1],
        "initial_total_vehicles" => vehicles[1],
        "initial_patch_people" => collect(c.initial_patch_people),
        "initial_patch_people_proportion_of_total_population" => vec(s["patch_people_proportion"][1, :]),
        "max_people_conservation_error" => maximum(abs.(people .- people[1])),
        "max_vehicle_conservation_error" => maximum(abs.(vehicles .- vehicles[1])),
        "max_people_proportion_sum_error" => maximum(abs.(people_fraction .- (people[1] > 0 ? 1.0 : 0.0))),
        "max_vehicle_proportion_sum_error" => maximum(abs.(vehicle_fraction .- (vehicles[1] > 0 ? 1.0 : 0.0))),
        "occupancy_units" => "Dimensionless proportions of conserved total people or vehicles",
        "minimum_stock" => minimum(minimum(s[key]) for key in STATE_NAMES),
        "minimum_speed_mph_by_direction" => vec(minimum(s["speed_mph"]; dims=1)),
        "maximum_queue_people_by_origin" => vec(maximum(s["queue_people"]; dims=1)),
        "maximum_onboard_people_by_direction" => vec(maximum(s["train_people"]; dims=1)),
        "onboard_capacity_people_by_direction" => onboard_capacity_people(c),
        "car_trips_by_direction" => integrate("car_departures_vehicles_h"),
        "train_boardings_by_direction" => integrate("boarding_people_h"),
        "running_co2_kg_by_origin_patch" => integrate("running_emissions_kg_h"),
        "cold_start_co2_kg_by_origin_patch" => integrate("cold_start_emissions_kg_h"),
        "total_co2_kg_by_origin_patch" => integrate("total_emissions_kg_h"),
        "people_proportion_denominator" => "Conserved initial population including people in patches, road cars, queues, and trains",
        "vehicle_proportion_denominator" => "Conserved initial vehicle fleet including parked and traveling cars",
        "directions" => collect(DIRECTION_LABELS),
        "emission_allocation" => "Entire outgoing road corridor attributed to its origin patch",
    )
end

config_dict(c::Config) = Dict(string(name) => (getfield(c, name) isa Tuple ? collect(getfield(c, name)) : getfield(c, name))
                              for name in fieldnames(Config))

function read_config(path::AbstractString)
    values = TOML.parsefile(path)
    known = Set(string.(fieldnames(Config)))
    unknown = setdiff(Set(keys(values)), known)
    isempty(unknown) || throw(ArgumentError("Unknown configuration fields: $(join(sort!(collect(unknown)), ", "))"))
    parsed = Dict{Symbol,Any}()
    for (key, value) in values
        name = Symbol(key)
        if getfield(Config(), name) isa Tuple
            value isa AbstractVector && length(value) == 2 || throw(ArgumentError("$key must have two values"))
            parsed[name] = Tuple(Float64.(value))
        else
            value isa Real || throw(ArgumentError("$key must be a number"))
            parsed[name] = Float64(value)
        end
    end
    Config(; parsed...)
end

function write_outputs(result::SimulationResult, output_dir::AbstractString)
    mkpath(output_dir)
    parameters_path = joinpath(output_dir, "parameters.toml")
    summary_path = joinpath(output_dir, "summary.toml")
    csv_path = joinpath(output_dir, "timeseries.csv")
    for (path, data) in ((parameters_path, config_dict(result.config)), (summary_path, simulation_summary(result)))
        open(path, "w") do io
            TOML.print(io, data; sorted=true)
        end
    end
    names = sort!(collect(keys(result.series)))
    open(csv_path, "w") do io
        print(io, "time_hours")
        for name in names, origin in ("residential", "commercial")
            print(io, ",", name, "_", origin)
        end
        println(io)
        for row in eachindex(result.time_hours)
            print(io, result.time_hours[row])
            for name in names, origin in 1:2
                print(io, ",", result.series[name][row, origin])
            end
            println(io)
        end
    end
    [parameters_path, summary_path, csv_path]
end

include("plotting.jl")

function main(args = ARGS)
    options = Dict{String,String}("--output" => "outputs")
    no_plots = false
    index = 1
    while index <= length(args)
        argument = args[index]
        if argument in ("--help", "-h")
            println("julia --project=. scripts/run.jl [--config FILE.toml] [--hours 24] [--dt-seconds 10] [--output outputs] [--no-plots]")
            return nothing
        elseif argument == "--no-plots"
            no_plots = true
        elseif argument in ("--config", "--hours", "--dt-seconds", "--output")
            index < length(args) || throw(ArgumentError("Missing value after $argument"))
            index += 1
            options[argument] = args[index]
        else
            throw(ArgumentError("Unknown option: $argument"))
        end
        index += 1
    end
    c = haskey(options, "--config") ? read_config(options["--config"]) : Config()
    haskey(options, "--hours") && (c = override(c; duration_hours=parse(Float64, options["--hours"])))
    haskey(options, "--dt-seconds") && (c = override(c; time_step_seconds=parse(Float64, options["--dt-seconds"])))
    result = simulate(c)
    paths = write_outputs(result, options["--output"])
    no_plots || append!(paths, save_figures(result, options["--output"]))
    diagnostics = simulation_summary(result)
    @printf("Simulated %.1f hours in Julia with %d conservative steps.\n", c.duration_hours, length(result.time_hours) - 1)
    @printf("Conservation error: %.3g people; %.3g vehicles.\n", diagnostics["max_people_conservation_error"], diagnostics["max_vehicle_conservation_error"])
    println("Initial patch populations: residential $(c.initial_patch_people[1]), commercial $(c.initial_patch_people[2]).")
    foreach(println, paths)
    result
end

end # module
