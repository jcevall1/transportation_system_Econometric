module TwoPatchTransport

using Printf
using TOML

export Config, SimulationResult, simulate, rates, override, initial_state,
       simulation_summary, read_config, write_outputs, save_figures, main,
       IncomeConfig, IncomeAnalysis, analyze_income_groups, read_income_config,
       value_of_time_dollars_h, money_disutility_per_dollar, income_summary,
       write_income_outputs, save_income_figures, time_weighted_utilities,
       TotalUtilityAnalysis, total_utility_analysis, total_utility_summary,
       write_total_utility_outputs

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
