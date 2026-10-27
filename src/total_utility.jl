"""Income-group utility totals and matching road-emission diagnostics."""

const UTILITY_PERIOD_IDS = ("nonrush", "rush", "uniform", "rush_weighted")

struct TotalUtilityAnalysis
    time_hours::Vector{Float64}
    config::IncomeConfig
    series::Dict{String,Vector{Float64}}
    periods::Dict{String,Dict{String,Any}}
end

"""Aggregate intended-trip utility separately for low- and high-income groups.

For origin i and group g, expected systematic utility is Pcar*Ucar+Ptrain*Utrain.
Multiply it by the group's assumed share of baseline intended person-trip demand,
then sum over origins. Rates have units utility index × intended trips/hour;
integrals have units utility index × intended trips. These are hypothetical
diagnostics, not observed cohort flows, logsum utilities, or cardinal welfare.
Road CO₂ remains the same baseline system total for both group comparisons.
"""
function total_utility_analysis(analysis::IncomeAnalysis)
    time, c = analysis.time_hours, analysis.config
    weights = _time_integration_weights(time, c)
    transport = analysis.transport
    time == transport.time_hours || throw(ArgumentError(
        "Utility and emission diagnostics must use the same recorded time grid"))
    n = length(time)
    for key in ("gamma_car", "gamma_train", "patch_people", "total_emissions_kg_h",
                "running_emissions_kg_h", "cold_start_emissions_kg_h")
        data = transport.series[key]
        size(data) == (n, 2) && all(isfinite, data) && all(>=(0), data) || throw(ArgumentError(
            "$key must contain finite nonnegative values with dimensions (time, 2)"))
    end
    for key in ("utility_car", "utility_train", "car_probability", "train_probability")
        data = analysis.series[key]
        size(data) == (n, 2, 2) && all(isfinite, data) || throw(ArgumentError(
            "$key must contain finite values with dimensions (time, 2, 2)"))
    end
    car_p, train_p = analysis.series["car_probability"], analysis.series["train_probability"]
    all(x -> 0 <= x <= 1, car_p) && all(x -> 0 <= x <= 1, train_p) &&
        all(x -> isapprox(x, 1; atol=1e-12, rtol=0), car_p + train_p) || throw(ArgumentError(
            "Car and train probabilities must lie in [0,1] and sum to one"))

    s = transport.series
    demand = (s["gamma_car"] + s["gamma_train"]) .* s["patch_people"]
    series = Dict{String,Vector{Float64}}(
        "emissions_rate_kg_h" => vec(sum(s["total_emissions_kg_h"]; dims=2)),
        "running_emissions_rate_kg_h" => vec(sum(s["running_emissions_kg_h"]; dims=2)),
        "cold_start_emissions_rate_kg_h" => vec(sum(s["cold_start_emissions_kg_h"]; dims=2)),
    )
    for group in 1:2
        expected = car_p[:, :, group] .* analysis.series["utility_car"][:, :, group] +
                   train_p[:, :, group] .* analysis.series["utility_train"][:, :, group]
        group_demand = c.income_group_shares[group] .* demand
        series["intended_demand_$(INCOME_IDS[group])_people_h"] = vec(sum(group_demand; dims=2))
        series["utility_rate_$(INCOME_IDS[group])"] = vec(sum(group_demand .* expected; dims=2))
    end
    all(data -> all(isfinite, data), values(series)) || throw(ArgumentError(
        "Total utility and emission diagnostics must remain finite"))

    duration = last(time) - first(time)
    rush, nonrush = weights.rush_coefficients, weights.nonrush_coefficients
    weighted = c.rush_hour_weight .* rush + c.nonrush_hour_weight .* nonrush
    definitions = (("nonrush", nonrush, weights.nonrush_hours, weights.nonrush_hours, false),
                   ("rush", rush, weights.rush_hours, weights.rush_hours, false),
                   ("uniform", rush + nonrush, duration, duration, false),
                   ("rush_weighted", weighted, duration, weights.weighted_hours, true))
    periods = Dict{String,Dict{String,Any}}()
    for (id, coefficients, hours, normalization, isweighted) in definitions
        available = normalization > 0
        period = Dict{String,Any}(
            "available" => available, "duration_hours" => hours,
            "normalization_hours" => normalization, "is_weighted_score" => isweighted,
        )
        for group in INCOME_IDS
            total = sum(coefficients .* series["utility_rate_$group"])
            isfinite(total) || throw(ArgumentError("Integrated utility must remain finite"))
            period["utility_total_$group"] = total
            available && (period["mean_utility_rate_$group"] = total / normalization)
        end
        emissions = sum(coefficients .* series["emissions_rate_kg_h"])
        isfinite(emissions) || throw(ArgumentError("Integrated emissions must remain finite"))
        available && (period["mean_emissions_kg_h"] = emissions / normalization)
        # Importance weighting defines a score, not additional physical CO₂.
        isweighted || (period["physical_emissions_kg"] = emissions)
        periods[id] = period
    end
    TotalUtilityAnalysis(copy(time), c, series, periods)
end

function total_utility_summary(analysis::TotalUtilityAnalysis)
    c = analysis.config
    Dict{String,Any}(
        "analysis" => "Expected intended-trip utility by income group on fixed baseline traffic",
        "changes_transport_flows" => false,
        "income_group_shares" => collect(c.income_group_shares),
