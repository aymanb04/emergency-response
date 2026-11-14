"""Bayesian network per directed road:  Weather -> Status -> {Citizen, Police, Sensor} reports.

Inference by enumeration (slides BN part 2): query Q = Status, evidence E = weather (if known)
and the reports, hidden H = weather (if unknown):
    P(S | e) = 1/Z * sum_w P(w) P(S | w) prod_i P(r_i | S)
The sum runs over the observed weather only, or over all weather values when it is unknown.
"""
from collections import defaultdict

STATUSES = ("Open", "Congested", "Blocked")
SOURCE_TABLE = {"Citizen": "citizen_report", "Police": "police_report", "Sensor": "sensor_report"}


def posterior_status(cpts, weather, reports):
    """weather: observed value or None; reports: list of (source, reported_status)."""
    weathers = [weather] if weather else list(cpts["weather_prior"])
    joint = {}
    for s in STATUSES:
        p = sum(cpts["weather_prior"][w] * cpts["road_status_given_weather"][w][s] for w in weathers)
        for source, reported in reports:
            p *= cpts[SOURCE_TABLE[source]][s][reported]
        joint[s] = p
    z = sum(joint.values())
    return {s: p / z for s, p in joint.items()}


def road_status_beliefs(scenario):
    reports, weather = defaultdict(list), {}
    for rep in scenario.reports:
        reports[(rep.src, rep.dst)].append((rep.source, rep.status))
        weather[(rep.src, rep.dst)] = rep.weather
    return {key: posterior_status(scenario.road_cpts, weather.get(key), reports[key]) for key in scenario.roads}
