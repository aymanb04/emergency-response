"""Load a scenario folder. Units: metres, m/s, seconds."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Road:
    src: str
    dst: str
    distance: float
    speed: float

    @property
    def key(self):
        return (self.src, self.dst)


@dataclass
class Responder:
    id: str
    location: str
    capabilities: frozenset
    available_at: float


@dataclass
class Incident:
    id: str
    location: str
    priority: str
    deadline: float   # absolute latest arrival time
    capability: str
    timestamp: float  # time the incident becomes known
    duration: float   # time the responder stays busy after arrival


@dataclass
class Report:
    src: str
    dst: str
    weather: str
    source: str
    status: str


@dataclass
class Scenario:
    nodes: dict
    roads: dict
    adjacency: dict
    responders: list
    incidents: list
    reports: list
    road_cpts: dict
    traffic_obs: dict
    traffic_hmm: dict


def read_csv(path):
    with open(path, newline="") as f:
        return [{k: v.strip() for k, v in row.items()} for row in csv.DictReader(f) if any(row.values())]


def load_scenario(folder):
    folder = Path(folder)
    graph = json.loads((folder / "city_graph.json").read_text())
    nodes = {n["id"]: n for n in graph["nodes"]}
    roads = {(e["from"], e["to"]): Road(e["from"], e["to"], e["distance"], e["speed"]) for e in graph["roads"]}
    adjacency = {n: [r for r in roads.values() if r.src == n] for n in nodes}

    responders = [Responder(r["responder_id"], r["start_location"], frozenset(r["capabilities"].split(";")),
                            float(r["time_until_available"]) if r["availability"] == "Busy" else 0.0)
                  for r in read_csv(folder / "responders.csv")]
    incidents = [Incident(r["incident_id"], r["location"], r["priority"], float(r["deadline"]),
                          r["required_capability"], float(r["timestamp"]), float(r["time_required"]))
                 for r in read_csv(folder / "incidents.csv")]
    reports = [Report(r["from"], r["to"], r["weather"], r["source"], r["reported_status"])
               for r in read_csv(folder / "road_reports.csv")]

    traffic_obs = {}
    for r in sorted(read_csv(folder / "observed_traffic.csv"), key=lambda r: int(r["observation_nr"])):
        traffic_obs.setdefault((r["from"], r["to"]), []).append(r["traffic_observation"])

    return Scenario(nodes, roads, adjacency, responders, incidents, reports,
                    json.loads((folder / "road_probabilities.json").read_text()), traffic_obs,
                    json.loads((folder / "traffic_probabilities.json").read_text()))
