"""Run with: python -m pytest -q"""
import copy
import itertools
import random

import pytest

from emergency.allocation import PRIORITY_WEIGHT, UNASSIGNED, allocate, build_options
from emergency.bayes import posterior_status, road_status_beliefs
from emergency.data import Incident, load_scenario
from emergency.hmm import LEVELS, forward, traffic_beliefs
from emergency.routing import CostModel, Router, astar
from emergency.simulator import simulate
from emergency.validate import validate_plan

SCENARIOS = [f"scenarios/Scenario{i}" for i in (1, 2, 3)]


def setup(path):
    sc = load_scenario(path)
    model = CostModel(sc, road_status_beliefs(sc), traffic_beliefs(sc))
    return sc, model, Router(model)


def plan_of(assignments):
    return [{"responder_id": a.responder_id, "incident_id": a.incident_id, "path": list(a.path), "time": a.start}
            for a in assignments]


def test_bayes_matches_hand_computation():
    cpts = load_scenario(SCENARIOS[0]).road_cpts
    post = posterior_status(cpts, "Rain", [("Citizen", "Blocked"), ("Police", "Blocked"), ("Sensor", "Congested")])
    un = {"Open": .60 * .10 * .02 * .10, "Congested": .30 * .20 * .08 * .80, "Blocked": .10 * .70 * .90 * .07}
    for s, v in un.items():
        assert post[s] == pytest.approx(v / sum(un.values()))


@pytest.mark.parametrize("seed", range(10))
def test_forward_matches_enumeration(seed):
    hmm = load_scenario(SCENARIOS[0]).traffic_hmm
    rng = random.Random(seed)
    obs = [rng.choice(LEVELS) for _ in range(rng.randint(1, 6))]
    joint = dict.fromkeys(LEVELS, 0.0)
    for seq in itertools.product(LEVELS, repeat=len(obs)):
        p = hmm["initial"][seq[0]] * hmm["emission"][seq[0]][obs[0]]
        for t in range(1, len(obs)):
            p *= hmm["transition"][seq[t - 1]][seq[t]] * hmm["emission"][seq[t]][obs[t]]
        joint[seq[-1]] += p
    f = forward(hmm, obs)
    for x in LEVELS:
        assert f[x] == pytest.approx(joint[x] / sum(joint.values()))


@pytest.mark.parametrize("path", SCENARIOS)
def test_astar_optimal_and_heuristic_consistent(path):
    sc, model, _ = setup(path)
    for a, b in itertools.product(sc.nodes, repeat=2):
        assert astar(model, a, b)[1] == pytest.approx(astar(model, a, b, use_heuristic=False)[1])
        for (u, v), c in model.cost.items():
            assert model.heuristic(u, b) <= c + model.heuristic(v, b) + 1e-9


@pytest.mark.parametrize("seed", range(10))
def test_csp_matches_brute_force(seed):
    sc, model, router = setup(SCENARIOS[1])
    rng = random.Random(seed)
    nodes, caps = list(sc.nodes), sorted({c for r in sc.responders for c in r.capabilities})
    incs = [Incident(f"X{k}", rng.choice(nodes), rng.choice(list(PRIORITY_WEIGHT)), rng.uniform(5, 60),
                     rng.choice(caps), 0.0, 10.0) for k in range(rng.randint(2, 5))]
    state = {r.id: (rng.choice(nodes), rng.choice([0.0, 20.0]), r.capabilities) for r in sc.responders}

    def cost(assign):
        return sum(o.cost if o else UNASSIGNED * PRIORITY_WEIGHT[i.priority] for i, o in zip(incs, assign))

    options = build_options(0.0, incs, state, router)
    best = min(cost(c) for c in itertools.product(*([None] + options[i.id] for i in incs))
               if len({o.responder_id for o in c if o}) == sum(1 for o in c if o))
    result = allocate(0.0, incs, state, router)
    assert cost([result[i.id] for i in incs]) == best


@pytest.mark.parametrize("path", SCENARIOS)
def test_plan_valid_and_complete(path):
    sc, model, router = setup(path)
    assignments, unhandled = simulate(sc, router)
    assert validate_plan(plan_of(assignments), sc, model)[0] == []
    assert len(assignments) + len(unhandled) == len(sc.incidents)


def test_future_incident_does_not_change_past_decisions():
    sc, model, router = setup(SCENARIOS[1])
    before = simulate(sc, router)[0]
    sc.incidents.append(Incident("NEW", "N1", "Critical", 500, "Medical emergency", 45.0, 10))
    after = simulate(sc, router)[0]
    early = lambda A: sorted((a.responder_id, a.incident_id, a.start) for a in A if a.start < 45)
    assert early(before) == early(after)


MUTATIONS = {
    "E1": lambda p: p[0].update(responder_id="R99"),
    "E2": lambda p: p.append(dict(p[0], time=10_000)),
    "E3": lambda p: p[0].update(incident_id="I3"),
    "E4": lambda p: p[0]["path"].pop(),
    "E5": lambda p: p[0].update(path=[p[0]["path"][0], "N3", p[0]["path"][-1]]),
    "E6": lambda p: p[0].update(path=["N1", "N2"]),
    "E7": lambda p: [a.update(time=0.0) for a in p if a["incident_id"] == "I5"],
    "E8": lambda p: [a.update(time=0.0) for a in p if a["responder_id"] == "R4"],
}


@pytest.mark.parametrize("code", MUTATIONS)
def test_validator_catches_injected_error(code):
    sc, model, router = setup(SCENARIOS[0])
    plan = plan_of(simulate(sc, router)[0])
    assert plan[0]["responder_id"] == "R1" and plan[0]["incident_id"] == "I2"  # mutations assume this
    MUTATIONS[code](plan)
    assert any(e.startswith(code) for e in validate_plan(plan, sc, model)[0])
