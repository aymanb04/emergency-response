"""Responder allocation as a CSP, solved with the general-purpose solver from the slides
(OR-Tools cp_model), modelled like the N-Queens example with Boolean variables.

Variables : x[i, r] in {0, 1}  -> responder r is sent to incident i
Domain    : x[i, r] only exists if r has the required capability and a route exists
Constraints
    sum_r x[i, r] <= 1   every incident gets at most one responder
    sum_i x[i, r] <= 1   a responder gets at most one new job per decision moment
Objective (minimise), lexicographic through the weights:
    unassigned incident     UNASSIGNED * w_p
    arrival after deadline  MISS * w_p
    response time           w_p * (arrival - timestamp), in 0.1 s
"""
from dataclasses import dataclass

from ortools.sat.python import cp_model

PRIORITY_WEIGHT = {"Critical": 8, "High": 4, "Medium": 2, "Low": 1}
MISS = 10**6
UNASSIGNED = 10**9


@dataclass
class Option:
    responder_id: str
    start: float
    arrival: float
    path: list
    cost: int


def option_cost(incident, arrival):
    w = PRIORITY_WEIGHT[incident.priority]
    late = arrival > incident.deadline + 1e-9
    return w * round(10 * (arrival - incident.timestamp)) + w * MISS * late


def build_options(now, incidents, responders, router):
    """responders: id -> (location, free_at, capabilities)."""
    options = {}
    for inc in incidents:
        options[inc.id] = []
        for rid, (loc, free_at, caps) in responders.items():
            if inc.capability not in caps:
                continue
            path, travel = router.route(loc, inc.location)
            if path is None:
                continue
            start = max(now, free_at)
            options[inc.id].append(Option(rid, start, start + travel, path, option_cost(inc, start + travel)))
    return options


def allocate(now, incidents, responders, router):
    """Return {incident_id: Option or None}."""
    options = build_options(now, incidents, responders, router)
    model = cp_model.CpModel()
    x = {(i, o.responder_id): model.NewBoolVar(f"x_{i}_{o.responder_id}") for i in options for o in options[i]}
    for i in options:
        model.Add(sum(x[i, o.responder_id] for o in options[i]) <= 1)
    for rid in responders:
        model.Add(sum(v for (i, r), v in x.items() if r == rid) <= 1)

    objective = []
    for inc in incidents:
        assigned = sum(x[inc.id, o.responder_id] for o in options[inc.id])
        objective.append(UNASSIGNED * PRIORITY_WEIGHT[inc.priority] * (1 - assigned))
        objective += [o.cost * x[inc.id, o.responder_id] for o in options[inc.id]]
    model.Minimize(sum(objective))

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1  # deterministic: same plan on every run
    status = solver.Solve(model)
    if status != cp_model.OPTIMAL:
        raise RuntimeError(f"CP-SAT did not find an optimal allocation (status {solver.StatusName(status)})")
    return {i: next((o for o in options[i] if solver.Value(x[i, o.responder_id])), None) for i in options}
