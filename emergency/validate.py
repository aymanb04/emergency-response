"""Checks plan.json against the scenario, independently of the planner.

Errors: E1 unknown id, E2 incident assigned twice, E3 missing capability,
E4 path does not start at the responder's position or end at the incident,
E5 consecutive nodes not connected by a road, E6 road believed blocked,
E7 start before the incident is known, E8 start while the responder is still busy.
Warnings: W1 expected arrival after the deadline, W2 incident not handled.
"""
import math


def validate_plan(plan, scenario, model):
    errors, warnings = [], []
    responders = {r.id: r for r in scenario.responders}
    incidents = {i.id: i for i in scenario.incidents}
    position = {r.id: (r.location, r.available_at) for r in scenario.responders}
    seen = set()
    for a in sorted(plan, key=lambda a: a["time"]):
        rid, iid, path, t = a["responder_id"], a["incident_id"], a["path"], a["time"]
        tag = f"{rid}->{iid}"
        if rid not in responders or iid not in incidents:
            errors.append(f"E1 {tag}: unknown responder or incident")
            continue
        inc = incidents[iid]
        if iid in seen:
            errors.append(f"E2 {tag}: incident assigned twice")
        seen.add(iid)
        if inc.capability not in responders[rid].capabilities:
            errors.append(f"E3 {tag}: missing capability {inc.capability}")
        loc, free_at = position[rid]
        if not path or path[0] != loc or path[-1] != inc.location:
            errors.append(f"E4 {tag}: path must go from {loc} to {inc.location}")
        travel = 0.0
        for u, v in zip(path, path[1:]):
            if (u, v) not in scenario.roads:
                errors.append(f"E5 {tag}: no road {u}->{v}")
            elif math.isinf(model.cost[u, v]):
                errors.append(f"E6 {tag}: road {u}->{v} is believed blocked")
            else:
                travel += model.cost[u, v]
        if t < inc.timestamp:
            errors.append(f"E7 {tag}: starts at {t} before incident is known at {inc.timestamp}")
        if t < free_at - 1e-9:
            errors.append(f"E8 {tag}: starts at {t} but responder is busy until {free_at}")
        if t + travel > inc.deadline + 1e-9:
            warnings.append(f"W1 {tag}: expected arrival {t + travel:.1f} s after deadline {inc.deadline:.0f} s")
        position[rid] = (inc.location, t + travel + inc.duration)
    warnings += [f"W2 {i}: not handled" for i in incidents if i not in seen]
    return errors, warnings
