"""Online planner: it only sees incidents whose timestamp has passed.

Decision moments: every incident timestamp and every time a responder becomes free.
At each moment the CSP is solved for all known, unserved incidents. Only assignments
whose responder is free now are committed; the others are re-planned at the next moment,
so a later critical incident can still claim that responder. A dispatched responder is
never recalled and stays at the incident location afterwards.
"""
from dataclasses import dataclass

from .allocation import allocate


@dataclass
class Assignment:
    responder_id: str
    incident_id: str
    path: list
    start: float
    arrival: float
    deadline: float
    timestamp: float


def simulate(scenario, router):
    incidents = sorted(scenario.incidents, key=lambda i: i.timestamp)
    state = {r.id: (r.location, r.available_at, r.capabilities) for r in scenario.responders}
    pending, done, k, now = {}, [], 0, 0.0
    while True:
        while k < len(incidents) and incidents[k].timestamp <= now:
            pending[incidents[k].id] = incidents[k]
            k += 1
        if pending:
            for iid, opt in allocate(now, list(pending.values()), state, router).items():
                if opt is None or opt.start > now:
                    continue
                inc = pending.pop(iid)
                done.append(Assignment(opt.responder_id, iid, opt.path, opt.start, opt.arrival,
                                       inc.deadline, inc.timestamp))
                state[opt.responder_id] = (inc.location, opt.arrival + inc.duration, state[opt.responder_id][2])
        future = [i.timestamp for i in incidents[k:]]
        if pending:
            future += [free for _, free, _ in state.values() if free > now]
        if not future:
            return done, sorted(pending)
        now = min(future)
