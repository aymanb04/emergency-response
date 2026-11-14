"""Monte Carlo check of a plan (prior sampling, slides BN part 2): the planner uses expected
travel times; here we sample true road states (Blocked included) and traffic levels from the same beliefs and execute
the plan. On a blocked road the responder re-routes with full knowledge of the sampled world.
Returns the percentage of all incidents reached before their deadline.
"""
import math
import random

from .routing import STATUS_MULT, TRAFFIC_MULT, astar


class _World:  # minimal cost model for astar with sampled costs
    def __init__(self, scenario, cost):
        self.scenario, self.cost = scenario, cost


def deadline_rate(plan, scenario, status, traffic, runs=2000, seed=0):
    rng = random.Random(seed)
    incidents = {i.id: i for i in scenario.incidents}
    met = 0
    for _ in range(runs):
        cost = {}
        for key, road in scenario.roads.items():
            s = rng.choices(list(status[key]), weights=list(status[key].values()))[0]
            lvl = rng.choices(list(traffic[key]), weights=list(traffic[key].values()))[0]
            cost[key] = math.inf if s == "Blocked" else road.distance / road.speed * STATUS_MULT[s] * TRAFFIC_MULT[lvl]
        world = _World(scenario, cost)
        free = {r.id: r.available_at for r in scenario.responders}
        for a in sorted(plan, key=lambda a: a["time"]):
            inc = incidents[a["incident_id"]]
            t, travel, path = max(a["time"], free[a["responder_id"]]), 0.0, a["path"]
            for u, v in zip(path, path[1:]):
                if math.isinf(cost[u, v]):
                    travel += astar(world, u, path[-1], use_heuristic=False)[1]
                    break
                travel += cost[u, v]
            free[a["responder_id"]] = t + travel + inc.duration
            met += t + travel <= inc.deadline
    return 100.0 * met / (runs * len(scenario.incidents))
