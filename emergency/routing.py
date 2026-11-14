"""Edge costs and A* search.

cost(e) = distance/speed * E[status multiplier | not blocked] * E[traffic multiplier]   (seconds)
A road is removed when P(Blocked) >= BLOCK_THRESHOLD.
Heuristic h(n) = k * euclid(n, goal) / v_max with k = min_e distance(e) / euclid(e).
This is a relaxed problem (straight line at top speed, free roads), so h never overestimates
(admissible) and h(u) - h(v) <= cost(u, v) (consistent): A* graph search returns optimal paths.
"""
import heapq
import math

STATUS_MULT = {"Open": 1.0, "Congested": 1.5}
TRAFFIC_MULT = {"Low": 1.0, "Medium": 1.2, "High": 1.5}   # own assumption, not given
BLOCK_THRESHOLD = 0.5


class CostModel:
    def __init__(self, scenario, status, traffic):
        self.scenario = scenario
        self.p_blocked, self.cost = {}, {}
        for key, road in scenario.roads.items():
            s = status[key]
            self.p_blocked[key] = s["Blocked"]
            if s["Blocked"] >= BLOCK_THRESHOLD:
                self.cost[key] = math.inf
                continue
            status_mult = (s["Open"] * STATUS_MULT["Open"] + s["Congested"] * STATUS_MULT["Congested"]) / (1 - s["Blocked"])
            traffic_mult = sum(p * TRAFFIC_MULT[lvl] for lvl, p in traffic[key].items())
            self.cost[key] = road.distance / road.speed * status_mult * traffic_mult
        self.pos = {n: (d["x"], d["y"]) for n, d in scenario.nodes.items()}
        self.k = min(r.distance / math.dist(self.pos[r.src], self.pos[r.dst]) for r in scenario.roads.values())
        self.v_max = max(r.speed for r in scenario.roads.values())

    def heuristic(self, n, goal):
        return self.k * math.dist(self.pos[n], self.pos[goal]) / self.v_max


def astar(model, start, goal, use_heuristic=True):
    """A* graph search (slides: Graph Search pseudo-code, fringe ordered by f = g + h, closed set).
    use_heuristic=False gives uniform cost search. Returns (path, cost); (None, inf) if unreachable."""
    h = (lambda n: model.heuristic(n, goal)) if use_heuristic else (lambda n: 0.0)
    frontier = [(h(start), 0.0, start, [start])]
    closed = set()
    while frontier:
        _, g, node, path = heapq.heappop(frontier)
        if node == goal:
            return path, g
        if node in closed:
            continue
        closed.add(node)
        for road in model.scenario.adjacency[node]:
            c = model.cost[road.key]
            if c < math.inf:
                heapq.heappush(frontier, (g + c + h(road.dst), g + c, road.dst, path + [road.dst]))
    return None, math.inf


class Router:
    """Caches A* results (costs do not change during a run)."""

    def __init__(self, model):
        self.model, self.cache = model, {}

    def route(self, start, goal):
        if (start, goal) not in self.cache:
            self.cache[start, goal] = astar(self.model, start, goal)
        return self.cache[start, goal]
