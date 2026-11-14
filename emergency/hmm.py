"""Hidden Markov Model for the traffic level of each directed road (slides: HMMs, forward algorithm).

X_t, E_t in {Low, Medium, High}. Belief B(X_1) starts from the initial distribution.
    observe:      B(x)  = 1/Z * P(e | x) B'(x)
    elapse time:  B'(x) = sum_x' P(x | x') B(x')
After the last historical observation we elapse time once more: that is our belief at time 0.
Roads without observations keep the initial distribution.
"""

LEVELS = ("Low", "Medium", "High")


def elapse_time(hmm, belief):
    return {x: sum(hmm["transition"][xp][x] * belief[xp] for xp in LEVELS) for x in LEVELS}


def observe(hmm, belief, e):
    b = {x: hmm["emission"][x][e] * belief[x] for x in LEVELS}
    z = sum(b.values())
    return {x: p / z for x, p in b.items()}


def forward(hmm, observations):
    """B(X_T) = P(X_T | e_1..e_T)."""
    belief = observe(hmm, dict(hmm["initial"]), observations[0])
    for e in observations[1:]:
        belief = observe(hmm, elapse_time(hmm, belief), e)
    return belief


def traffic_beliefs(scenario):
    hmm = scenario.traffic_hmm
    return {key: elapse_time(hmm, forward(hmm, scenario.traffic_obs[key])) if key in scenario.traffic_obs
            else dict(hmm["initial"])
            for key in scenario.roads}
