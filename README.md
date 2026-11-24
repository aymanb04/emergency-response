# Emergency response planner (AI Practicum, assignment 1)

Requires Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py scenarios/Scenario1      # writes output/Scenario1/plan.json and statistics.txt
python -m pytest -q                    # tests
```

All times are in seconds, distances in metres, speeds in m/s.

| File | Concept |
|---|---|
| `emergency/bayes.py` | Bayesian network: road status from weather and reports (inference by enumeration) |
| `emergency/hmm.py` | HMM: traffic level per road (forward algorithm + one prediction step) |
| `emergency/routing.py` | A* with an admissible, consistent heuristic |
| `emergency/allocation.py` | CSP / optimisation with OR-Tools CP-SAT: which responder goes where |
| `emergency/simulator.py` | Online loop: incidents only become known at their timestamp |
| `emergency/validate.py` | Checks of the plan |
| `emergency/montecarlo.py` | Deadline rate when the uncertain roads are sampled instead of averaged |
