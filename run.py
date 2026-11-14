"""Usage: python run.py scenarios/Scenario1 [output_folder]

Writes plan.json and statistics.txt (default folder: output/<scenario>). Times in seconds.
"""
import json
import sys
from pathlib import Path

from emergency.bayes import road_status_beliefs
from emergency.data import load_scenario
from emergency.hmm import traffic_beliefs
from emergency.montecarlo import deadline_rate
from emergency.routing import CostModel, Router
from emergency.simulator import simulate
from emergency.validate import validate_plan


def main(scenario_dir, out_dir=None):
    scenario = load_scenario(scenario_dir)
    status, traffic = road_status_beliefs(scenario), traffic_beliefs(scenario)
    model = CostModel(scenario, status, traffic)
    assignments, unhandled = simulate(scenario, Router(model))

    plan = [{"responder_id": a.responder_id, "incident_id": a.incident_id, "path": a.path, "time": a.start}
            for a in assignments]
    errors, warnings = validate_plan(plan, scenario, model)
    n = len(scenario.incidents)
    met = sum(a.arrival <= a.deadline for a in assignments)
    avg = sum(a.arrival - a.timestamp for a in assignments) / len(assignments) if assignments else 0.0
    stats = "\n".join([
        "System statistics:",
        f" * {len(assignments)} incidents handled (of {n}); unhandled: {', '.join(unhandled) or 'none'}",
        f" * {len({a.responder_id for a in assignments})} responders used",
        f" * Average response time: {avg:.1f} s  (expected arrival - incident timestamp, handled incidents)",
        f" * Deadlines met: {100 * met / n:.1f}%  (expected arrival <= deadline, over ALL incidents)",
        f" * Deadlines met in {2000} sampled worlds: {deadline_rate(plan, scenario, status, traffic):.1f}%",
        f" * Plan validation: {len(errors)} errors, {len(warnings)} warnings",
        *[f"   {m}" for m in errors + warnings],
    ]) + "\n"

    out = Path(out_dir or Path("output") / Path(scenario_dir).name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    (out / "statistics.txt").write_text(stats)
    print(stats)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
