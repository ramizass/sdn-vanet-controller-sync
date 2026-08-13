# utils/run_all_plots.py
#
# Master runner: executes all visualization scripts in sequence.
# Run from the project root:
#
#   python3 -m utils.run_all_plots
#   # OR
#   python3 utils/run_all_plots.py
#
# Each script saves its output(s) to results/. Scripts are run in dependency
# order: compare.py (produces summary_results.csv) must come first.
#
# convergence.py will auto-train DQN/DDQN (1 seed) if training logs are
# missing — this adds ~5-10 min to the run.

import os, sys, subprocess, time

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

# ─── Script execution order ───────────────────────────────────────────────────
# convergence.py is last: it may need to train and is optional.
SCRIPTS = [
    ("compare.py",                  "Cost + failure rate bar charts"),
    ("cost_breakdown.py",           "Sync vs failure cost decomposition"),
    ("cost_reduction.py",           "% cost reduction vs Static baseline"),
    ("avg_interval.py",             "Avg sync interval per method/scenario"),
    ("action_distribution.py",      "DQN vs DDQN action distribution (aggregate)"),
    ("scalability.py",              "Cost + failure rate vs vehicle density"),
    ("convergence.py",              "DQN vs DDQN training convergence curves"),
    ("calibration_plot.py",         "Calibrated cost-vs-tau curves + mu_mig fit (Bab 4 Sec. 4.1)"),
    ("lambda_sensitivity_final.py", "CR-DDQN RISK_LAMBDA=0.7/1.0/2.0 sensitivity (Bab 4 Sec. 4.10)"),
]


def run_script(script_name: str, description: str) -> bool:
    path = os.path.join(BASE_DIR, script_name)
    if not os.path.exists(path):
        print(f"  [SKIP] {script_name} not found")
        return False

    print(f"\n{'='*58}")
    print(f"  {script_name}  —  {description}")
    print(f"{'='*58}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, path],
        cwd=PROJECT_DIR,
    )
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"  OK  ({elapsed:.1f}s)")
        return True
    else:
        print(f"  FAILED (exit code {result.returncode})")
        return False


if __name__ == "__main__":
    print("SDN-VANET Visualization Runner")
    print(f"Project dir : {PROJECT_DIR}")
    print(f"Results dir : {os.path.join(PROJECT_DIR, 'results')}")

    ok, fail = 0, 0
    for script, desc in SCRIPTS:
        success = run_script(script, desc)
        if success:
            ok += 1
        else:
            fail += 1

    print(f"\n{'='*58}")
    print(f"  Done: {ok} succeeded, {fail} failed")
    print(f"  Outputs in: {os.path.join(PROJECT_DIR, 'results')}/")
    print(f"{'='*58}")