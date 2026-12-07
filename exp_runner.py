"""[exp 2026-12] Run the revision training jobs in parallel (one CPU thread per job).

usage:
  python3 exp_runner.py --list                 # show every job and whether it is done
  python3 exp_runner.py --batch A              # run batch A (P0, 23 jobs)
  python3 exp_runner.py --batch A B --jobs 5   # several batches, 5 jobs at a time
  python3 exp_runner.py --batch all

Batches
  A  (P0) ablation + extra seeds + scalar-lambda control
       ddqn_per s0-4, ddqn_2h (lambda 1) s0-4, ddqn with lambda 1.5 s0-4,
       seeds 3-4 for dqn, ddqn, crddqn lambda 1, crddqn lambda 1.5
  B  (P0) failure-model sensitivity: FAIL_MODEL in {convex, concave}
       x {ddqn, crddqn lambda 1} x seeds 0-2
  C  (P1) lambda sweep: crddqn lambda 0.5 and 2.0, seeds 0-4
  T  extra SUMO evaluation traces, seeds 10-29 for the 9 scenarios (needs SUMO);
     raises the number of paired runs per scenario from 10 to 30

Before batch T, check that this machine's SUMO reproduces the v3 traces:
  python3 exp_runner.py --verify-sumo

A job is skipped when results/v3_train_<tag>_seed<seed>.json already exists,
so the runner can be stopped (Ctrl+C) and started again at any time.
Each job writes its log to logs/<tag>_seed<seed>.log.
"""
import argparse, os, subprocess, sys, time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))


def tag_of(variant, lam, fm):
    dual = variant in ("crddqn", "ddqn_2h")
    tag = f"{variant}_l{lam:g}" if (dual or lam != 1.0) else variant
    return tag if fm == "linear" else f"{tag}__fm-{fm}"


def job(script, variant, seed, lam=1.0, fm="linear"):
    return dict(script=script, variant=variant, seed=seed, lam=lam, fm=fm, tag=tag_of(variant, lam, fm))


def batches():
    A = []
    for s in range(5):
        A += [job("train_exp.py", "ddqn_per", s), job("train_exp.py", "ddqn_2h", s),
              job("train_exp.py", "ddqn", s, 1.5)]
    for s in (3, 4):   # extra seeds for the v3 agents, with the unchanged v3 script
        A += [job("train_v3.py", "dqn", s), job("train_v3.py", "ddqn", s),
              job("train_v3.py", "crddqn", s, 1.0), job("train_v3.py", "crddqn", s, 1.5)]
    B = [job("train_exp.py", v, s, 1.0, fm)
         for fm in ("convex", "concave") for v in ("ddqn", "crddqn") for s in range(3)]
    C = [job("train_exp.py", "crddqn", s, lam) for lam in (0.5, 2.0) for s in range(5)]
    T = [dict(script="run_v3.py", scenario=sc, seed=s, fm="linear", tag=f"trace_{sc}")
         for s in range(10, 30) for sc in SCENARIOS]
    return {"A": A, "B": B, "C": C, "T": T}


SCENARIOS = ["50_low", "50_high", "100_low", "100_high", "150_low", "150_high", "D1", "D2", "D3"]


def done(j):
    if j["script"] == "run_v3.py":
        return os.path.exists(os.path.join(HERE, "results", f"trace_{j['scenario']}_{j['seed']}.csv"))
    return os.path.exists(os.path.join(HERE, "results", f"v3_train_{j['tag']}_seed{j['seed']}.json"))


def command(j):
    if j["script"] == "run_v3.py":   # a static tau=5 run logs the policy-independent trace
        return [sys.executable, "run_v3.py", HERE, "static5", j["scenario"], str(j["seed"]),
                f"trace_{j['scenario']}_{j['seed']}"]
    cmd = [sys.executable, j["script"], j["variant"], str(j["seed"])]
    if j["variant"] == "crddqn" or j["lam"] != 1.0 or j["script"] == "train_exp.py":
        cmd.append(f"{j['lam']:g}")
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", nargs="+", default=["A"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify-sumo", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results", "collisions"), exist_ok=True)
    if a.verify_sumo:
        return verify_sumo()
    B = batches()
    names = list(B) if "all" in a.batch else a.batch
    todo = [j for n in names for j in B[n]]

    if a.list:
        for n in B:
            print(f"--- batch {n}")
            for j in B[n]:
                print(f"  [{'x' if done(j) else ' '}] {j['tag']:28} seed {j['seed']}  ({j['script']})")
        return

    pending = [j for j in todo if not done(j)]
    print(f"{len(todo)} jobs in batch {' '.join(names)}, {len(todo) - len(pending)} already done, "
          f"{len(pending)} to run with {a.jobs} in parallel", flush=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    running, finished, failed, t0, durations = [], 0, [], time.time(), []
    try:
        while pending or running:
            while pending and len(running) < a.jobs:
                j = pending.pop(0)
                env = dict(os.environ, FAIL_MODEL=j["fm"], OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                log = open(os.path.join(HERE, "logs", f"{j['tag']}_seed{j['seed']}.log"), "w")
                p = subprocess.Popen(command(j), cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
                running.append((p, j, time.time(), log))
                print(f"{datetime.now():%H:%M} start {j['tag']} seed {j['seed']}", flush=True)
            time.sleep(15)
            for item in list(running):
                p, j, ts, log = item
                if p.poll() is None:
                    continue
                running.remove(item); log.close()
                mins = (time.time() - ts) / 60
                if p.returncode == 0 and done(j):
                    finished += 1; durations.append(mins)
                    status = "done"
                else:
                    failed.append(j); status = f"FAILED (exit {p.returncode}, see logs/{j['tag']}_seed{j['seed']}.log)"
                left = len(pending) + len(running)
                eta = ""
                if durations and left:
                    rounds = -(-left // a.jobs)
                    eta = f", ETA ~{datetime.now() + timedelta(minutes=rounds * sum(durations) / len(durations)):%a %H:%M}"
                print(f"{datetime.now():%H:%M} {status}: {j['tag']} seed {j['seed']} in {mins:.0f} min "
                      f"({finished} done, {left} left{eta})", flush=True)
    except KeyboardInterrupt:
        print("\nstopping: killing running jobs (finished jobs are kept; rerun to resume)")
        for p, j, _, log in running:
            p.terminate(); log.close()
        return
    print(f"\nall done in {(time.time() - t0) / 3600:.1f} h: {finished} ok, {len(failed)} failed")
    for j in failed:
        print(f"  FAILED {j['tag']} seed {j['seed']}")


def verify_sumo():
    """Re-create two v3 traces with this machine's SUMO and compare them with the stored ones."""
    import csv
    ok = True
    for sc, s in (("50_low", 0), ("D1", 3)):
        label = f"verify_{sc}_{s}"
        r = subprocess.run([sys.executable, "run_v3.py", HERE, "static5", sc, str(s), label], cwd=HERE,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:]); print(f"FAILED to run SUMO for {sc} seed {s}"); return
        cols = ("vehicles", "avg_speed", "n_mig", "pred")
        new = [tuple(row[c] for c in cols) for row in csv.DictReader(open(os.path.join(HERE, "results", f"{label}.csv")))]
        old = [tuple(row[c] for c in cols) for row in csv.DictReader(open(os.path.join(HERE, "results", f"trace_{sc}_{s}.csv")))]
        same = sum(a == b for a, b in zip(new, old))
        print(f"{sc} seed {s}: {same}/{len(old)} steps identical")
        ok &= same == len(old) == len(new)
    print("SUMO reproduces the v3 traces: OK" if ok else "MISMATCH: do not mix new traces with the v3 traces; tell Claude")


if __name__ == "__main__":
    main()
