"""[v3 2026-11-11] SUMO evaluation loop with staleness-aware, event-based
inter-controller synchronisation (see the v3 block at the bottom of config.py).

Per step t:
  1. SUMO advances one step; the scenario schedule sets the target density
     and the speed range (dynamic scenarios D1-D3);
  2. vehicle positions are pushed to the (Mininet-WiFi) stations; a
     migration is a change of the serving AP's controller (unchanged rule
     from the thesis, incl. MIGRATION_COOLDOWN);
  3. every migration fails with probability min(1, P0 + KAPPA * age_t),
     age_t = t - t_last_sync (common random numbers via FAIL_RNG);
  4. the predictor counts vehicles whose dead-reckoned position within
     PRED_HORIZON s leaves the range of their current AP and whose first
     in-range AP (Mininet-WiFi association order) belongs to the other
     controller;
  5. the policy observes s_t and returns tau_t; a synchronisation is
     executed iff age_t >= tau_t (cost ALPHA).
"""
import math
import json
import traci
import numpy as np

from simulation.traci_manager import (
    update_positions, set_vehicle_speeds, maintain_vehicle_density,
    mean_speed, MOB_RNG, _speed_assigned,
)
from metrics.cost import FAIL_RNG
from env.sdn_env import SDNVANETEnv
from config import *

SPEED_LOW = SPEED_CONFIG['low']
SPEED_HIGH = SPEED_CONFIG['high']
PHASE_LEN = 125


def make_schedule(name):
    """Return f(step) -> (target_density, (vmin, vmax))."""
    if name.startswith('D1'):           # density ramp 50 -> 150 -> 50, high speed
        return lambda t: ((150 if 150 <= t < 350 else 50), SPEED_HIGH)
    if name.startswith('D2'):           # n = 100, speed alternates low/high
        return lambda t: (100, SPEED_LOW if (t // PHASE_LEN) % 2 == 0 else SPEED_HIGH)
    if name.startswith('D3'):           # free flow (50, high) <-> congested (150, low)
        return lambda t: ((50, SPEED_HIGH) if (t // PHASE_LEN) % 2 == 0 else (150, SPEED_LOW))
    n, sp = name.split('_')             # stationary, e.g. '100_high'
    return lambda t: (int(n), SPEED_CONFIG[sp])


class Policy:
    """Uniform interface: act(raw_state, norm_state) -> tau."""
    def __init__(self, kind, tau=5, net=None, lam=1.0, xgb=None, a_min=2, tau_max=15):
        self.kind, self.tau, self.net, self.lam, self.xgb = kind, tau, net, lam, xgb
        self.a_min, self.tau_max = a_min, tau_max

    def act(self, raw, norm):
        if self.kind == 'static':
            return self.tau
        if self.kind == 'rule':                       # predictive threshold rule
            return self.a_min if raw[4] >= 1 else self.tau_max
        if self.kind == 'xgb':
            enc = self.xgb['model'].predict(norm.reshape(1, -1))[0]
            return int(self.xgb['classes'][int(enc)])
        import torch
        with torch.no_grad():
            out = self.net(torch.as_tensor(norm).unsqueeze(0))
            q = out[0] + self.lam * out[1] if isinstance(out, tuple) else out
        return ACTION_SPACE[int(q.argmax(1).item())]


def _ap_table(net):
    return [(ap.name, ap.position[0], ap.position[1], ap.range, AP_TO_CONTROLLER[ap.name])
            for ap in net.aps]


def _predict_migration(vid, cur_ap, cur_ctrl, aps, step, last_mig):
    """True if the vehicle is predicted to change controller within PRED_HORIZON steps."""
    x, y = traci.vehicle.getPosition(vid)
    v = traci.vehicle.getSpeed(vid)
    rad = math.radians(traci.vehicle.getAngle(vid))   # SUMO: degrees clockwise from north
    ap_pos = {a[0]: a for a in aps}
    _, ax, ay, ar, _ = ap_pos[cur_ap]
    for h in range(1, PRED_HORIZON + 1):
        if vid in last_mig and (step + h - last_mig[vid]) < MIGRATION_COOLDOWN:
            continue
        px, py = x + v * math.sin(rad) * h, y + v * math.cos(rad) * h
        if math.hypot(px - ax, py - ay) <= ar:
            continue                                   # still served by the same AP (sticky)
        for name, bx, by, br, ctrl in aps:             # first AP in range, creation order
            if math.hypot(px - bx, py - by) <= br:
                return ctrl != cur_ctrl
        return False
    return False


def run_simulation_v3(net, stations, policy, label, scenario, steps=SIMULATION_STEPS):
    sched = make_schedule(scenario)
    aps = _ap_table(net)
    rows = ["step,joint_cost,sync,tau,n_mig,n_fail,age,mig_events,mig_fail,"
            "vehicles,avg_speed,pred,target_n\n"]
    n_hist = []
    prev_ap, prev_ctrl, last_mig = {}, {}, {}
    mig_events = mig_fail = 0
    last_sync = 0
    last_mig_step = 0
    recent = []
    prev_cost = 0.0
    cur_range = None
    pred_hist = []          # (step, set of predicted vids)
    mig_hist = {}           # step -> set of migrating vids
    for step in range(steps):
        traci.simulationStep()
        target_n, vrange = sched(step)
        # ---- speed regime change: re-draw every active driver's max speed ----
        if vrange != cur_range:
            if cur_range is not None:
                for vid in traci.vehicle.getIDList():
                    traci.vehicle.setMaxSpeed(vid, MOB_RNG.uniform(*vrange))
                    _speed_assigned.add(vid)
            cur_range = vrange
        # ---- density: inject towards target; remove surplus (vehicles leaving the area) ----
        ids = sorted(traci.vehicle.getIDList())
        surplus = len(ids) - target_n
        if surplus > 5:
            for vid in MOB_RNG.sample(ids, min(3, surplus - 5)):
                traci.vehicle.remove(vid)
        maintain_vehicle_density(target_n)
        veh_ids, vehicle_map = update_positions(stations)
        active = set(veh_ids)
        prev_ctrl = {k: c for k, c in prev_ctrl.items() if k in active}
        prev_ap = {k: a for k, a in prev_ap.items() if k in active}
        set_vehicle_speeds(veh_ids, *vrange)
        avg_speed = mean_speed(veh_ids)
        age = step - last_sync
        p_fail = min(1.0, P0 + KAPPA * age)
        n_mig = n_fail = 0
        migrated = set()
        predicted = set()
        for vid in veh_ids:
            sta = vehicle_map.get(vid)
            if sta is None:
                continue
            ap = sta.wintfs[0].associatedTo
            if not ap:
                continue
            ap_name = ap.node.name
            ctrl = AP_TO_CONTROLLER[ap_name]
            if vid not in prev_ap:
                prev_ap[vid], prev_ctrl[vid] = ap_name, ctrl
                continue
            if prev_ap[vid] != ap_name:
                if prev_ctrl[vid] != ctrl and not (vid in last_mig and step - last_mig[vid] < MIGRATION_COOLDOWN):
                    n_mig += 1
                    migrated.add(vid)
                    last_mig[vid] = step
                    if not (FAIL_RNG.random() > p_fail):
                        n_fail += 1
                prev_ap[vid], prev_ctrl[vid] = ap_name, ctrl
            if _predict_migration(vid, ap_name, ctrl, aps, step, last_mig):
                predicted.add(vid)
        if n_mig:
            mig_events += n_mig
            mig_fail += n_fail
            last_mig_step = step
            recent.extend([step] * n_mig)
        recent = [s for s in recent if s >= step - 2 * TAU_PLACEMENT]
        mig_hist[step] = migrated
        pred_hist.append((step, predicted))
        # ---- state and decision ----
        n_now = len(veh_ids)
        raw = np.array([n_now, sum(1 for s in recent if s >= step - TAU_PLACEMENT), age,
                        avg_speed, len(predicted), mu_mig_model(n_now, avg_speed), mig_events,
                        step - last_mig_step, (mig_fail / mig_events) if mig_events else 0.0,
                        prev_cost], dtype=np.float32)
        norm = SDNVANETEnv._normalize_state(raw)
        tau = int(policy.act(raw, norm))
        synced = age >= tau
        if synced:
            last_sync = step
        cost = ALPHA * synced + BETA * n_fail
        n_hist.append(n_now)
        rows.append(f"{step},{cost:.4f},{int(synced)},{tau},{n_mig},{n_fail},{age},{mig_events},"
                   f"{mig_fail},{n_now},{avg_speed:.4f},{len(predicted)},{target_n}\n")
        prev_cost = cost
    with open(f"results/{label}.csv", "w") as f:
        f.writelines(rows)
    # ---- predictor calibration statistics ----
    tp = fp = 0
    caught = 0
    tot_mig = 0
    for step, pset in pred_hist:
        window = set().union(*[mig_hist.get(step + h, set()) for h in range(1, PRED_HORIZON + 1)])
        tp += len(pset & window)
        fp += len(pset - window)
    for step, mset in mig_hist.items():
        tot_mig += len(mset)
        prev_preds = [p for s, p in pred_hist if step - PRED_HORIZON <= s < step]
        caught += sum(1 for v in mset if any(v in p for p in prev_preds))
    window_true = sum(len(set().union(*[mig_hist.get(s + h, set()) for h in range(1, PRED_HORIZON + 1)]))
                      for s, _ in pred_hist)
    stats = dict(tp=tp, fp=fp, window_true=window_true, migrations=tot_mig, caught=caught,
                 steps=steps, mean_n=float(np.mean(n_hist)))
    json.dump(stats, open(f"results/{label}_pred.json", "w"))
    return stats
