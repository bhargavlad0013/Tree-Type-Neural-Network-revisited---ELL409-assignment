"""Section 2 gates: reproduction probe, depth probe, timing probe."""
import argparse, glob, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from ttnn.ddroot import dd_config, execute_dd, dd_is_done, dd_run_path

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--which", required=True, choices=["repro", "depth", "timing"])
    a = ap.parse_args()
    if a.which == "repro":
        dv = dt = dtr = 0.0; n = 0
        for task in ("cifar_catdog", "catsdogs"):
            for seed in (0, 1, 2):
                for h in (48, 64, 128):
                    fs = [f for f in glob.glob(str(ROOT / "results" / "runs" / f"{task}__h{h}L1__faithful__midd64__s{seed}__*.json")) if "__x4" not in f]
                    assert len(fs) == 1, (task, seed, h, fs)
                    s1 = json.loads(Path(fs[0]).read_text())
                    cfg = dd_config({"task.name": task, "seed": seed, "node.width": h, "dd.protocol": "P1", "dd.strength": 0.0})
                    r = execute_dd(cfg)
                    if s1["N"] != 1 or s1["nodes"][0]["hit_step_cap"]:
                        print(f"  skip {task} s{seed} h{h}: Section 1 tree N={s1['N']} (not a single-node tree) or capped"); continue
                    d = (abs(r["e_tr"] - s1["final"]["train"]), abs(r["e_val"] - s1["final"]["val"]), abs(r["e_test"] - s1["final"]["test"]))
                    dtr, dv, dt, n = max(dtr, d[0]), max(dv, d[1]), max(dt, d[2]), n + 1
                    print(f"  {task} s{seed} h{h}: |d e_tr|={d[0]:.2e} |d e_val|={d[1]:.2e} |d e_test|={d[2]:.2e}")
        print(f"REPRO: compared {n} cells, max abs diff e_tr={dtr:.2e} e_val={dv:.2e} e_test={dt:.2e}")
        assert max(dtr, dv, dt) < 1e-6, "reproduction FAILED"
    elif a.which == "depth":
        for task in ("cifar_catdog", "catsdogs"):
            for h in (0, 4, 32):
                cfg = dd_config({"task.name": task, "seed": 0, "node.width": h, "dd.what": "tree", "dd.strength": 0.2, "dd.protocol": "P1"})
                t0 = time.time(); r = execute_dd(cfg)
                print(f"{task} h={h}: status={r['status']} N={r.get('N')} D={r.get('D')} P={r.get('P')} fallback_share={r.get('fallback_share')} unresolved={r.get('unresolved')} wall={time.time()-t0:.1f}s", flush=True)
    else:
        for what, proto, h in (("root", "P2", 512), ("root", "P1", 1024), ("root", "P1", 0), ("root", "P2", 0)):
            for rho in (0.0, 0.3):
                cfg = dd_config({"task.name": "cifar_catdog", "seed": 0, "node.width": h, "dd.protocol": proto, "dd.strength": rho})
                r = execute_dd(cfg)
                print(f"{proto} h={h} rho={rho}: wall={r['wall_s']:.1f}s steps={r['steps_used']} e_tr={r['e_tr']} e_H={r['e_H']:.4f}", flush=True)
