"""Prepare pools, verified feature caches and views for the three tasks; print variance + sanity probes."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ttnn.config import load_config  # noqa: E402
from ttnn.data import make_task  # noqa: E402
from ttnn.features import load_views, sanity_probe  # noqa: E402

if __name__ == "__main__":
    for i, t in enumerate(["cifar_catdog", "catsdogs", "cifar10"], 1):
        t0 = time.time()
        cfg = load_config(overrides={"task.name": t})
        task = make_task(cfg)
        views = load_views(cfg, task)
        print(f"[STAGE {i}/3] {t}: train {len(task.train_idx)} val {len(task.val_idx)} test {len(task.test_idx)}; "
              f"train class counts {[int((task.y_train == k).sum()) for k in range(task.n_classes)]}")
        if task.n_classes == 2:
            print("   sanity probe (val acc, logistic regression, d=64):", sanity_probe(views, task, 64))
        print(f"[STAGE {i}/3] done in {time.time() - t0:.1f} s")
