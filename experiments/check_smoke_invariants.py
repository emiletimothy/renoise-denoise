"""Smoke-test invariant checker for r2_* result cells.

Usage: python experiments/check_smoke_invariants.py results/robotics/smoke_r2
Prints one row per cell: action-divergence t vs replan, reaction-update
(n_steps, s) per arm, post-reaction replan spacing, disturb_info, success.
"""
import glob
import json
import os
import sys

import numpy as np


def main(root):
    for d in sorted(glob.glob(os.path.join(root, "r2_*"))):
        if not os.path.isdir(d):
            continue
        arms = {}
        for jf in sorted(glob.glob(os.path.join(d, "*.json"))):
            arms[os.path.splitext(os.path.basename(jf))[0]] = \
                json.load(open(jf))
        if "replan" not in arms:
            print(f"{os.path.basename(d)}: missing replan.json")
            continue
        rep = arms["replan"]
        A = np.array(rep["actions"])
        rs = rep.get("react_step")
        print(f"\n=== {os.path.basename(d)}  react_step={rs} "
              f"env={rep.get('env')} ===")
        print(f"  replan: steps={rep['steps']} success={rep['success']} "
              f"disturb={rep.get('disturb_info')}")
        reac = [u for u in rep["updates"] if u.get("reaction")]
        print(f"    reaction updates: {reac}")
        post = [u["t"] for u in rep["updates"]
                if not u.get("reaction") and u["t"] > rs]
        print(f"    post-reaction replan ts: {post} "
              f"(diffs {np.diff(post).tolist()})")
        for tag, data in sorted(arms.items()):
            if tag == "replan":
                continue
            B = np.array(data["actions"])
            n = min(len(A), len(B))
            div = np.where(~np.isclose(
                A[:n], B[:n], atol=1e-9).all(axis=1))[0]
            first = int(div[0]) if len(div) else None
            pre = np.allclose(A[:rs], B[:rs], atol=1e-9)
            reac = [u for u in data["updates"] if u.get("reaction")]
            post = [u["t"] for u in data["updates"]
                    if not u.get("reaction") and u["t"] > rs]
            print(f"  {tag}: steps={data['steps']} "
                  f"success={data['success']}")
            print(f"    identical for t<react_step: {pre}; "
                  f"first divergence t={first}")
            print(f"    reaction updates: {reac}")
            print(f"    post-reaction replan ts: {post} "
                  f"(diffs {np.diff(post).tolist()})")
            print(f"    disturb={data.get('disturb_info')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/robotics/smoke_r2")
