"""Reorganise results/ into video/, robotics/, language/ subtrees.

Idempotent:  python scripts/reorg_results.py --root <repo> [--dry-run]

Moves top-level results entries to their new locations (git mv for
tracked paths when inside a git repo, plain move otherwise), then
rewrites old paths inside every text file under results/.
"""

import argparse
import fnmatch
import os
import re
import shutil
import subprocess

# dir moves: old top-level name -> new path relative to results/
VIDEO_DIRS = {
    "source_videos": "video/sources",
    "v1_clips": "video/v1",
    "v2_clips": "video/v2",
    "v2b_clips": "video/v2b",
    "v2c_clips": "video/v2c",
    "v3_clips": "video/v3",
    "v4_clips": "video/v4",
    "v4e_clips": "video/v4e",
    "v4n_clips": "video/v4n",
    "v4_smoke_clips": "video/v4_smoke",
    "v5swap_clips": "video/v5swap",
    "v5swapn_clips": "video/v5swapn",
    "fix_smoke": "video/fix_smoke",
}
ROBOT_EXACT = {
    "r3": "robotics/r3",
    "r3b": "robotics/r3b",
    "r3_smoke1": "robotics/r3_smoke1",
    "r3_smoke2": "robotics/r3_smoke2",
    "r3b_smoke": "robotics/r3b_smoke",
    "r3b_vid": "robotics/r3b_vid",
    "smoke_r2": "robotics/smoke_r2",
    "smoke_r2b": "robotics/smoke_r2b",
    "smoke_r2c": "robotics/smoke_r2c",
}
ROBOT_GLOBS = {"r1_*": "robotics/r1", "r2_*": "robotics/r2"}
# file globs -> destdir relative to results/
LANG_FILES = [
    ("l1v_ppl_s*.metrics.jsonl", "language/rd_sweep_uniform/perplexity"),
    ("l1v_ppl_s*.summary.json", "language/rd_sweep_uniform/perplexity"),
    ("l1v_s*.jsonl", "language/rd_sweep_uniform"),
    ("l1_s*.jsonl", "language/rd_sweep_uniform_rerun"),
    ("l1c_s*.jsonl", "language/rd_sweep_confidence"),
    ("l1c_metrics.jsonl", "language/rd_sweep_confidence"),
    ("l1_ar.jsonl", "language/ar_rewrite_single_edit"),
    ("l1_ar_inputs.jsonl", "language/ar_rewrite_single_edit"),
    ("l1_ar_metrics.jsonl", "language/ar_rewrite_single_edit"),
    ("l3_shard*.jsonl", "language/streams/v1_rd_s0.5_old_regen"),
    ("l3b_shard*.jsonl", "language/streams/rd_s0.3_0.5_0.7"),
    ("l3c_shard*.jsonl", "language/streams/regen_fixed"),
    ("l3_ar.jsonl", "language/streams/ar_rewrite"),
    ("l1v_judge_s*.jsonl", "language/judge_dropped"),
    ("judge_val_*.jsonl", "language/judge_dropped"),
    ("l2_shard*.jsonl", "language/l2_baselines"),
    ("l4_shard*.jsonl", "language/l4_optimal_s"),
]
TEXT_EXT = (".jsonl", ".json", ".csv", ".md", ".html", ".tex", ".txt")


def is_git_tracked(root, rel):
    try:
        return bool(subprocess.run(
            ["git", "-C", root, "ls-files", "--", rel],
            capture_output=True, text=True).stdout.strip())
    except Exception:
        return False


def move(root, src_rel, dst_rel, dry):
    src = os.path.join(root, src_rel)
    dst = os.path.join(root, dst_rel)
    if not os.path.exists(src):
        return False
    if os.path.exists(dst):
        print(f"  SKIP (dst exists) {src_rel}")
        return False
    print(f"  {src_rel} -> {dst_rel}")
    if dry:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if is_git_tracked(root, src_rel):
        subprocess.run(["git", "-C", root, "mv", src_rel, dst_rel],
                       check=True)
    else:
        shutil.move(src, dst)
    return True


def collect_moves(results_dir):
    """Return [(old_results_rel, new_results_rel)] for every entry."""
    moves = []
    for name in os.listdir(results_dir):
        if name in VIDEO_DIRS:
            moves.append((name, VIDEO_DIRS[name]))
        elif name in ROBOT_EXACT:
            moves.append((name, ROBOT_EXACT[name]))
        elif any(fnmatch.fnmatch(name, g) for g in ROBOT_GLOBS):
            g = next(g for g in ROBOT_GLOBS if fnmatch.fnmatch(name, g))
            moves.append((name, f"{ROBOT_GLOBS[g]}/{name}"))
        else:
            for pat, dstdir in LANG_FILES:
                if fnmatch.fnmatch(name, pat):
                    moves.append((name, f"{dstdir}/{name}"))
                    break
    return moves


def build_rules(moves):
    """Family-level (regex, repl-fn) rewriting old path forms.

    Each regex matches a moved entry's old results-relative name with a
    token boundary before it and a negative lookbehind for its new parent
    dir, so already-corrected paths are not re-rewritten (idempotent).
    Returns [(substr_hint, compiled, repl_fn)].
    """
    rules = []

    # A moved name only rewrites when it is a top-level results-relative
    # path: `results/OLD...` or a bare `OLD...` preceded by a non-path
    # char (quote/space/line start). Names nested inside other dirs
    # (figures/r3/, video/fix_smoke/v2_clips/, robotics/smoke_r2/r2_*/)
    # keep their names, so a '/' before them must not match.
    def add(hint, body, repl):
        pat = r"(results/|(?<![\w./-]))(" + body + r")"
        rules.append((hint, re.compile(pat), repl))

    # robotics r1_/r2_ dirs -> robotics/r1/<same>, robotics/r2/<same>
    for prefix, newdir in (("r1_", "robotics/r1"), ("r2_", "robotics/r2")):
        add(prefix, re.escape(prefix) + r"[\w.-]*/",
            lambda m, d=newdir: m.group(1) + d + "/" + m.group(2))
    # exact dir moves (video + robotics): replace name with new dir path
    for mapping in (VIDEO_DIRS, ROBOT_EXACT):
        for old, new in mapping.items():
            add(old, re.escape(old) + r"/",
                lambda m, d=new: m.group(1) + d + "/")
    # language file globs -> destdir/<same name>
    for pat, dstdir in LANG_FILES:
        add(pat.split("*")[0],
            re.escape(pat).replace(r"\*", r"[\w.-]*"),
            lambda m, d=dstdir: m.group(1) + d + "/" + m.group(2))
    return rules


def rewrite_files(root, moves, dry):
    rules = build_rules(moves)
    changed = 0
    for dirpath, _, files in os.walk(os.path.join(root, "results")):
        for fn in files:
            if not fn.endswith(TEXT_EXT):
                continue
            p = os.path.join(dirpath, fn)
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            out = text
            for hint, rx, repl in rules:
                if hint in out:
                    out = rx.sub(repl, out)
            if out != text:
                changed += 1
                if not dry:
                    open(p, "w").write(out)
    print(f"rewrote {changed} text files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    results_dir = os.path.join(args.root, "results")
    moves = collect_moves(results_dir)
    print(f"{len(moves)} move rules")
    done = 0
    for old, new in moves:
        if os.path.isdir(os.path.join(results_dir, old)) or \
           os.path.isfile(os.path.join(results_dir, old)):
            if move(args.root, os.path.join("results", old),
                    os.path.join("results", new), args.dry_run):
                done += 1
    print(f"moved {done} entries")
    rewrite_files(args.root, moves, args.dry_run)


if __name__ == "__main__":
    main()
