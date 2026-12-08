"""Compare two PVFit HDF5 files of the same events, stage by stage.

Events are paired by their true vertices (the sorted z and t values), so a
``pvfit fit`` output can be compared with a ``pvfit convert-allen`` file whose
event ids and run/event numbers are laid out differently. For the paired
events the script reports the seeding-track counts, the largest histogram
difference, how many seeds and vertices agree, how many vertices have the
same member set, and the six overall track-based rates of
``pvfit.optimize.metrics`` for each file.

    python scripts/compare_reconstructions.py pvfit.h5 allen.h5 [--json out.json]

The second file may hold more events than the first (an aggregate of a larger
sample); only its events in the first file's runs are fingerprinted.
"""

import argparse
import json
import sys

import h5py
import numpy as np

from pvfit.optimize.metrics import COUNTS, event_counts, rates_from_counts


def fingerprint(group):
    true = group["true_vertices"]
    z = np.round(np.sort(np.asarray(true["z"][:], dtype=np.float64)), 4)
    t = np.round(np.sort(np.asarray(true["t"][:], dtype=np.float64)), 5)
    return tuple(z) + tuple(t)


def seeds_matched(za, ta, zb, tb, dz=0.05, dt=0.005):
    used, pairs = set(), 0
    for z, t in zip(za, ta, strict=False):
        for j, (z2, t2) in enumerate(zip(zb, tb, strict=False)):
            if j not in used and abs(z - z2) < dz and abs(t - t2) < dt:
                used.add(j)
                pairs += 1
                break
    return pairs


def member_sets(group):
    return [frozenset(x.tolist()) for x in group["rec_vertices/track_indices"][:]]


def compare(path_a, path_b, recall_threshold, purity_threshold):
    with h5py.File(path_a) as fa, h5py.File(path_b) as fb:
        keys_a = sorted(fa, key=int)
        runs = {int(fa[k].attrs.get("run_number", -1)) for k in keys_a}
        lookup = {}
        for key in fb:
            group = fb[key]
            if runs != {-1} and int(group.attrs.get("run_number", -1)) not in runs:
                continue
            lookup[fingerprint(group)] = key
        totals = {"a": dict.fromkeys(COUNTS, 0), "b": dict.fromkeys(COUNTS, 0)}
        summary = dict(
            events=0,
            unpaired=0,
            seeding_tracks_differ=0,
            histogram_max_abs_diff=0.0,
            seeds=[0, 0],
            seeds_unmatched=[0, 0],
            seed_count_differs=0,
            vertices=[0, 0],
            vertex_count_differs=0,
            membership_differs=0,
            vertex_pairs=0,
            identical_member_sets=0,
            jaccard_sum=0.0,
        )
        for key in keys_a:
            ga = fa[key]
            kb = lookup.get(fingerprint(ga))
            if kb is None:
                summary["unpaired"] += 1
                continue
            gb = fb[kb]
            summary["events"] += 1
            if "tracks" in ga and "tracks" in gb:
                sel = [int(g["tracks/selected_for_seeding"][:].sum()) for g in (ga, gb)]
                summary["seeding_tracks_differ"] += sel[0] != sel[1]
            if "histogram" in ga and "histogram" in gb:
                diff = float(np.abs(ga["histogram"][:] - gb["histogram"][:]).max())
                summary["histogram_max_abs_diff"] = max(
                    summary["histogram_max_abs_diff"], diff
                )
            za, ta, zb, tb = (g[f"seeds/{c}"][:] for g in (ga, gb) for c in "zt")
            pairs = seeds_matched(za, ta, zb, tb)
            summary["seeds"][0] += len(za)
            summary["seeds"][1] += len(zb)
            summary["seeds_unmatched"][0] += len(za) - pairs
            summary["seeds_unmatched"][1] += len(zb) - pairs
            summary["seed_count_differs"] += len(za) != len(zb)
            members_a, members_b = member_sets(ga), member_sets(gb)
            summary["vertices"][0] += len(members_a)
            summary["vertices"][1] += len(members_b)
            summary["vertex_count_differs"] += len(members_a) != len(members_b)
            summary["membership_differs"] += sorted(map(sorted, members_a)) != sorted(
                map(sorted, members_b)
            )
            for s in members_a:
                if not s or not members_b:
                    continue
                best = max(members_b, key=lambda y: len(s & y))
                if s & best:
                    summary["vertex_pairs"] += 1
                    summary["identical_member_sets"] += s == best
                    summary["jaccard_sum"] += len(s & best) / len(s | best)
            for name, group in (("a", ga), ("b", gb)):
                counts = event_counts(
                    group["true_vertices/track_indices"][:],
                    group["rec_vertices/track_indices"][:],
                    recall_threshold,
                    purity_threshold,
                )
                for count in COUNTS:
                    totals[name][count] += counts[count]
    summary["counts"] = totals
    summary["rates"] = {name: rates_from_counts(totals[name]) for name in totals}
    return summary


def report(summary, path_a, path_b):
    s = summary
    print(f"A = {path_a}\nB = {path_b}")
    print(f"paired events {s['events']} (unpaired in A: {s['unpaired']})")
    print(f"events whose seeding-track count differs: {s['seeding_tracks_differ']}")
    print(f"largest histogram bin difference: {s['histogram_max_abs_diff']:.3g}")
    print(
        f"seeds A {s['seeds'][0]} B {s['seeds'][1]}; unmatched A {s['seeds_unmatched'][0]} "
        f"B {s['seeds_unmatched'][1]}; events with different seed counts {s['seed_count_differs']}"
    )
    print(
        f"vertices A {s['vertices'][0]} B {s['vertices'][1]}; events with different vertex "
        f"counts {s['vertex_count_differs']}; events with different memberships {s['membership_differs']}"
    )
    if s["vertex_pairs"]:
        print(
            f"A vertices with an overlapping B vertex {s['vertex_pairs']}: identical member set "
            f"{s['identical_member_sets'] / s['vertex_pairs']:.1%}, mean Jaccard "
            f"{s['jaccard_sum'] / s['vertex_pairs']:.4f}"
        )
    print(f"{'count':16s}{'A':>10s}{'B':>10s}")
    for count in COUNTS:
        print(
            f"{count:16s}{s['counts']['a'][count]:>10d}{s['counts']['b'][count]:>10d}"
        )
    print(f"{'rate':28s}{'A':>10s}{'B':>10s}{'A/B-1':>9s}")
    for name, a in s["rates"]["a"].items():
        b = s["rates"]["b"][name]
        rel = f"{a / b - 1:+.1%}" if b else "n/a"
        print(f"{name:28s}{a:>10.5f}{b:>10.5f}{rel:>9s}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file_a", help="PVFit HDF5 file (every event is compared)")
    parser.add_argument("file_b", help="PVFit HDF5 file holding the same events")
    parser.add_argument("--recall-threshold", type=float, default=0.7)
    parser.add_argument("--purity-threshold", type=float, default=0.7)
    parser.add_argument("--json", help="write the summary to this file")
    args = parser.parse_args(argv)
    summary = compare(
        args.file_a, args.file_b, args.recall_threshold, args.purity_threshold
    )
    report(summary, args.file_a, args.file_b)
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(summary, stream, indent=2)
    return 0 if summary["events"] else 1


if __name__ == "__main__":
    sys.exit(main())
