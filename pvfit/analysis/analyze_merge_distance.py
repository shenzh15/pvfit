"""Signed separations of true-vertex pairs participating in track-based merges."""

import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from .accumulator_base import Accumulator
from .events import list_event_ids, read_events
from .lhcb2_style import lhcb2_style

# Figure windows (+/-) and bin widths; the CSV keeps every pair, tails included.
Z_WINDOW_MM, Z_BIN_MM = 3.0, 0.1
T_WINDOW_NS, T_BIN_NS = 0.1, 0.0025
# Projection fill: a light face, hatching and outline in the same hue.
PROJECTION_STYLE = {
    "facecolor": "#c6dbef",
    "hatch": "////",
    "hatchcolor": "#4a7fb5",
    "linecolor": "#08306b",
}


def _edges(window, width):
    return np.linspace(-window, window, round(2 * window / width) + 1)


def _true_vertices_with_recall_above(rec_tracks, true_track_sets, recall_threshold):
    """Shared with MergeTrack: preserve the upstream inclusive recall test."""
    return {
        true_id
        for true_id, true_tracks in enumerate(true_track_sets)
        if true_tracks
        and len(rec_tracks & true_tracks) / len(true_tracks) >= recall_threshold
    }


def event_merge_pairs(event, recall_threshold):
    """Unique unordered pairs in one event, signed by true-row index."""
    pairs = set()
    for tracks in event.rec_tracks:
        if tracks:
            matched = _true_vertices_with_recall_above(
                tracks, event.true_tracks, recall_threshold
            )
            pairs.update(combinations(sorted(matched), 2))
    return [
        {
            "event_group": event.event_id,
            "true_index_1": first,
            "true_index_2": second,
            "delta_z_mm": float(event.true_z[second] - event.true_z[first]),
            "delta_t_ns": float(event.true_t[second] - event.true_t[first]),
        }
        for first, second in sorted(pairs)
    ]


def iter_events(hdf5_path):
    """Standalone diagnostic access; the main pipeline uses MergeDistance."""
    return read_events(hdf5_path, list_event_ids(hdf5_path))


def collect_merge_pairs(hdf5_path, recall_threshold):
    """Standalone collection; deduplicate each pair within its own event."""
    return [
        row
        for event in iter_events(hdf5_path)
        for row in event_merge_pairs(event, recall_threshold)
    ]


class MergeDistance(Accumulator):
    """Spill event-local pairs to the existing batch columns, not worker memory."""

    name = "_merge_distance"
    fields = {
        "event_group": np.int64,
        "true_index_1": np.int64,
        "true_index_2": np.int64,
        "delta_z_mm": np.float64,
        "delta_t_ns": np.float64,
    }

    def __init__(self, settings, bins, **extra):
        super().__init__(settings, bins, **extra)
        self.count = 0

    def update(self, event, store):
        rows = event_merge_pairs(event, self.settings.recall_threshold)
        self.count += len(rows)
        for name, dtype in self.fields.items():
            store.append(
                f"merge_distance/{name}",
                np.asarray([r[name] for r in rows], dtype=dtype),
            )

    def partial(self):
        return {"pairs": self.count}

    @classmethod
    def merge(cls, partials):
        return {"pairs": sum(p["pairs"] for p in partials)}

    def finalize(self, partial, reader):
        columns = {name: reader.array(f"merge_distance/{name}") for name in self.fields}
        if any(len(values) != partial["pairs"] for values in columns.values()):
            raise ValueError("Merge-distance columns do not match the pair count")
        return [
            {name: self.fields[name](columns[name][i]).item() for name in self.fields}
            for i in range(partial["pairs"])
        ]

    def write(self, results, output_dir, settings):
        return write_merge_distance(
            results,
            self.extra["hdf5_path"],
            output_dir,
            settings.recall_threshold,
            settings.method_name,
        )


def analyze_merge_distance(hdf5_path, output_dir, recall_threshold, method_name):
    """Run the standalone diagnostic with the same writer as the accumulator."""
    return write_merge_distance(
        collect_merge_pairs(hdf5_path, recall_threshold),
        hdf5_path,
        output_dir,
        recall_threshold,
        method_name,
    )


def write_merge_distance(rows, hdf5_path, output_dir, recall_threshold, method_name):
    """Write raw pairs and the z, joint (z,t), and horizontal t count projections.

    Plot windows are +/-Z_WINDOW_MM and +/-T_WINDOW_NS in Z_BIN_MM and T_BIN_NS
    bins. CSV keeps every pair, including tails/nonfinite coordinates; JSON
    records exclusions.
    No track-multiplicity plotting cut is imposed on this pair diagnostic.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"merge_distance_{method_name.lower()}_track_based"

    def output_file(extension):
        # Method names may contain dots; with_suffix would truncate the name.
        return output / f"{stem}.{extension}"

    fields = ["event_group", "true_index_1", "true_index_2", "delta_z_mm", "delta_t_ns"]
    with output_file("csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    z = np.array([row["delta_z_mm"] for row in rows])
    t = np.array([row["delta_t_ns"] for row in rows])
    finite = np.isfinite(z) & np.isfinite(t)
    z, t = z[finite], t[finite]
    z_edges = _edges(Z_WINDOW_MM, Z_BIN_MM)
    t_edges = _edges(T_WINDOW_NS, T_BIN_NS)
    in_z = (z >= z_edges[0]) & (z <= z_edges[-1])
    in_t = (t >= t_edges[0]) & (t <= t_edges[-1])
    summary = {
        "input_hdf5": str(Path(hdf5_path).resolve()),
        "matching": "track",
        "recall_threshold": recall_threshold,
        "pair_count": len(rows),
        "finite_pair_count": int(finite.sum()),
        "nonfinite_pairs": int((~finite).sum()),
        "shown_z_pairs": int(in_z.sum()),
        "shown_t_pairs": int(in_t.sum()),
        "shown_joint_pairs": int((in_z & in_t).sum()),
        "z_edges_mm": z_edges.tolist(),
        "t_edges_ns": t_edges.tolist(),
        "pair_counting": "unique unordered true pairs per event; all pairs in multi-merges",
        "sign": "higher true-row index minus lower true-row index",
        "event_group": "file-local HDF5 group; source identity remains in input HDF5",
    }
    output_file("json").write_text(json.dumps(summary, indent=2) + "\n")

    _plot_merge_distance(z, t, z_edges, t_edges, output_file)
    print(f"Merge distance: {len(rows)} pairs; outputs in {output / stem}.*")
    return summary


def _draw_projection(axis, counts, edges, orientation, style):
    """A filled, optionally hatched histogram with a solid outline."""
    axis.stairs(
        counts,
        edges,
        orientation=orientation,
        fill=True,
        facecolor=style["facecolor"],
        edgecolor=style["hatchcolor"],
        hatch=style["hatch"],
        linewidth=0,
    )
    axis.stairs(
        counts,
        edges,
        orientation=orientation,
        color=style["linecolor"],
        linewidth=0.9,
    )


def _plot_merge_distance(z, t, z_edges, t_edges, output_file):
    """Joint (dz, dt) counts: dz projection above, dt projection on the left
    (growing leftwards), vertical colour bar on the right."""
    z_counts, _ = np.histogram(z, bins=z_edges)
    t_counts, _ = np.histogram(t, bins=t_edges)
    joint, _, _ = np.histogram2d(z, t, bins=(z_edges, t_edges))
    joint[joint == 0] = np.nan  # leave empty bins white

    with lhcb2_style():
        fig = plt.figure(figsize=(9.2, 7.6))
        grid = fig.add_gridspec(
            2,
            3,
            width_ratios=(1.35, 4, 0.14),
            height_ratios=(1.35, 4),
            wspace=0.05,
            hspace=0.05,
        )
        ax = fig.add_subplot(grid[1, 1])
        ax_z = fig.add_subplot(grid[0, 1], sharex=ax)
        ax_t = fig.add_subplot(grid[1, 0], sharey=ax)
        cbar_axes = fig.add_subplot(grid[1, 2])

        mesh = ax.pcolormesh(
            z_edges,
            t_edges,
            joint.T,
            cmap="jet",
            shading="flat",
            rasterized=True,
        )
        _draw_projection(ax_z, z_counts, z_edges, "vertical", PROJECTION_STYLE)
        _draw_projection(ax_t, t_counts, t_edges, "horizontal", PROJECTION_STYLE)

        ax.set_xlim(z_edges[0], z_edges[-1])
        ax.set_ylim(t_edges[0], t_edges[-1])
        ax.set_xlabel(r"$\Delta z$ [mm]", fontsize=18, labelpad=4)
        ax_t.set_ylabel(r"$\Delta t$ [ns]", fontsize=18, labelpad=4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax_z.set_ylabel("Entries", fontsize=14, labelpad=4)
        ax_t.set_xlabel("Entries", fontsize=14, labelpad=4)
        z_top = max(z_counts.max(initial=0), 1)
        t_top = max(t_counts.max(initial=0), 1)
        ax_z.set_ylim(0, 1.08 * z_top)
        ax_t.set_xlim(1.08 * t_top, 0)  # reversed: counts grow leftwards
        ax_z.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        # Drop the zero tick: it would sit against the joint panel's first label.
        ax_t.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="lower"))
        ax_z.tick_params(axis="x", labelbottom=False)
        ax.tick_params(axis="y", labelleft=False)
        for axis in (ax, ax_z, ax_t):
            axis.xaxis.set_minor_locator(AutoMinorLocator(5))
            axis.yaxis.set_minor_locator(AutoMinorLocator(5))
            axis.tick_params(axis="both", which="major", labelsize=12)
            axis.grid(False)
        ax.tick_params(axis="x", which="major", labelsize=14)
        ax_t.tick_params(axis="y", which="major", labelsize=14)

        cbar = fig.colorbar(mesh, cax=cbar_axes)
        cbar.set_label("Entries", fontsize=14, labelpad=4)
        cbar.ax.tick_params(labelsize=11, length=3, width=0.55, pad=2)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        cbar.outline.set_linewidth(0.6)
        if not len(z):
            mesh.set_clim(0, 1)  # an all-empty mesh has no colour range
            ax.text(
                0.5,
                0.5,
                "No finite merged pairs",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=14,
            )
        fig.savefig(output_file("pdf"), bbox_inches="tight", pad_inches=0.04)
        fig.savefig(output_file("png"), dpi=240, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
