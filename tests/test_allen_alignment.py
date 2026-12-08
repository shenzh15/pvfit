"""PVFit's reconstruction steps reproduce Allen's beamline PV kernels.

Each test pins one step whose implementation had drifted from Allen until
2026-10-15: the smearing window and CDF of the seeding histogram
(pv_beamline_histo) and the merge loop's partner choice, keep rule and failure
handling (pv_beamline_merge_vertices); the assignment test pins the time
propagation that Allen's pv_beamline_assign_tracks gained the same day. The event-by-event comparison
that found them is scripts/compare_reconstructions.py.
"""

import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from pvfit.fit.seedings_finder import fill_histogram_for_seedings
from pvfit.fit.vertex_fitter import (
    assign_tracks_to_vertices,
    calculate_track_vertex_chi2,
    extract_track_info_for_chi2,
    merge_close_vertices,
    track_arrays,
)

C_MM_PER_NS = 299.792458
PARAMS = dict(
    z_min=-200.0,
    z_max=200.0,
    t_min=-0.8,
    t_max=0.8,
    n_bins_z=800,
    n_bins_t=64,
    bin_size_z=0.5,
    bin_size_t=0.025,
    smear_window_nbins=2,
    max_track_beamline_chi2_xy=10.0,
    max_track_z0_err=1.5,
)
TRACK_COLUMNS = [
    "beamPOCA_x",
    "beamPOCA_y",
    "beamPOCA_z",
    "beamPOCA_t",
    "beamPOCA_tx",
    "beamPOCA_ty",
    "backward",
    "c00",
    "c11",
    "c55",
]


def allen_histogram(tracks, p):
    """Line-by-line port of pv_beamline_histo's kernel (beamline at the origin)."""
    H = np.zeros((p["n_bins_z"], p["n_bins_t"]))
    w = p["smear_window_nbins"]

    def cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2)))

    for row in tracks.itertuples():
        z, t = row.beamPOCA_z, row.beamPOCA_t
        if z <= p["z_min"] or z >= p["z_max"]:
            continue
        W00, W11, W55 = 1 / row.c00, 1 / row.c11, 1 / row.c55
        if (
            row.beamPOCA_x**2 * W00 + row.beamPOCA_y**2 * W11
            >= p["max_track_beamline_chi2_xy"]
        ):
            continue
        inv_zerr = math.sqrt(row.beamPOCA_tx**2 * W00 + row.beamPOCA_ty**2 * W11)
        if 1 / inv_zerr >= p["max_track_z0_err"]:
            continue
        if t <= p["t_min"] or t >= p["t_max"]:
            continue
        zbin = (z - p["z_min"]) / p["bin_size_z"]
        tbin = (t - p["t_min"]) / p["bin_size_t"]
        minz, maxz = max(int(zbin) - w, 0), min(int(zbin) + w, p["n_bins_z"] - 1)
        mint, maxt = max(int(tbin) - w, 0), min(int(tbin) + w, p["n_bins_t"] - 1)
        nz, nt = maxz - minz + 1, maxt - mint + 1
        edges_z = [
            cdf((p["z_min"] + (minz + k) * p["bin_size_z"] - z) * inv_zerr)
            for k in range(nz + 1)
        ]
        edges_t = [
            cdf((p["t_min"] + (mint + k) * p["bin_size_t"] - t) * math.sqrt(W55))
            for k in range(nt + 1)
        ]
        H[minz : minz + nz, mint : mint + nt] += np.outer(
            np.diff(edges_z), np.diff(edges_t)
        )
    return H


def random_tracks(rng, n):
    """Tracks over the whole histogram, some at its edges and some failing
    the beamline or z-error cuts."""
    z = rng.uniform(-199.0, 199.0, n)
    t = rng.uniform(-0.79, 0.79, n)
    z[:4] = [-199.9, 199.9, -200.4, 50.0]
    t[:4] = [0.1, -0.1, 0.0, -0.799]
    xy_sigma = 0.05
    x = rng.normal(0, xy_sigma, n)
    y = rng.normal(0, xy_sigma, n)
    x[4:8] = 1.0  # fail the beamline chi2 cut
    tx = rng.uniform(-0.3, 0.3, n)
    ty = rng.uniform(-0.3, 0.3, n)
    tx[8:12] = ty[8:12] = 0.01  # z error above 1.5 mm
    return pd.DataFrame(
        {
            "beamPOCA_x": x,
            "beamPOCA_y": y,
            "beamPOCA_z": z,
            "beamPOCA_t": t,
            "beamPOCA_tx": tx,
            "beamPOCA_ty": ty,
            "backward": False,
            "c00": xy_sigma**2,
            "c11": xy_sigma**2,
            "c55": rng.uniform(0.03, 0.08, n) ** 2,
        }
    )


class SeedingHistogramTests(unittest.TestCase):
    def test_histogram_equals_the_allen_kernel(self):
        tracks = random_tracks(np.random.default_rng(15), 300)
        selected = tracks[
            tracks.beamPOCA_z.between(-200, 200) & tracks.beamPOCA_t.between(-0.8, 0.8)
        ]
        H = fill_histogram_for_seedings(selected, PARAMS)
        expected = allen_histogram(tracks, PARAMS)
        np.testing.assert_allclose(H, expected, rtol=0, atol=1e-12)
        # the 2w + 1 bin window keeps most, not all, of each track's weight
        passing = np.count_nonzero(expected.sum(axis=1) > 0) > 0 and 288
        self.assertTrue(0.5 * passing < H.sum() < passing)
        # tracks at the histogram edges are clipped, not dropped
        self.assertGreater(H[0, :].sum(), 0)
        self.assertGreater(H[-1, :].sum(), 0)
        self.assertGreater(H[:, 0].sum(), 0)

    def test_one_track_covers_a_full_window_of_bins(self):
        track = random_tracks(np.random.default_rng(1), 13).iloc[12:]
        H = fill_histogram_for_seedings(track, PARAMS)
        self.assertEqual(np.count_nonzero(H), 25)  # (2w + 1)^2 bins
        zbin = int((track.beamPOCA_z.iloc[0] + 200) / 0.5)
        tbin = int((track.beamPOCA_t.iloc[0] + 0.8) / 0.025)
        self.assertEqual(np.argwhere(H).min(axis=0).tolist(), [zbin - 2, tbin - 2])
        self.assertEqual(np.argwhere(H).max(axis=0).tolist(), [zbin + 2, tbin + 2])


class AssignmentScoreTests(unittest.TestCase):
    def test_assignment_propagates_the_track_time_to_the_seed(self):
        """A track 30 mm before the seed whose time matches the seed only after
        propagation along z is assigned: the score is the fit chi2 (Allen's
        pv_beamline_assign_tracks since the time propagation of 2026-10-15)."""
        tb = math.sqrt(1.0) / C_MM_PER_NS  # dt/dz of a track with tx = ty = 0
        tracks = pd.DataFrame(
            {
                "beamPOCA_x": [0.0] * 5,
                "beamPOCA_y": [0.0] * 5,
                "beamPOCA_z": [0.0] * 4 + [-30.0],
                "beamPOCA_t": [0.0] * 4 + [-30.0 * tb],
                "beamPOCA_tx": [-0.1, 0.1, 0.0, 0.0, 0.0],
                "beamPOCA_ty": [0.0, 0.0, -0.1, 0.1, 0.0],
                "backward": [False] * 5,
                "c00": [0.01] * 5,
                "c11": [0.01] * 5,
                "c55": [0.02**2] * 5,
            }
        )
        arrays = track_arrays(tracks)
        seed = {
            "rec_vertex_id": 0,
            "rec_z": 0.0,
            "rec_t": 0.0,
            "rec_x": 0.0,
            "rec_y": 0.0,
        }
        track = extract_track_info_for_chi2(arrays, 4)
        self.assertAlmostEqual(calculate_track_vertex_chi2(track, seed)["chi2"], 0.0)
        # without propagation the time residual alone would give chi2 = 25
        self.assertAlmostEqual((30.0 * tb / 0.02) ** 2, 25.03, places=1)
        seed["track_index"] = []
        assign_tracks_to_vertices(
            arrays, [seed], max_chi2_tukey=10.0, min_tracks_per_seed=0
        )
        self.assertEqual(seed["track_index"], [0, 1, 2, 3, 4])


def fitted(vertex_id, z, weighted, tracks):
    return {
        "rec_vertex_id": vertex_id,
        "rec_z": z,
        "rec_t": 0.0,
        "rec_x": 0.0,
        "rec_y": 0.0,
        "track_index": list(tracks),
        "Params_rec_x": 0.0,
        "Params_rec_y": 0.0,
        "Params_rec_z": z,
        "Params_rec_t": 0.0,
        "cov_22": 0.05,
        "cov_33": 1e-6,
        "n_tracks_weighted": weighted,
    }


def accept_refit(tracks, vertices, cache, **settings):
    for vertex in vertices:
        vertex.update(Params_rec_x=0.0, Params_rec_y=0.0, n_tracks_weighted=9.0)
        vertex.update(Params_rec_z=vertex["rec_z"], Params_rec_t=0.0)
        vertex.update(cov_22=0.05, cov_33=1e-6)


def singular_refit(tracks, vertices, cache, **settings):
    vertices.clear()


class MergeLoopTests(unittest.TestCase):
    """Three fitted vertices: chi2(0,1) = 20, chi2(1,2) = 2.5, chi2(0,2) = 40.5.
    Allen pairs vertex 0 with its closest later partner (1) and vertex 2 then
    has no partner left; a global ascending-chi2 pairing would merge (1, 2)."""

    settings = dict(
        min_chi2_dist_merge=25.0,
        max_chi2_tukey=12.0,
        max_fit_iterations=20,
        max_delta_z_converged=0.0005,
    )

    def vertices(self):
        return [
            fitted(0, 0.0, 3.0, [0, 1, 2]),
            fitted(1, math.sqrt(2.0), 3.5, [3, 4, 5]),
            fitted(2, math.sqrt(2.0) + 0.5, 2.0, [6, 7]),
        ]

    def merge(self, vertices, refit):
        tracks = pd.DataFrame({column: [] for column in TRACK_COLUMNS})
        with (
            patch("pvfit.fit.vertex_fitter.fit_vertices", side_effect=refit),
            patch("pvfit.fit.vertex_fitter._build_cache_for_vertex", return_value=None),
        ):
            merge_close_vertices(tracks, vertices, **self.settings)
        return vertices

    def test_partner_is_the_closest_later_vertex_in_index_order(self):
        vertices = self.merge(self.vertices(), accept_refit)
        self.assertEqual([v["rec_vertex_id"] for v in vertices], [1, 2])
        self.assertEqual(sorted(vertices[0]["track_index"]), [0, 1, 2, 3, 4, 5])
        self.assertEqual(vertices[1]["track_index"], [6, 7])

    def test_kept_vertex_has_the_larger_tukey_weight_sum(self):
        vertices = self.merge(self.vertices(), accept_refit)
        # vertex 1 (weight sum 3.5) is kept over vertex 0 (3.0) although vertex
        # 0 has as many assigned tracks; the refit starts from its position
        self.assertEqual(vertices[0]["rec_vertex_id"], 1)
        self.assertAlmostEqual(vertices[0]["Params_rec_z"], math.sqrt(2.0))

    def test_singular_refit_keeps_both_vertices_and_consumes_them(self):
        vertices = self.merge(self.vertices(), singular_refit)
        self.assertEqual([v["rec_vertex_id"] for v in vertices], [0, 1, 2])
        self.assertEqual(
            [v["track_index"] for v in vertices], [[0, 1, 2], [3, 4, 5], [6, 7]]
        )


if __name__ == "__main__":
    unittest.main()
