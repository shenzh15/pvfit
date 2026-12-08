# Synthetic reconstruction regression

`toy_regression_input.json` contains **generated synthetic rows**, not recorded
simulation events. It freezes two small events (91 input tracks; 83 within the seed window)
from the bundled aggregate toy profile, seed `20260929`, with the multiplicity
overrides and event ordering recorded in the file. Freezing rows also avoids
making this reconstruction test depend on changes in NumPy's random sampler.
The reconstruction and analysis configurations are stored with the input.

`toy_regression_expected.json` was first frozen using the pre-release source
snapshot at commit `f19f09e`, before adding packaging and provenance, and
re-frozen on 2026-10-02 when the reconstruction parameters took Allen's names
and defaults (Tukey threshold 12 instead of 10, separate track-seed chi2 cut,
beamline distance cut). That review found only the fitted coordinates and
errors changed (z by at most 0.12 mm, errors by up to 20%); seeds, memberships,
counts and all rate tables were unchanged. The baseline has two reconstructed
vertices in each event and 37 CSV outputs:
18 per-bin rate tables, their 18 overall tables, and one population table.
On 2026-10-05 the configuration keys became `max_track_seed_chi2: 10` and
`max_chi2_tukey: 12` (separate assignment and Tukey thresholds, as in Allen) and
a vertex's stored members became the assigned tracks with nonzero Tukey weight
at the fitted position. The frozen expected results did not change: in these
two events no assigned track exceeds the Tukey threshold at the fit, so the
memberships, fitted values and all rate tables are the same as before.
`tests/test_chi2_thresholds.py` covers the shared threshold and the membership
rule on hand-built events. On 2026-10-14 the rate tables gained a
`design_effect` column (event-cluster widening of the Clopper-Pearson errors);
the baseline was re-frozen for that column only, with every count, rate and
error value unchanged (the two events hold no correlated outcomes).
On 2026-10-15 the reconstruction was aligned with Allen's kernels (seeding
histogram fills all 2w+1 smearing bins per axis with the exact normal CDF,
Allen's merge order and keep rule, singular fits rejected) and the baseline
was re-frozen; the assignment keeps propagating the track time to the seed,
which Allen's `pv_beamline_assign_tracks` was changed to do the same day. Review: both histogram sums rose by about 11%
(the previously dropped upper smearing bin); the seeds of event 0 moved by up
to 0.03 mm in z and 0.0007 ns in t, event 1 gained a third seed next to its
first one, which the merge step absorbed, so both events still hold two
vertices; fitted z changed by up to 0.15 mm and the errors by up to 20%; one
track left the first vertex of event 0 and the two vertices of event 1
exchanged a few members. All 37 rate tables are unchanged.
On 2026-10-19 assignment and Tukey fitting were tied to one
`max_chi2_tukey: 12` parameter. Removing the old assignment cut of 10 admits
rows 47 and 50 of event 1 (source event 9), whose nearest-seed chi2 values
are 11.46 and 11.65. Its first reconstructed vertex gains these two members;
its z changes by 0.146 mm and t by 0.000203 ns. The other vertices, seeds,
truth and event identities are unchanged. All overall and per-true tables
stay identical. Nine per-rec tables and the population table move one vertex
from the 14–18 to the 19–23 track bin, changing the corresponding denominators
and confidence intervals. The previous source snapshot still passes the
old baseline; the new baseline was frozen after reviewing these changes.
The test compares event identities, input MC keys, truth/reconstructed track
memberships, seeds, fitted coordinates/errors, histogram sums and every CSV.
It runs with both one and two reconstruction workers.

Identities, memberships and counts must match exactly. Fitted values use
`rtol=2e-6, atol=1e-7` (stored HDF5 coordinates/errors are float32); rates and
confidence intervals use `rtol=1e-10, atol=1e-12`. The test does not compare
rendered files or serialize interpreter-specific objects. The hand-built rate
tests separately cover fake, merge and split cases absent from this tiny sample.

Update a baseline only after reviewing the numerical and membership changes.
Use `tests.data.toy_regression.reconstruct` and `summarize` to produce a candidate
in a temporary directory, then review its diff against the committed JSON.
Tests never regenerate or silently accept expected results.

## Development analysis validation

The old serial comparison suite and its frozen outputs are maintained separately
locally in `dev/analysis_validation/`. They are run explicitly and are excluded
from version control, this test-data directory and release distributions.

On 2026-10-25 assignment became unconditional and final lists retain all
assigned members, with no mode switch. Review against the previous frozen
source confirmed that the old source still passes the old baseline. The new
result assigns all 91 rows exactly once: event 0 memberships become 19/17,
event 1 becomes 25/30. Identities, truth, histograms and seeds are unchanged.
Only event 0's second fitted vertex moves (z +0.05482 mm, t -0.001396 ns):
newly admitted row 13 has seed chi2 15.06 (>12) and final chi2 6.37, so it
acquires positive Tukey weight during fitting. Other fitted vertices stay
unchanged. All overall and per-true rate tables remain unchanged; nine
per-rec tables and the population table move vertices between member-count
bins. The baseline was updated after this numerical and membership review.
