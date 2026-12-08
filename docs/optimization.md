# Parameter optimization

[Back to README](../README.md)

By default, `pvfit optimize` runs a multi-objective scan with Optuna's NSGA-II sampler over
two **track-based** objectives with fixed rate constraints. Both backends
use the same scoring definitions:

| Objective | Direction | Denominator |
| --- | --- | --- |
| Efficiency | maximize | true vertices |
| Fake rate | minimize | rec vertices |

The default constraint is **split true vertices / all stored true vertices ≤ 0.005**
(0.5%, or five per thousand). Set it in the optimization YAML:

```yaml
constraints:
  max_split_rate_true: 0.005
  max_merge_rate_true: 0.025  # optional; enabled in optimization_allen.yaml
```

The Allen template also requires **merged true vertices / all stored true vertices
≤ 0.025** (2.5%). Omit `max_merge_rate_true` for a split-only study. Both caps
are fixed tolerances, not multiples of a measured baseline. They stay fixed
within a study; changing a cap requires a new study name. Equality passes.
A trial must pass every configured cap to be feasible. A valid evaluation that
exceeds a cap remains COMPLETE, with its rates retained. NSGA-II compares
signed excesses (`rate - cap`) when selecting parents. It prefers feasible
parents; if too few exist, infeasible parents can fill the population, ranked
by the sum of positive excesses. Merge per rec and split per rec remain diagnostics.
The Allen template requests 750 evaluations with population 50 (15 generations).

Efficiency still requires recall **and** purity to pass; a rec is fake only
when no true vertex passes recall **or** purity. Matching definitions and
thresholds are unchanged, and fake has no unique-claim competition.

Each trial counts matched, fake, merged and split vertices with
the recall and purity definitions of `pvfit analyze`, over all stored true
vertices and all nonempty reconstructed vertices, and writes the counts and
rates to `objectives.json`. These are the same populations as the analysis
[overall rate results](analysis.md#overall-population-and-plotting-bins),
independently of plotting limits or bin widths. No binned tables or figures
are produced. The thresholds come from `execution.analysis_config`;
`execution.metric_workers` sets the processes that share the counting.

PVFit scores its HDF5 with `python -m pvfit.optimize.metrics`. Allen instead
runs `python -m pvfit.optimize.allen_metrics` directly on `histograms.root`:
there is **no HDF5 conversion in an Allen optimization trial**. The ROOT scorer
reads event identity, track MC keys, effective truth memberships and the final
merged/refitted vertex memberships. It builds a key-to-row index once per event,
preserving the converter's membership rules, and uses the same event-level
overlap counter as the HDF5 scorer. All input track rows are retained, including
repeated MC keys; the four-row truth minimum is unchanged. It does not read
histogram, peak, covariance or full track-state data.

The ROOT scorer indexes `(run_number, event_number)` spans in chunks and then
reads complete events in batches of at most 1000 by default. Worker memory
scales with one batch's selected branches; the parent also retains an event-span
index. Rows may be interleaved and event numbers may repeat across runs.
It requires the trial's Allen configuration JSON for provenance. To score an
existing dump independently:

```bash
python -m pvfit.optimize.allen_metrics -i histograms.root -o objectives.json \
  --allen-config allen_configuration.json -c configs/analysis.yaml -w 4
```

Run `pvfit convert-allen` and `pvfit analyze` separately when selected working
points need full plots, resolutions and pull diagnostics.

[configs/optimization.yaml](../configs/optimization.yaml) defines the study
name/output, trial count, parallel jobs, sampler seed, population size, workers
per trial and per metric pass, and the search ranges.
The `execution.reconstruction_config` and `execution.analysis_config` references
are resolved relative to the optimization YAML's directory. Data and output
paths remain relative to the working directory. CLI options override YAML
settings.

## Claim objective

`study.objective: claim_efficiency_fake` keeps the two-objective NSGA-II search
but optimizes the one-to-one claim rates of the `claim_track` analysis (see
[analysis.md](analysis.md#matching-and-rate-definitions)):

| Objective | Direction | Definition |
| --- | --- | --- |
| `efficiency_claim_true_overall` | maximize | claimed true vertices / true vertices |
| `fake_rate_claim_rec_overall` | minimize | unclaimed nonempty rec vertices / rec vertices |

Reconstructed and true vertices claim each other by shared tracks, without
recall or purity thresholds, with at least `analysis.claim_min_shared_tracks`
(default 3) shared tracks. A merge loses the absorbed true vertex and every
split copy beyond the claiming one is fake, so this mode has no default caps:
`constraints: {}` runs uncapped, and an explicit `max_split_rate_true` or
`max_merge_rate_true` still constrains the search as before. The scorer adds
`claimed_true` and `unclaimed_rec` to `objectives.json`; the recall/purity
efficiency and fake rate, merge and split rates are recorded as audits.
[`optimization_allen_claim.yaml`](../configs/optimization_allen_claim.yaml) is
the Allen template. The claim rates do not measure vertex position: check
resolution or the geometric fake rate of the selected points separately. Use a
fresh study name; trials scored with another objective are never reused.

## Search space

The backends support eight parameter names, as in `reconstruction.yaml`:
`min_tracks_in_seed`, `smear_window_nbins`, `n_bins_z`, `n_bins_t`,
`max_chi2_tukey`, `min_chi2_dist_merge`,
`max_track_beamline_chi2_xy`, `max_track_z0_err`. The track-seed assignment
cut, Tukey fit/refit and final membership share `max_chi2_tukey`. Parameter
bounds, steps and types are in `search_space`. Set `low` equal to `high` to
fix a parameter explicitly: it is recorded and passed to reconstruction in every
trial, but has no range to search. The PVFit template varies all eight; the
Allen template varies seven and fixes `min_chi2_dist_merge` at 25.

## Input selection

`execution.all_input_files` selects either the **first file in sorted glob
order** (`false`) or every matching file (`true`), from `paths.input_root` for
PVFit or `paths.input_mdf` for Allen. The PVFit template uses `false`; the Allen
template uses `true` so its event budget can span MDF files. The CLI
`--all-input-files` also enables the full list. `fit` and `run` always read all
ROOT matches.

Allen receives the same sorted MDF list and `runtime.n_events` in every trial.
Its template requests the first 10000 events; supply enough input events to
reach that budget and check the actual count in `objectives.json`. Keep this
input set fixed during the search and use separate events for final validation.

## Commands

Set the reconstruction YAML's `paths.input_root` to an existing sample first;
the toy quick start's `--input` override does not change that YAML.

```bash
# use the study settings and search ranges from YAML
uv run pvfit optimize --config configs/optimization.yaml

# smoke test
uv run pvfit optimize --config configs/optimization.yaml \
  --n-trials 3 --n-jobs 1 --trial-workers 1 --study-name pvfit_smoke

# include all matching ROOT files in a separate study
uv run pvfit optimize --config configs/optimization.yaml \
  --all-input-files --study-name pvfit_all_inputs

# re-export the Pareto front from an existing study, no new trials
uv run pvfit optimize --config configs/optimization.yaml --export-only
```

## Resuming a study

The same study name continues the same SQLite study and keeps completed trials.
The study records the backend, reconstruction and analysis settings, search
space, objective directions, rate caps, working directory, selected input paths and each selected file's size
and modification time. It also records the installed package version and a
digest of the `pvfit` Python source and JSON files.

Changing these recorded values requires a new study name; the error names what
changed. With all inputs enabled, adding a matching file changes the fingerprint.
With the default first-file selection, only a change to the selected file or
its identity does so; adding a later-sorting file leaves the selection unchanged.
Changes to Python source include comments and docstrings. Markdown documentation
outside `pvfit/` does not affect the digest.

The sampler seed and population size must also stay fixed. You can change the
additional trial count or worker/job counts. Start a **new study** for this
two-objective scheme: the templates use `pvfit_eff_fake_split_v2` and
`allen_eff_fake_split_merge_10k`. Four-objective studies cannot be resumed or relabelled
as two-objective studies; use their original code version to export them.
Two-objective studies with recorded split metadata can be re-exported without
rerunning reconstruction.

For **Allen**, `optimizer_checkpoint.pkl` saves the complete NSGA-II sampler,
including its random-number state, and the active trial. Keep it alongside
`optuna_study.db`. The journal is written atomically before sampling, before
reconstruction, and around the result commit. Resume requires the same Optuna
version; an old study without a sampler checkpoint cannot resume through this
path. Checkpoints are local pickle files: use only files from your own study.

An interrupted Allen trial keeps its ID and sampled parameters. On restart,
its partial output is moved to `interrupted_trials/` and reconstruction starts
again from the beginning. A result already journaled before interruption is
committed without rerunning Allen. With identical objective results, restarting
preserves the parameter sequence of an uninterrupted run. This does not promise
bitwise reproducibility of GPU reconstruction across different environments.

Allen's `study.n_trials` counts **successful evaluations**, including points
outside the rate constraints and exact duplicate points whose saved metrics are
reused. Failed trials remain recorded but do not spend this budget. By default,
`study.max_consecutive_failures: 3` stops persistent failures for inspection;
restarting resets this consecutive-failure limit and continues the remaining
success budget. `trial_budget.json` records the target, completed count, failed
count and remainder. A local command resumes an unfinished batch; after that
batch finishes, another local invocation requests an additional batch.

The concurrent **PVFit** backend keeps its existing attempt-counting and sampler
restart behavior; it does not use the Allen checkpoint runner. Exact duplicate
parameters reuse completed metrics in both backends, under the pinned study
configuration above.

## Results

Results land in `output/optuna/<study_name>/`, with `all_trials.csv`,
`pareto_front.csv`, `generation_summary.csv` and a `trial_N/` directory per trial
holding the backend's configuration, logs, the vertex counts and rates in
`objectives.json` and the parsed `metrics.json`.

After an Allen trial is committed as COMPLETE, its `histograms.root` is deleted
and `root_cleanup.json` records the released bytes. The validated `objectives.json`
and `metrics.json` are flushed before deletion; parameters, logs, the database
and sampler checkpoint remain. Cleanup resumes idempotently after interruption,
without rerunning a committed result. Failed or interrupted attempts retain their
ROOT for diagnosis. Rerun selected parameter points to obtain ROOT for full analysis.

PVFit keeps its HDF5. Exact duplicate parameter points reuse saved results and
constraint metadata, so they do not create a second reconstruction or counts file.
Each trial changes only the
reconstruction parameters; the matching thresholds stay those of the analysis
configuration.

`all_trials.csv` retains infeasible points and includes `max_split_rate_true`,
`split_constraint`, `max_merge_rate_true`, `merge_constraint` and `is_feasible`,
as well as all six rates. Merge-cap columns are empty for split-only studies. `pareto_front.csv`
contains only non-dominated **feasible** points. Feasibility is applied before
dominance, so an infeasible point cannot suppress an acceptable point. If no
trial satisfies the cap, the front is empty. Undefined rates (zero denominators)
fail scoring rather than entering the Pareto front.

Use [analysis_optuna.ipynb](../notebooks/analysis_optuna.ipynb) to inspect these
results. It plots efficiency versus fake, marks constraint violations separately,
and shows the feasible front and its merge/split diagnostics. It does not assume
a baseline from another sample. It builds on `pvfit/optimize/analysis.py`. Notebook outputs
are stripped in the repository; run the cells yourself.

## Adding a backend

`execution.backend` names the reconstruction program each trial runs. A backend
(`pvfit/optimize/backends/`) turns the sampled parameters into that program's
configuration and produces a reconstruction output. Its scorer returns
`objectives.json` with the six standard track-based rates. The default scorer
reads HDF5 in the [PVFit layout](data-format.md#hdf5-layout); Allen overrides it
with direct ROOT scoring. Both call the shared `metrics.event_counts` function.
`pvfit`, `allen` and `allen_spatial` are available. Adding another backend means implementing the `Backend` methods in `backends/base.py` — the parameter
names in `search_space` and any derived values are the backend's to define —
and registering it in `backends/__init__.py`. A backend can also cap how many
trials run at once, which `n_jobs` must respect.


## Optimizing Allen

Use [configs/optimization_allen.yaml](../configs/optimization_allen.yaml), which
selects `execution.backend: allen`, references
[configs/allen.yaml](../configs/allen.yaml) for reconstruction, and shares
[configs/analysis.yaml](../configs/analysis.yaml) with PVFit. The Allen backend
records `Allen` as the method name; the matching thresholds, two track-based
objectives and configured rate constraints remain the same.

The backend targets the `upgrade2_tv_cheated_tracking` beamline PV sequence
with the monitoring extensions described by the
[Allen conversion interface](data-format.md#importing-allen-output). It does
not support arbitrary Allen sequences. You need:

- a compiled Allen installation providing that sequence and the required monitors;
- an allocated GPU;
- **MDF** inputs containing truth banks;
- a **complete executable sequence JSON** from that build.

A parameter-only JSON or reconstructed ROOT file cannot replace the MDF and
executable sequence. Scoring requires track, effective-truth and final-vertex
trees with event identity and vertex member keys. Histogram and peak dumps are
optional for optimization; they are needed for subsequent full HDF5 conversion.

1. Build and validate the Allen stack once using its normal workflow.
2. Set `ALLEN_ROOT` to the Allen checkout containing `run` and `InstallArea`.
3. Edit `configs/allen.yaml`: select the MDF glob, the sequence JSON, geometry
   tags, event count, GPU device and runtime files. A production
   `allen_configuration.json` is suitable if it contains the `sequence` graph
   and comes from this build. Regenerate it after changing algorithm inputs or
   outputs: old argument lists can be incompatible even when the property names
   still match. Enable the final merged-vertex monitor in that base sequence.
4. Start a small study on the GPU worker:

   ```bash
   export ALLEN_ROOT=/path/to/stack/Allen
   pvfit optimize --config configs/optimization_allen.yaml --n-trials 2
   ```

Stage configuration references are relative to `optimization_allen.yaml`, as
for PVFit. Paths *inside* `allen.yaml` are relative to the working directory and
accept `~` and environment variables. `runtime.params` is expanded inside
`Allen/run` so `${PARAMFILESROOT}` comes from the stack environment. The default
DD4hep detector list is `[/world, TV]`; use an empty list only if the entrypoint
should retain its own detector configuration.

For each trial the backend:

1. Copies the full baseline sequence to `trial_N/allen_configuration.json` and
   writes the sampled runtime properties into it. Monitor flags retain their
   baseline values.
2. Runs the configured `allen.py` through `Allen/run`, in the trial directory,
   with that JSON, the sorted MDF file list and fixed event count.
3. Scores the final vertices directly from `histograms.root` with
   `pvfit.optimize.allen_metrics`, using that trial JSON as provenance.
4. Records all counts/rates in `objectives.json`, and the two objectives,
   diagnostics and constraint status in `metrics.json`. No HDF5 is written.

The template requests **750 successful trials**, with **50 candidates per population**,
on **10000 events per trial**. It varies the following seven parameters:

| Parameter | Range | Step |
| --- | --- | --- |
| `min_tracks_in_seed` | 1–4 | 0.1 |
| `smear_window_nbins` | 1–4 | 1 |
| `n_bins_z` | 400–1200 | 40 |
| `n_bins_t` | 32–128 | 8 |
| `max_chi2_tukey` | 4–30 | 0.5 |
| `max_track_beamline_chi2_xy` | 5–30 | 1 |
| `max_track_z0_err` | 0.5–3 mm | 0.25 mm |

`min_chi2_dist_merge` has `low: 25.0, high: 25.0`. This explicitly overrides
the baseline sequence in every trial, while keeping merging out of the search.
The Tukey fit scale and beamline chi2 cut vary independently.
The time-bin grid includes the 64-bin baseline. These bounds are an initial search space, not physical limits
or a guarantee of convergence.

The backend supports the same eight parameter names as the PVFit search. Allen
studies may also omit parameters; omitted values remain those of the baseline
JSON, which differs from explicitly fixing a value with `low == high`.
New trials always assign to the closest seed without a chi2 gate and retain
all assigned members. The mapper removes historical assignment properties from
its private sequence copy. `max_chi2_tukey` controls fit/refit weights only.
Historical ROOT/HDF5 imports retain their actual assignment convention.
Use a new study for the new default reconstruction contract.

| Parameter | Allen property |
| --- | --- |
| `min_tracks_in_seed` | peak `pp_minTracks` |
| `smear_window_nbins` | histo `smear_window_nbins` |
| `n_bins_z`, `n_bins_t` | histo and peak `Nbins_z`, `Nbins_t`; also recomputes `dz`, `dt` |
| `max_chi2_tukey` | fitter and merge_vertices `maxChi2Tukey` |
| `min_chi2_dist_merge` | merge_vertices `minChi2Dist` |
| `max_track_beamline_chi2_xy` | histo `maxTrackBLChi2XY` |
| `max_track_z0_err` | histo `pp_maxTrackZ0Err` |

Each algorithm name above has the `pv_beamline_` prefix. The mapper also accepts
a single suffixed instance of each algorithm and rejects ambiguous instances.
Bin edges stay fixed. `min_tracks_in_seed` remains **unscaled** in the JSON:
the Allen peak kernel applies the bin-area factor itself. The exported
`derived_scaled_min_tracks_in_seed` uses the current stack's reference bin widths
of 0.5 mm and 0.025 ns; a stack with a different reference convention needs a
corresponding adapter change. No C++ files or shared build configuration are
edited per trial, and these runtime properties require no per-trial compilation.

Use `n_jobs: 1`. Allen defaults `trial_workers` to 1, so its YAML omits that
fixed setting. It runs with one thread, slice and repetition to keep monitoring
dumps unique; the backend rejects larger trial concurrency. `runtime.timeout_seconds`
bounds reconstruction and direct ROOT scoring separately. A timeout kills the stage process group. A failed command, absent
output, stale output or scored event count differing from `runtime.n_events`
fails the trial and retains its ROOT for diagnosis.
For direct execution, run on an allocated GPU worker. The Condor submission
mode below allocates one GPU for the whole study.

`paths.runtime_files` lists the installed libraries and any external scripts,
local geometry or parameter assets that affect reconstruction. Globs and
recursive directory contents are supported. The optimizer hashes these files,
the launcher, entrypoint and baseline sequence before opening/resuming a study;
changes require a new study name, just like input or evaluation changes. List
the actual runtime assets of the selected build and keep them fixed throughout
a study. The default glob covers Allen libraries, not the whole LHCb software
stack or remote conditions database.

Each trial additionally saves `allen_trial.json` (input list, commands and sampled
parameters) and `allen_command.json` (arguments after expansion in the Allen
Python environment). The generic `reconstruction.yaml` snapshot remains the
baseline runtime settings; `allen_configuration.json` contains the actual trial
reconstruction properties. Duplicate parameter points reuse completed metrics
under the same pinned study configuration.


## One Condor job per optimization

For Allen optimization on an HTCondor pool with a shared filesystem, submit
the **whole study as one job**. The job runs Optuna and all Allen trials
sequentially on its allocated GPU. Each trial retains its own reconstruction
files and `objectives.json`; trials do not create additional Condor jobs.

After filling the Allen paths and input in `configs/allen.yaml`:

```bash
# Prepare snapshots and validate the submit file; do not enqueue anything.
pvfit optimize --config configs/optimization_allen.yaml --prepare-condor --n-trials 2

# Prepare and submit one GPU job for these two trials.
pvfit optimize --config configs/optimization_allen.yaml --submit-condor --n-trials 2
```

Without these flags, `pvfit optimize` still runs directly. `--export-only` runs
on the submission host and cannot be combined with the Condor flags.
`pvfit init-config` exports the Allen runtime and optimization templates along
with the shared analysis configuration.

The `condor` section sets CPUs, RAM, scratch disk, GPU model, OS and maximum
run time for the **whole job**. The template sets a 96-hour hold limit
(`345600` seconds) for the search; this is a budget, not a measured
runtime, and it does not override a pool's own wall-time policy.
Review these settings for your installation before submitting:
the shipped values are a [Nikhef deployment example](#site-example-nikhef), not
portable hardware requirements.

GPU selection and environment:

- Set `runtime.device: "0"`, meaning the first GPU visible through Condor's
  `CUDA_VISIBLE_DEVICES`, not physical GPU zero on the worker.
- The launcher restores GPU visibility and CUDA/driver library paths after
  `Allen/run` resets its environment.
- If the stack needs an external CUDA toolkit, set `runtime.cuda_bin` and
  `runtime.cuda_lib` in `allen.yaml`, for example `${CUDA_ROOT}/bin` and
  `${CUDA_ROOT}/lib64` on the submission host.

This mode uses `should_transfer_files = NO`. The worker must see PVFit's Python
environment, Allen installation, MDF inputs, local assets and output directory
at the same paths as the submission host. The generated script uses explicit
paths rather than copying the host's entire environment.

Every invocation creates
`<study_dir>/submissions/<timestamp>_<id>/` containing:

- frozen optimization, reconstruction and analysis YAML snapshots;
- `manifest.json`, including input and implementation identities;
- `job.sh`, `job.sub` and dry-run `job.ad`;
- `submission.json` with submission state and the scheduler's job ID output;
- `condor.out`, `condor.err`, `condor.log`, and worker `status.json`;
- `trial_budget.json`, created on first execution to track this job's budget.

The worker checks that software, inputs and submitted snapshots have not changed
while the job was queued. It acquires a study write lock before optimizing, so
another local optimizer or Condor job cannot simultaneously write the same
study. The scheduler holds jobs that exit unsuccessfully or exceed the wall-time
budget; holding releases their GPU allocation. Inspect the recorded error before
releasing or replacing a held job.

A Condor restart resumes the saved sampler and the **remaining number of
successful trials**, using the original `trial_budget.json` target. The worker
also resumes an interrupted trial with its original ID and parameters, as
explained under [Resuming a study](#resuming-a-study). It does not add the full
budget again or count the interruption as a failed attempt.

For a held job, inspect `status.json` and the trial logs, resolve the cause, and
use `condor_release <cluster-id>` to restart the **same submission**. A new
`--submit-condor` invocation intentionally requests an additional batch; it is
not the command for releasing an existing held job. Do not overlap submissions
for the same study. The worker does not automatically release or resubmit
failed jobs. Normal Condor eviction/restart uses the existing submission and
checkpoint; a hard kill can leave CSV exports stale, so use `--export-only`
to regenerate them from the database. Graceful interruption also exports the
completed trials before exiting.

The generated submit directives use the [HTCondor submit-file interface](https://htcondor.readthedocs.io/en/25.0/man-pages/condor_submit.html).
The preparation command validates them with the locally installed
`condor_submit -dry-run` before any real submission.

### Site example: Nikhef

The shipped `configs/optimization_allen.yaml` requests one L40S, 4 CPUs,
16 GiB RAM and EL9. These settings describe the deployment used for development;
choose a GPU compatible with your Allen build and size memory/disk requests for
your inputs and selected analyses.

`+UseOS = "el9"`, `+JobCategory = "medium"` (from `condor.job_category`) and the
GPU model expression are pool-specific. Nikhef requires a job category for
submission; `condor_submit -dry-run` does not check that scheduler policy.
Review these settings with your pool's requirements before using the template
elsewhere. If another pool requires unsupported submit directives or file
transfer, the current submission helper needs adaptation; use direct execution
on an allocated GPU worker in the meantime.

### Default assignment and membership

Allen and native PVFit always assign finite-score tracks to the closest seed
without a chi2 gate. Final member lists retain all assigned tracks belonging
to surviving fitted vertices, including zero Tukey weight tracks. Fit/refit
weights still use `max_chi2_tukey`. There is no assignment mode parameter.

Seeds with insufficient assigned support and failed fits remain rejected;
this does not add a global recovery pass after fitting. Metadata records the
unbounded assignment stage as `reco_max_track_seed_chi2 = inf`. Historical
finite-gate studies and their fronts retain their original meaning.

### Independent spatial reference

`execution.backend: allen_spatial` runs the spatial counterpart of the 4D
algorithm: a separate Allen sequence of `pv_spatial_prepare_tracks`, `_histo`,
`_peak`, `_assign_tracks`, `_fitter` and `_merge_vertices`, without time inputs.
The backend rejects a sequence that also contains the `pv_beamline_` (4D) or
`run3_` PV chain, or a spatial algorithm with a time property.
[configs/allen_spatial.yaml](../configs/allen_spatial.yaml) is a runtime
template only; supply the stack, its executable sequence JSON and the MDF
sample through the environment variables it names. No search template is
shipped: a spatial campaign needs its own search space, drawn from
`n_bins_z`, `smear_window_nbins`, `min_tracks_in_seed`,
`max_track_beamline_chi2_xy`, `max_track_z0_err`, `max_chi2_tukey` and
`min_chi2_dist_merge`.

`pvfit.optimize.spatial_metrics` scores the output with the same truth
denominator and claim rule as the 4D evaluation. Each surviving vertex counts
all its assigned input rows, including rows with zero Tukey weight, and the
scorer rejects rows shared between vertices. Condor submission accepts this
backend as it does `allen`.
