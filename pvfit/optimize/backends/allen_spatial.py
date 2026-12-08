"""Independent spatial counterpart of the 4D PV algorithm, without time inputs.

The backend edits private sequence JSONs. Search bounds are deliberately not
specified here: a spatial campaign needs its own approved search configuration.
"""

import copy
import json
import math

from ...allen import _instance
from .allen import AllenBackend, _path, _settings

ALGORITHMS = tuple(
    "pv_spatial_" + suffix
    for suffix in (
        "prepare_tracks",
        "histo",
        "peak",
        "assign_tracks",
        "fitter",
        "merge_vertices",
    )
)
SOURCES = {
    "n_bins_z": (("pv_spatial_histo", "Nbins_z"), ("pv_spatial_peak", "Nbins_z")),
    "smear_window_nbins": (("pv_spatial_histo", "smear_window_nbins"),),
    "min_tracks_in_seed": (("pv_spatial_peak", "pp_minTracks"),),
    "max_track_beamline_chi2_xy": (("pv_spatial_histo", "maxTrackBLChi2XY"),),
    "max_track_z0_err": (("pv_spatial_histo", "pp_maxTrackZ0Err"),),
    "max_chi2_tukey": (
        ("pv_spatial_fitter", "maxChi2Tukey"),
        ("pv_spatial_merge_vertices", "maxChi2Tukey"),
    ),
    "min_chi2_dist_merge": (("pv_spatial_merge_vertices", "minChi2Dist"),),
}
PARAMETER_TYPES = {
    name: "int" if name in {"n_bins_z", "smear_window_nbins"} else "float"
    for name in SOURCES
}
TIME_PROPERTIES = {
    "Nbins_t",
    "tmin",
    "tmax",
    "dt",
    "maxTrackSeedChi2XYT",
    "maxDeltaTConverged",
    "hit_time_resolution_ns",
    "dev_tpeaks_t",
    "dev_is_backward_t",
}


def _validate_value(name, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or (PARAMETER_TYPES[name] == "int" and not isinstance(value, int))
    ):
        raise ValueError(f"Invalid spatial parameter: {name}")
    if name == "n_bins_z" and value < 3:
        raise ValueError("Spatial peak finding needs at least three z bins")


def parameters_from_configuration(configuration):
    """Read only a complete, separate, timing-free spatial PV sequence."""
    configured = configuration.get("sequence", {}).get("configured_algorithms", [])
    if not configured or any(
        not isinstance(row, list) or len(row) != 3 for row in configured
    ):
        raise ValueError("Spatial PV needs a complete executable Allen sequence")
    active_names = [row[1] for row in configured]
    if any(
        name.startswith(("pv_beamline_", "run3_"))
        for name in [
            *configuration,
            *active_names,
            *(row[0].split("::")[-1] for row in configured),
        ]
    ):
        raise ValueError("Spatial sequence must not contain the 4D or Run3 PV chain")
    for algorithm in ALGORITHMS:
        properties = _instance(configuration, algorithm)
        instances = [
            name
            for name in active_names
            if name == algorithm or name.startswith(algorithm + "_")
        ]
        if len(instances) != 1:
            raise ValueError(f"Spatial sequence must execute one {algorithm}")
        active_type = next(row[0] for row in configured if row[1] == instances[0])
        if active_type.split("::")[-1] != algorithm + "_t":
            raise ValueError(
                f"Incorrect executable type for {algorithm}: {active_type}"
            )
        if TIME_PROPERTIES.intersection(properties):
            raise ValueError(f"Time properties are forbidden in {algorithm}")
    parameters = {}
    for name, consumers in SOURCES.items():
        values = [
            _instance(configuration, algorithm)[prop] for algorithm, prop in consumers
        ]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"Inconsistent spatial consumers: {name}")
        _validate_value(name, values[0])
        parameters[name] = values[0]
    histo, peak = (_instance(configuration, name) for name in ALGORITHMS[1:3])
    for name in ("zmin", "dz", "SMOG2_pp_separation"):
        if histo[name] != peak[name]:
            raise ValueError(f"Inconsistent spatial histo/peak {name}")
    if (
        not all(
            isinstance(histo[name], (int, float)) and math.isfinite(histo[name])
            for name in ("zmin", "zmax", "dz")
        )
        or histo["dz"] <= 0
        or not math.isclose(
            parameters["n_bins_z"] * histo["dz"],
            histo["zmax"] - histo["zmin"],
            rel_tol=1e-5,
        )
    ):
        raise ValueError("Invalid spatial histogram geometry")
    merge = _instance(configuration, "pv_spatial_merge_vertices")
    if merge.get("enable_monitor") is not True:
        raise ValueError("Spatial merge enable_monitor must be true for evaluation")
    # Fitter/refitter settings must agree even though these are not search knobs.
    fitter = _instance(configuration, "pv_spatial_fitter")
    for prop in ("maxFitIter", "maxDeltaZConverged"):
        if fitter.get(prop) != merge.get(prop):
            raise ValueError(f"Inconsistent spatial fitter/refitter {prop}")
    parameters.update(z_min=histo["zmin"], z_max=histo["zmax"], bin_size_z=histo["dz"])
    return parameters


def trial_sequence(base_cfg, sampled):
    paths, _ = _settings(base_cfg)
    configuration = copy.deepcopy(json.loads(_path(paths["sequence"]).read_text()))
    parameters_from_configuration(configuration)
    for name, value in sampled.items():
        if name not in SOURCES:
            raise ValueError(f"Unsupported spatial search parameter: {name}")
        _validate_value(name, value)
        for algorithm, prop in SOURCES[name]:
            _instance(configuration, algorithm)[prop] = value
    histo = _instance(configuration, "pv_spatial_histo")
    width = (histo["zmax"] - histo["zmin"]) / histo["Nbins_z"]
    for name in ("pv_spatial_histo", "pv_spatial_peak"):
        _instance(configuration, name)["dz"] = width
    parameters_from_configuration(configuration)
    return configuration


class AllenSpatialBackend(AllenBackend):
    name = "allen_spatial"
    analysis_method_name = "Allen independent spatial (without timing)"
    metrics_module = "pvfit.optimize.spatial_metrics"
    make_sequence = staticmethod(trial_sequence)

    def validate_search_space(self, search_space):
        for name, spec in search_space.items():
            if name not in PARAMETER_TYPES or spec["type"] != PARAMETER_TYPES[name]:
                raise ValueError(f"Unsupported spatial search parameter/type: {name}")
            for bound in ("low", "high"):
                _validate_value(name, spec[bound])

    def derived(self, sampled, base_cfg):
        p = parameters_from_configuration(self.make_sequence(base_cfg, sampled))
        return {
            "derived_bin_size_z": p["bin_size_z"],
            "derived_scaled_min_tracks_in_seed": p["min_tracks_in_seed"]
            * p["bin_size_z"]
            / 0.5,
        }
