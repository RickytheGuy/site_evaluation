"""
Where the data lives. Every model setting is in the settings file (settings.yaml, see settings.py).

The sites, cache and working copies can be moved with an environment variable (SITE_EVAL_SITES, SITE_EVAL_CACHE,
SITE_EVAL_WORK). The results folder is the settings file's (its top-level `results`); ``site-eval --results DIR``
replaces it for one command. Code reads these when it runs, so setting them at runtime works.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str, default: str) -> Path:
    return Path(os.environ.get(var, default)).expanduser()


#: The benchmark sites: <site>/{DEMs, flow_files, reference_warped, boundary_rasters, q_stage.json, streams.parquet}
SITES_ROOT = _env_path("SITE_EVAL_SITES", "~/fim_sites")
#: The cached preprocessing, one folder per mapper and DEM (``site-eval prepare`` builds it)
CACHE_ROOT = _env_path("SITE_EVAL_CACHE", "~/fim_sites_nencarta_v3")
#: Each worker's own copy of the cache
WORK_ROOT = _env_path("SITE_EVAL_WORK", "~/fim_sites_nencarta_v3_work")
#: numba's compiled functions, one folder per version of the model code (pipeline.numba_cache_dir)
NUMBA_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "site_evaluation" / "numba"
#: A results folder that replaces the settings file's (site-eval --results); None: the settings file's
RESULTS_OVERRIDE: Path | None = None

#: The cores this process may use: the most worker processes x threads a run of sites is given.
CORES = (os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()) or 1
#: The same, under its old name (it was the default number of workers until 2026-11-30)
WORKERS = CORES

#: Worker processes and numba threads per worker for each (DEM, mapper), measured on this machine 2026-11-30
#: (~/scripts/profiling/report.md, Ricky asked for the fastest choice per DEM and mapper). Every other pair gets
#: PARALLEL_DEFAULT. The runs are bound by memory bandwidth (i9-13900: 8 performance cores of 2 threads and 16
#: efficiency cores share two memory channels): past ~16 runs at once, a run only slows the others, so 32 workers were
#: no faster than 16 on 30 m DEMs and 20% slower on USGS kernel. Threads help only curve2flood's kernel spread (numba),
#: and only on fine DEMs, where it is most of a run; GDAL, polars and BLAS keep one thread (pipeline.worker_environment),
#: since GDAL's threaded decoding cost 20-25%. Against 32 workers x 1 thread, measured at the defaults:
#:   USGS kernel 8 x 4: screen-like 458 -> 215 s for 3 sets, calibration-like (3 sets in flight) 956 -> 397 s for 6;
#:   GEM15 kernel 16 x 2: screen 126 -> 174 sets/h, calibration 179 -> 130 s; GEM15 fldpln 16 x 1: 225 -> 254 sets/h;
#:   USGS fldpln 16 x 1: 120 -> 141 sets/h, calibration with iterative_spill 259 -> 226 s; 30 m DEMs 16 x 1: the same
#:   (FABDEM kernel 606 / 589 sets/h) or faster (FABDEM fldpln 698 -> 757), on half the memory.
#: The maps are bit-identical whatever the workers and threads.
PARALLEL: dict[tuple[str, str], tuple[int, int]] = {
    ("usgs", "kernel"): (8, 4),
    ("gem15", "kernel"): (16, 2),
}
PARALLEL_DEFAULT = (16, 1)
#: Numba threads per worker for every Runner instead of PARALLEL's (site-eval --threads); None: PARALLEL's
THREADS_OVERRIDE: int | None = None


def parallel(mapper: str, workers: int | None = None, threads: int | None = None) -> tuple[int, int]:
    """(worker processes, numba threads per worker) for a mapper on the current DEM: PARALLEL's, or PARALLEL_DEFAULT,
    never more workers than CORES. Given workers keep PARALLEL's threads, but no more than CORES spread over them (so
    --workers 32 on USGS kernel runs one thread each); given threads (or THREADS_OVERRIDE) are used as they are."""
    auto_workers, auto_threads = PARALLEL.get((dem(), mapper), PARALLEL_DEFAULT)
    workers = workers or min(auto_workers, CORES)
    threads = threads or THREADS_OVERRIDE or max(1, min(auto_threads, CORES // workers))
    return workers, threads


#: Site runs a worker does before a fresh process takes its place, a guard against workers that grow. In the USGS
#: screening of 2026-11-20 the median run peaked at 1.6 GB in the first 20 minutes and at 3.2 GB four hours later
#: (4.9 GB on Harrisburg), mostly because the memory runs freed stayed in the threads' malloc arenas, now two
#: (pipeline.worker_environment). With two, a site's peak still rose 7% over 8 parameter sets (16 workers, no
#: replacing). A fresh worker costs about 2.7 s; replacing them every 50 runs measured no slower than never
#: (2026-11-30: 73.8 s against 73.9 s for 972 runs on 32 workers).
WORKER_RUNS = 50

MAPPERS = {"fldpln": "Curve2Flood-FLDPLNpy", "kernel": "Curve2Flood-Kernel Weighted"}

#: The hold-out sites: HOLDOUT_COUNT drawn with this seed from every site, sorted by name
HOLDOUT_COUNT = 10
HOLDOUT_SEED = 12345

#: Each site's flow statistics, <site>/flow_files/FLOW_STATS_FILE: COMID, baseflow, bankfull and max (cms), for the
#: reaches its stage files carry. It replaced the merged reanalysis file (Ricky, 2026-11-10).
FLOW_STATS_FILE = "bm.csv"


def dem() -> str:
    """The DEM in use (the settings file's dem.name)."""
    from . import settings
    return settings.current().dem


def _folder(mapper: str) -> str:
    # FABDEM keeps the folder names it had before the settings file
    return mapper if dem() == "fabdem" else f"{mapper}_{dem()}"


def cache_dir(mapper: str) -> Path:
    return CACHE_ROOT / _folder(mapper)


def work_dir(mapper: str) -> Path:
    return WORK_ROOT / _folder(mapper)


def bathyflow_field(arc: dict) -> str:
    """The bm.csv column ARC cuts the channel to: bankfull when it keeps the channel below its banks
    (Bathy_Use_Banks), baseflow when the water surface is the DEM's (Ricky, 2026-11-10)."""
    return "bankfull" if arc.get("Bathy_Use_Banks") else "baseflow"


def results_root() -> Path:
    """The evaluation archives, optimization studies, screening studies, kept maps, site tables and figures: the
    settings file's results folder, unless --results replaces it."""
    from . import settings
    return RESULTS_OVERRIDE or settings.current().results


def results_path(*parts: str) -> Path:
    """A path under the current results folder (not created)."""
    return results_root().joinpath(*parts)
