"""
Running and scoring parameter sets on many sites at once, and the archive of every evaluation.

Each worker process owns a copy of the cached preprocessing (config.work_dir(mapper)/wNN), held with a lock for
the worker's lifetime, so several studies can run at once without sharing a copy. A worker copies a site from the
cache (rsync) on first use and again whenever the cache is rebuilt.

Every (site, parameter set) evaluation is appended to the archive, results/<mapper>_evals.jsonl: the parameters, each
stage's metrics, the run time, the code versions and the fixed-settings fingerprint. Any table or figure can be
recomputed from it without running again.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import config, params, pipeline, progress, scoring, settings, sites

_SLOT: Path | None = None
_SLOT_LOCK = None


def _claim_slot(mapper: str) -> Path:
    """The first working copy no live process holds: an exclusive flock on wNN.lock, kept for the worker's
    lifetime (the OS drops it when the process dies)."""
    import fcntl
    global _SLOT_LOCK
    root = config.work_dir(mapper)
    root.mkdir(parents=True, exist_ok=True)
    for k in range(1000):
        f = open(root / f"w{k:02d}.lock", "a")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            continue
        _SLOT_LOCK = f
        return root / f"w{k:02d}"
    raise RuntimeError("no free working copy")


def _init_worker(mapper: str, settings_path: str, threads: int = 1) -> None:
    global _SLOT
    import sys
    import warnings
    # numba's threads, before anything imports numba: a forkserver child has the environment the fork server started
    # with, which an earlier Runner of this process may have set to another count
    for var in pipeline.NUMBA_THREAD_VARS:
        os.environ[var] = str(threads)
    if "numba" in sys.modules:               # imported by the fork server itself: as many as it allows
        import numba
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    progress.worker_init()                   # Ctrl-C is the main process's; exit when it does
    sys.stdout = open(os.devnull, "w")       # nencarta's progress display; errors come back in the records
    settings.use(settings_path)
    _SLOT = _claim_slot(mapper)
    _SLOT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    pipeline._quiet_nencarta()


def _sync_site(site: str, mapper: str) -> Path:
    """The worker's copy of a site, refreshed from the cache when missing or when the cache was rebuilt."""
    dst = _SLOT / site
    token = pipeline.cache_token(mapper) or "none"
    marker = dst / ".synced"
    if not (marker.exists() and marker.read_text() == token):
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "--delete", *[f"--exclude={e}" for e in pipeline.SYNC_EXCLUDES],
                        f"{config.cache_dir(mapper) / site}/", f"{dst}/"], check=True)
        marker.write_text(token)
    return dst


def _release_freed_memory() -> None:
    """Hand the memory the C library holds free, the last run's arrays, back to the system (ARC's
    release_freed_memory: malloc_trim on Linux; about 0.01 s)."""
    try:
        from arc import release_freed_memory
    except ImportError:
        return
    release_freed_memory()


def _reset_peak_memory() -> None:
    """Start the process's peak resident memory (VmHWM) again from its current size (Linux; else nothing)."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def _peak_memory_mb() -> float | None:
    """The process's peak resident memory since _reset_peak_memory, in MB (Linux; else None)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024)
    except OSError:
        pass
    return None


def run_site(task: tuple) -> dict:
    """Worker: run one site with one complete parameter set, then score it. Never raises: a failed site comes back
    with ok False and its error. keep: a folder to copy the site's flood maps into. The record also holds the run's
    seconds and its worker's peak memory in MB (peak_mb: the most the process held during the run, its imports and
    whatever it kept from earlier runs included)."""
    site, p, mapper, stages, keep = task
    _release_freed_memory()
    _reset_peak_memory()
    t0 = time.perf_counter()
    rec = {"site": site, "ok": False}
    try:
        _sync_site(site, mapper)
        expected = pipeline.run_in_folder(site, p, mapper, _SLOT, stages)
        rows = scoring.score_site(site, _SLOT / site, expected)
        rec["stages"] = [r["stage"] for r in rows]
        for m in scoring.KEPT_METRICS:
            rec[m] = [round(float(r[m]), 5) if np.isfinite(r[m]) else None for r in rows]
        for m in scoring.COUNTS:                      # None where the stage could not be scored
            rec[m] = [r.get(m) for r in rows]
        rec["ok"] = all(r["status"] == "ok" for r in rows)
        if not rec["ok"]:
            rec["error"] = "stages: " + ", ".join(f"{r['stage']}={r['status']}" for r in rows if r["status"] != "ok")
        if keep:
            dst = Path(keep) / site / "FloodMap"
            dst.mkdir(parents=True, exist_ok=True)
            for f in (_SLOT / site / "FloodMap").glob("*.tif"):
                shutil.copy2(f, dst / f.name)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:400]
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    rec["peak_mb"] = _peak_memory_mb()
    rec["slot"] = str(_SLOT)
    return rec


# --------------------------------------------------------------------------------------------------------------------
# The archive
# --------------------------------------------------------------------------------------------------------------------

def archive_path(mapper: str) -> Path:
    return config.results_path(f"{mapper}_evals.jsonl")


def read_archive(mapper: str) -> list[dict]:
    return progress.read_jsonl(archive_path(mapper))


def code_versions() -> dict[str, str]:
    """The commit of nencarta, ARC and curve2flood as installed, with '+' when the working tree has changes."""
    import importlib.util
    out = {}
    for name in ("nencarta", "arc", "curve2flood"):
        try:
            spec = importlib.util.find_spec(name)
            folder = Path(spec.origin).parent
            head = subprocess.run(["git", "-C", str(folder), "rev-parse", "--short", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(folder), "status", "--porcelain", "-uno"], capture_output=True,
                                   text=True).stdout.strip()
            out[name] = head + ("+" if dirty else "")
        except Exception:
            out[name] = "?"
    return out


class Archive:
    """Append-only JSONL of every evaluation."""

    def __init__(self, mapper: str):
        self.path = archive_path(mapper)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.code = code_versions()
        self.setup = settings.current().fingerprint(mapper)
        settings.current().snapshot(mapper)

    def add(self, method: str, tag: str, p: dict, rec: dict, stages_mode) -> None:
        row = {"method": method, "tag": tag, "time": time.time(), "stages_mode": stages_mode, "params": p,
               "code": self.code, "setup": self.setup, **{k: v for k, v in rec.items() if k != "slot"}}
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")


# --------------------------------------------------------------------------------------------------------------------
# The pool
# --------------------------------------------------------------------------------------------------------------------

class Runner:
    """A pool of workers, each with its own working copy. Evaluations of any (site, parameter set) can be submitted
    from several threads at once. Use it as a context manager, under ``if __name__ == "__main__":`` in a script
    (the workers start with forkserver)."""

    def __init__(self, mapper: str, workers: int | None = None, threads: int | None = None):
        """workers and numba threads per worker: config.parallel's for this DEM and mapper unless given."""
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        if mapper not in config.MAPPERS:
            raise ValueError(f"mapper must be one of {list(config.MAPPERS)}")
        self.mapper = mapper
        self.workers, self.threads = config.parallel(mapper, workers, threads)
        pipeline.worker_environment(self.threads)
        # A worker is replaced after config.WORKER_RUNS runs: the processes grow from run to run
        self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("forkserver"),
                                        initializer=_init_worker,
                                        initargs=(mapper, str(settings.current().path), self.threads),
                                        max_tasks_per_child=config.WORKER_RUNS)
        self.archive = Archive(mapper)
        self._checked: set[str] = set()
        self._inflight, self._inflight_lock = 0, threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        self.close(force=exc_type is not None)

    def check(self, site_list: list[str]) -> None:
        """Stop unless these sites' preprocessing was built with the current settings (checked once per site)."""
        todo = [s for s in site_list if s not in self._checked]
        if todo:
            pipeline.check_cache(self.mapper, todo)
            self._checked.update(todo)

    def submit(self, site: str, p: dict, stages: int | None = None, keep: Path | None = None):
        """A future of one site's record. p is completed with the settings file's defaults."""
        self.check([site])
        fut = self.pool.submit(run_site, (site, params.complete(p, self.mapper), self.mapper, stages,
                                          str(keep) if keep else None))
        with self._inflight_lock:
            self._inflight += 1
        fut.add_done_callback(self._finished)
        return fut

    def _finished(self, fut) -> None:
        with self._inflight_lock:
            self._inflight -= 1

    def evaluate(self, p: dict, site_list: list[str] | None = None, stages: int | None = None, method: str = "run",
                 tag: str = "", keep: Path | None = None, progress=None, archive: bool = True) -> dict[str, dict]:
        """Every site's record for one parameter set, archived under (method, tag) unless archive is False.
        progress(site, rec) is called as each site finishes."""
        site_list = site_list or sites.all_sites()
        self.check(site_list)
        p = params.complete(p, self.mapper)
        from concurrent.futures import as_completed
        futures = {self.submit(s, p, stages, keep): s for s in sites.largest_first(site_list)}
        recs = {}
        for fut in as_completed(futures):
            s = futures[fut]
            recs[s] = fut.result()
            if archive:
                self.archive.add(method, tag, p, recs[s], stages)
            if progress:
                progress(s, recs[s])
        return {s: recs[s] for s in site_list}

    def objective(self, p: dict, method: str, tag: str, site_list: list[str] | None = None) -> dict:
        """Every site (or the given ones) at every stage for one parameter set: scoring.objective of the records.
        Raises if every site failed."""
        site_list = site_list or sites.all_sites()
        recs = self.evaluate(p, site_list, None, method=method, tag=tag)
        out = scoring.objective(recs)
        if len(out["failed"]) == len(site_list):
            errors = sorted({recs[s].get("error", "") for s in site_list})[:3]
            raise RuntimeError(f"every site failed: {errors}")
        return out

    def close(self, force: bool = False):
        """Shut the pool down. force (Ctrl-C or an error): stop the workers now if they are still running something,
        abandoning those runs."""
        if force and self._inflight:
            try:
                self.pool.terminate_workers()
            except Exception:
                pass
        self.pool.shutdown(wait=True, cancel_futures=True)
