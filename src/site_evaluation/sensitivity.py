"""
Which parameters to calibrate (``site-eval sensitivity``): a global screening of every candidate parameter, then a
test of whether the influential ones can be calibrated together.

Candidates (Settings.candidates): every argument in the settings file with a range or choices, and every switch
(true/false with an optimize field), that the mapper uses, except nencarta's (they shape the cached preprocessing) and
those marked ``screen: false`` (fixed beforehand, such as Standard_Step on physical grounds). Each is screened over its
range (a log range on the log scale).

1. Screening: the elementary effects method (Morris 1991) with μ* (Campolongo et al. 2007).
   r trajectories cross a grid of 4 levels per parameter. Each step of a trajectory moves one parameter by
   Δ = 2/3 of its range (a switch is flipped, a choice changes). A step's effect is the change in the objective, the
   mean MCC of the study's sites (by default the calibration sites), signed for a rise of the parameter. Per
   parameter: μ* = the mean |effect| (its influence), μ = the mean effect (its direction), σ = the effects' standard
   deviation (non-linearity and interactions), and a bootstrap 95% interval of μ* over the trajectories.
   The mean can hide a parameter that moves many sites, some up and some down. So each step's change at every site
   is kept too: "site μ*" is a site's mean |change| (averaged over the sites), with its own bootstrap interval, and
   "moved" is the number of sites a step changes by the threshold or more (up/down). Against a threshold (0.01 MCC by
   default: a smaller change is no change):
       influential         μ*'s interval lies above the threshold
       undecided           μ*'s interval straddles it: more trajectories (rounds, below)
       trades sites        μ*'s interval lies below it, site μ*'s above: the mean doesn't move, but the sites do,
                           both ways. Its value picks which sites do well, so it is set on physical grounds or tied
                           to what the sites it helps share, not fixed as if it changed nothing
       undecided (sites)   μ*'s interval lies below it, site μ*'s straddles it: more trajectories
       negligible          both intervals lie below it: fix the parameter at its default
   Fewer than MIN_EFFECTS effects leave a parameter undecided. A step taken while the setting a parameter depends on
   (its `when`) doesn't hold has no effect and is left out. The site effects (each site's μ and μ*) are saved to
   <study>_site_effects.csv.

   Rounds (more_trajectories). After the r full trajectories, the undecided parameters (either kind, or never
   active) get r more trajectories that move only them, and are classified again, until none is left or each has
   max_trajectories (60 by default). A round's trajectory starts at a random grid point of every parameter, like a
   full one, and the parameters it doesn't move stay there, so its effects are drawn as a full trajectory's are and
   pool with them; it costs len(undecided)+1 runs instead of k+1. Looking at the intervals after each round (up to
   three times by default) makes a wrong call somewhat likelier than 5% for a parameter whose μ* sits at the
   threshold, where either call changes little.

   Early stop (early_stop_rounds; --early-stop N, Ricky 2026-12-08). Of the r trajectories, only the first N move
   every parameter; the others are rounds of one trajectory each. Before each, a number or a choice among three or
   more whose μ* interval already lies above the threshold (influential: it will be calibrated whatever more
   trajectories show) stops being moved, so each later trajectory costs a run less per stopped parameter. Switches
   and two-way choices are always moved r times: their action also depends on whether one value is clearly better,
   which a few trajectories can show wrongly. Replayed on the 18 calib_1204 screens (from 5 trajectories, a check
   before each later one; ~/scripts/dems/screen_early_stop.py), no decision changed and the screens took 97% of the
   time; letting switches stop too saved up to 8% but changed up to 7 decisions.

2. Identifiability: the collinearity index of Brun et al. (2001), at a reference set (the settings file's defaults).
   Each influential or undecided number is moved ±step of its range. The change in every site's MCC at every stage,
   per unit of the range, is its sensitivity vector s_j; δ_j = RMS(s_j) is its importance. Parameters whose vectors
   are parallel, or whose vector is a combination of others', compensate each other: every n higher with every slope
   steeper gives the same maps. For a set K of unit-length vectors S̃_K, γ_K = 1 / sqrt(λ_min(S̃_Kᵀ S̃_K)). γ = 1 means
   independent effects; above γ_crit the data can't fix all of the set's values. Brun's critical range, 10-15, is
   for smooth outputs; MCC changes in steps as cells flip, which hides collinearity, so the default is 5 (below).
   The report gives
       - γ of the whole set and every combination with γ above γ_crit (an eigenvector of S̃ᵀS̃): moving those
         parameters together, in those proportions and signs, leaves every site's MCC nearly unchanged;
       - the identifiable subset: parameters added from the most important down (--prefer puts named ones first),
         each kept only if the subset's γ stays below γ_crit. A parameter left out is explained by those kept (R² and
         the main ones), so it is better fixed, or tied to them.
   A parameter whose move changes no site-stage MCC by 0.01 is too weak there to judge and is left out of γ. This
   test is local: it holds near the reference set.

   Positive control. slope_adjustment_factor multiplies every conveyance, so it gives exactly the maps of dividing
   every n by it: a structural duplicate. Every collinearity test also moves it
   and each n class, and reports how collinear the method finds it with the n values on these sites. On six test
   sites that was γ ≈ 6 (R² 0.97), not infinity: a set whose γ is near the control's is as confounded as an exact
   duplicate on this output, hence the default γ_crit of 5.

Switches and choices are screened but not tested for collinearity: an influential one is settled by comparing its
settings (site-eval optimize switches).

References
    Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. Technometrics 33(2),
        161-174.
    Campolongo, F., Cariboni, J., Saltelli, A. (2007). An effective screening design for sensitivity analysis of
        large models. Environmental Modelling & Software 22(10), 1509-1518.
    Brun, R., Reichert, P., Künsch, H. R. (2001). Practical identifiability analysis of large environmental
        simulation models. Water Resources Research 37(4), 1015-1030.
    Herman, J. D., Kollat, J. B., Reed, P. M., Wagener, T. (2013). Technical note: Method of Morris effectively
        reduces the computational demands of global sensitivity analysis for distributed watershed models. Hydrology
        and Earth System Sciences 17, 2893-2903.
    Pianosi, F. et al. (2016). Sensitivity analysis of environmental models: a systematic review with practical
        workflow. Environmental Modelling & Software 79, 214-232.

Every run is kept in results/sensitivity/<mapper>_<name>.jsonl, with each site's MCC, CSI, bias, recall and
precision and its contingency table (tp, tn, fp, fn) at every stage (scoring.KEPT_METRICS and COUNTS; studies
before 2026-11-24 kept only MCC). They are not in the
archive, which would grow by a row per site per run. Running the same study again resumes it, adds trajectories,
or only prints the report; the tables also go to CSV files beside it.
"""
from __future__ import annotations

import collections
import hashlib
import json
import queue
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, params, progress, scoring, settings

LEVELS = 4
DELTA = LEVELS / (2 * (LEVELS - 1))          # 2/3: a Morris step moves a parameter by this share of its range
MIN_EFFECTS = 5                              # fewer effects than this leave a parameter undecided
_HEADER_FIELDS = ("mapper", "dem", "names", "specs", "sites", "seed", "setup")


def study_path(mapper: str, name: str, suffix: str = ".jsonl") -> Path:
    return config.results_path("sensitivity", f"{mapper}_{name}{suffix}")


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _norm(obj):
    return json.loads(json.dumps(obj, default=str))


def _stamp() -> str:
    return time.strftime("%H:%M:%S")


def setup_fingerprint(mapper: str, specs: dict) -> str:
    """What every run of a study shares: the value of each argument that isn't screened, the DEM and its cell size."""
    S = settings.current()
    fixed = {k: S.default(k, mapper) for k, e in S.entries.items()
             if not e.is_from and k not in specs and S.applies(e, mapper)}
    return _hash({"fixed": fixed, "dem": S.dem, "cell_size": S.cell_size, "nominal": S.nominal_cell_size,
                  "flow_stats": config.FLOW_STATS_FILE})


def specs_of(header: dict) -> dict[str, settings.Spec]:
    return {k: settings.Spec(**v) for k, v in header["specs"].items()}


# --------------------------------------------------------------------------------------------------------------------
# Designs
# --------------------------------------------------------------------------------------------------------------------

def morris_design(names: list[str], r: int, seed: int, rnd: dict | None = None) -> list[dict]:
    """r Morris trajectories of len(names)+1 points on the unit cube. Trajectory t depends only on (seed, t), so a
    study can be extended with more trajectories.

    With rnd (a round, from Study.rounds), its trajectories instead: each starts at a random grid point of every
    parameter, as above, but steps only the round's parameters, so it takes len(rnd["names"])+1 points. The others
    stay at their random levels, so each effect is taken at a random point of the whole space, as in a full
    trajectory, and the two pool."""
    k = len(names)
    out = []
    if rnd is not None:
        n_round, moved = rnd["round"], np.array([names.index(n) for n in rnd["names"]])
        for t in range(rnd["trajectories"]):
            rng = np.random.default_rng([seed, 1000 + n_round, t])
            x = rng.integers(0, LEVELS, k) / (LEVELS - 1)
            pre = f"x{n_round}.{t}"
            out.append({"kind": "morris", "key": f"{pre}.0", "round": n_round, "traj": t, "step": 0,
                        "unit": x.round(6).tolist(), "moved": None, "sign": 0})
            for i, j in enumerate(rng.permutation(moved), 1):
                x = x.copy()
                sign = 1 if x[j] + DELTA <= 1 + 1e-9 else -1
                x[j] = x[j] + sign * DELTA
                out.append({"kind": "morris", "key": f"{pre}.{i}", "round": n_round, "traj": t, "step": i,
                            "unit": x.round(6).tolist(), "moved": names[int(j)], "sign": sign})
        return out
    for t in range(r):
        rng = np.random.default_rng([seed, t])
        x = rng.integers(0, LEVELS, k) / (LEVELS - 1)
        out.append({"kind": "morris", "key": f"m{t}.0", "traj": t, "step": 0, "unit": x.round(6).tolist(),
                    "moved": None, "sign": 0})
        for i, j in enumerate(rng.permutation(k), 1):
            x = x.copy()
            sign = 1 if x[j] + DELTA <= 1 + 1e-9 else -1
            x[j] = x[j] + sign * DELTA
            out.append({"kind": "morris", "key": f"m{t}.{i}", "traj": t, "step": i, "unit": x.round(6).tolist(),
                        "moved": names[int(j)], "sign": sign})
    return out


def local_design(ref: dict, names: list[str], specs: dict, mapper: str, step: float) -> tuple[list[dict], dict]:
    """The reference set, and each number moved up and down by step of its range (one side only at a bound; at
    least one whole number for an integer, one step for a number with a step). Also the names left out, with the
    reason."""
    rh = _hash({"ref": ref, "step": step})
    pts = [{"kind": "local", "key": f"L{rh}.base", "ref": rh, "moved": None, "params": ref}]
    skipped = {}
    for n in names:
        s = specs[n]
        if s.kind not in ("float", "int"):
            skipped[n] = "a switch or choice"
            continue
        if s.when and not params.active(ref, s.when, mapper):
            skipped[n] = f"unused at the reference (needs {settings.describe_when(s.when)})"
            continue
        u0 = float(params.to_unit(ref, mapper, [n], specs)[0])
        for sign in (1, -1):
            u = float(np.clip(u0 + sign * step, 0.0, 1.0))
            if abs(u - u0) < 1e-9:
                continue
            v = params.from_unit([u], mapper, [n], specs)[n]
            grain = s.step or (1 if s.kind == "int" else None)
            if grain:
                if v == ref[n]:
                    v = type(v)(np.clip(ref[n] + sign * grain, s.low, s.high))
                if v == ref[n]:
                    continue
            pts.append({"kind": "local", "key": f"L{rh}.{n}{'+' if sign > 0 else '-'}", "ref": rh, "moved": n,
                        "sign": sign, "unit": float(params.to_unit({n: v}, mapper, [n], specs)[0]), "u0": u0,
                        "params": {**ref, n: v}})
    return pts, skipped


# --------------------------------------------------------------------------------------------------------------------
# A study on disk
# --------------------------------------------------------------------------------------------------------------------

class Study:
    """A study's runs: results/sensitivity/<mapper>_<name>.jsonl, a header line, then one line per parameter set."""

    def __init__(self, mapper: str, name: str, header: dict | None = None):
        self.mapper, self.name = mapper, name
        self.path = study_path(mapper, name)
        self.rows: dict[str, dict] = {}
        self.header = None
        if self.path.exists():
            lines = progress.read_jsonl(self.path, repair=header is not None)   # repair only to append
            self.header = lines[0]
            self.rows = {r["key"]: r for r in lines[1:]}
        if header is not None:
            if self.header is None:
                self.header = _norm(header)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "w") as f:
                    f.write(json.dumps(self.header) + "\n")
            else:
                diff = [k for k in _HEADER_FIELDS if _norm(header.get(k)) != self.header.get(k)]
                if diff:
                    raise SystemExit(f"study {name!r} ({self.path}) was run with other {', '.join(diff)}: rerun "
                                     f"it as it was, or use another --name")
        if self.header is None:
            raise SystemExit(f"no study {self.path}")
        self.names: list[str] = self.header["names"]
        self.specs = specs_of(self.header)
        self.sites: list[str] = self.header["sites"]

    def run(self, points: list[dict], workers: int | None, log=print, desc: str = "runs") -> None:
        """Run the points not run yet, keeping every worker busy: whenever fewer than two site runs per worker are
        waiting or running, the next point's sites go in, largest DEM first. A point held up by one slow site so
        doesn't leave the other workers idle, and the number of points in flight isn't capped. Each point is saved as
        soon as all its sites have run, so a stopped study continues where it stopped. The first Ctrl-C starts no new
        point and lets those in flight finish; a second stops at once."""
        todo = [pt for pt in points if pt["key"] not in self.rows]
        if not todo:
            return
        from . import sites
        from .runner import Runner
        order = sites.largest_first(self.sites)
        log(f"[{_stamp()}] {len(todo)} runs of {len(self.sites)} sites ({len(points) - len(todo)} done before)")
        with Runner(self.mapper, workers) as runner, progress.Progress(len(todo), desc, "run", log) as bar:
            bar.write(f"[{_stamp()}] {runner.workers} workers x {runner.threads} numba threads")
            before = next((r["code"] for r in reversed(self.rows.values()) if r.get("code")), None)
            if before and before != runner.archive.code:
                changed = ", ".join(f"{k} {before.get(k)} -> {v}" for k, v in runner.archive.code.items()
                                    if before.get(k) != v)
                bar.write(f"note: the model code changed since the last saved run ({changed}); an effect between "
                          "runs on either side of the change includes whatever the change did to the maps")
            ended = queue.SimpleQueue()                 # a point's key each time one of its site runs ends
            waiting = collections.deque(todo)
            live: dict[str, dict] = {}                  # key -> {"pt", "futs": {site: future}, "left": site runs}
            unfinished = 0                              # site runs submitted and not yet ended
            limit = 2 * runner.workers

            def feed() -> None:
                nonlocal unfinished
                while waiting and unfinished < limit:
                    pt = waiting.popleft()
                    entry = {"pt": pt, "futs": {}, "left": len(order)}
                    live[pt["key"]] = entry
                    unfinished += len(order)
                    for site in order:
                        fut = runner.submit(site, pt["params"])
                        fut.add_done_callback(lambda _f, key=pt["key"]: ended.put(key))
                        entry["futs"][site] = fut

            def save(entry: dict) -> None:
                pt = entry["pt"]
                recs = {site: entry["futs"][site].result() for site in self.sites}
                if not any(r.get("ok") for r in recs.values()):
                    errors = sorted({r.get("error", "") for r in recs.values()})[:3]
                    raise RuntimeError(f"every site failed at {pt['key']}: {errors}")
                scores = {site: scoring.site_score(r) for site, r in recs.items()}
                row = {**pt, "value": float(np.mean(list(scores.values()))),
                       "sites": {site: round(v, 6) for site, v in scores.items()},
                       **{m: {site: r.get(m) or [] for site, r in recs.items()} for m in [*scoring.KEPT_METRICS, *scoring.COUNTS]},
                       "stages": {site: r.get("stages") or [] for site, r in recs.items()},
                       "seconds": {site: r.get("seconds") for site, r in recs.items()},
                       "peak_mb": {site: r.get("peak_mb") for site, r in recs.items()},
                       "failed": [site for site, r in recs.items() if not r.get("ok")], "time": time.time(),
                       "code": runner.archive.code}
                with open(self.path, "a") as f:
                    f.write(json.dumps(row, default=float) + "\n")
                self.rows[pt["key"]] = row
                bar.update(postfix=f"{len(live)} in flight")

            def next_end() -> None:
                """Wait for a site run to end; save its point once all the point's sites have run."""
                nonlocal unfinished
                while True:
                    try:
                        key = ended.get(timeout=1.0)    # a timeout, so Ctrl-C is seen at once
                        break
                    except queue.Empty:
                        continue
                unfinished -= 1
                entry = live[key]
                entry["left"] -= 1
                if entry["left"] == 0:
                    del live[key]
                    save(entry)

            try:
                while waiting or live:
                    feed()
                    next_end()
            except KeyboardInterrupt:
                waiting.clear()
                if live:
                    bar.write(f"Stopping: finishing the {len(live)} runs in flight (Ctrl-C again to stop now)")
                    try:
                        while live:
                            next_end()
                    except KeyboardInterrupt:
                        pass
                done = sum(pt["key"] in self.rows for pt in points)
                bar.write(f"Stopped: {done} of {len(points)} runs are saved in {self.path}. The same command "
                          "continues from there.")
                raise

    def failures(self) -> int:
        return sum(len(r.get("failed", [])) for r in self.rows.values())

    def rounds(self) -> list[dict]:
        """The rounds of more trajectories planned so far, in order: round, names, trajectories."""
        return sorted((r for r in self.rows.values() if r["kind"] == "round"), key=lambda r: r["round"])

    def add_round(self, names: list[str], trajectories: int, early: bool = False) -> dict:
        """Plan a round (saved before it runs, so a stopped round continues with the same parameters). early: one of
        early_stop_rounds' (the parameters still moved), not a round for the undecided."""
        n = len(self.rounds()) + 1
        row = {"kind": "round", "key": f"round{n}", "round": n, "names": names, "trajectories": trajectories,
               "time": time.time(), **({"early": True} if early else {})}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.rows[row["key"]] = row
        return row


# --------------------------------------------------------------------------------------------------------------------
# 1. Screening
# --------------------------------------------------------------------------------------------------------------------

def _trajectories(study: Study) -> list[tuple[str, list[str]]]:
    """Each trajectory's label and keys: the full ones (m<t>.<i>), then each round's (x<round>.<t>.<i>)."""
    k = len(study.names)
    full = sorted({r["traj"] for r in study.rows.values() if r["kind"] == "morris" and not r.get("round")})
    out = [(f"m{t}", [f"m{t}.{i}" for i in range(k + 1)]) for t in full]
    for rd in study.rounds():
        out += [(f"x{rd['round']}.{t}", [f"x{rd['round']}.{t}.{i}" for i in range(len(rd["names"]) + 1)])
                for t in range(rd["trajectories"])]
    return out


def morris_effects(study: Study) -> pd.DataFrame:
    """One row per elementary effect of the complete trajectories (full ones and rounds'): traj, name, effect (the
    objective's change for a rise of Δ), change (its change from the step before, unsigned), v_from and v_to (the
    parameter's value before and after the step), and each site's change in score."""
    out = []
    for label, keys in _trajectories(study):
        steps = [study.rows.get(key) for key in keys]
        if any(s is None for s in steps):
            continue
        for prev, cur in zip(steps, steps[1:]):
            n = cur["moved"]
            spec = study.specs[n]
            if spec.when and not params.active(prev["params"], spec.when, study.mapper):
                continue
            sign = cur["sign"]
            out.append({"traj": label, "name": n, "effect": sign * (cur["value"] - prev["value"]),
                        "change": cur["value"] - prev["value"], "v_from": prev["params"].get(n),
                        "v_to": cur["params"].get(n),
                        **{s: sign * (cur["sites"][s] - prev["sites"][s]) for s in study.sites}})
    return pd.DataFrame(out)


def switch_direction(e: pd.DataFrame, spec: settings.Spec, threshold: float, rng: np.random.Generator,
                     n_boot: int = 2000) -> dict | None:
    """For a switch, or a choice between two values: which value is better, from every flip in e (morris_effects'
    rows for it). Each flip is read as MCC(a) - MCC(b), a being True (a switch) or the first choice; its mean, a
    bootstrap 95% interval of the mean, and the share of flips that agree with the mean's sign. The flips are taken at
    random points of the whole space, like every effect here. clear: the interval lies beyond the threshold, so the
    other value is never better by the threshold (Ricky, 2026-11-30: such a switch is fixed at its better value).
    None for numbers, choices among more than two values, and parameters with no flips."""
    if len(e) == 0 or not (spec.kind == "bool" or (spec.kind == "choice" and len(spec.choices) == 2)):
        return None
    a = True if spec.kind == "bool" else spec.choices[0]
    b = False if spec.kind == "bool" else spec.choices[1]
    to_a = np.array([v == a for v in e["v_to"]])
    d = np.where(to_a, e["change"].to_numpy(float), -e["change"].to_numpy(float))
    m = d.mean()
    lo, hi = np.percentile(d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1), [2.5, 97.5])
    fav, other = (a, b) if m >= 0 else (b, a)
    if m < 0:
        m, lo, hi = -m, -hi, -lo
    return {"favours": fav, "over": other, "favour_effect": float(m), "favour_ci_low": float(lo),
            "favour_ci_high": float(hi), "favour_agree": float(np.mean(np.sign(d) == np.sign(d.mean()))),
            "clear": bool(lo >= threshold)}


def complete_trajectories(study: Study) -> int:
    """The number of complete full trajectories (those that move every parameter)."""
    k = len(study.names)
    trajs = {r["traj"] for r in study.rows.values() if r["kind"] == "morris" and not r.get("round")}
    return sum(all(f"m{t}.{i}" in study.rows for i in range(k + 1)) for t in trajs)


def trajectory_counts(study: Study) -> dict[str, int]:
    """Per parameter: the complete trajectories that move it, full ones and rounds' together."""
    counts = dict.fromkeys(study.names, complete_trajectories(study))
    for rd in study.rounds():
        done = sum(all(f"x{rd['round']}.{t}.{i}" in study.rows for i in range(len(rd["names"]) + 1))
                   for t in range(rd["trajectories"]))
        for n in rd["names"]:
            counts[n] += done
    return counts


NEEDS_MORE = ("undecided", "undecided (sites)", "never active")


def two_way(spec: settings.Spec) -> bool:
    """A switch, or a choice between two values: its action may be to fix it at the clearly better one."""
    return spec.kind == "bool" or (spec.kind == "choice" and len(spec.choices) == 2)


def _run_rounds(study: Study, specs: dict, mapper: str, workers: int | None, log=print) -> None:
    """Run every round planned so far (one stopped part way continues; finished ones cost nothing)."""
    for rd in study.rounds():
        pts = morris_design(study.names, 0, study.header["seed"], rd)
        for pt in pts:
            pt["params"] = params.from_unit(pt["unit"], mapper, study.names, specs)
        study.run(pts, workers, log, f"round {rd['round']}")


def early_stop_rounds(study: Study, specs: dict, mapper: str, r: int, threshold: float, workers: int | None,
                      log=print) -> None:
    """After the full trajectories, the rest of the r as rounds of one trajectory each, every one moving the
    parameters still moved by the last (all of them at first) but those now decided influential: a number or a choice
    among three or more whose μ* interval lies above the threshold (see the module's Early stop). A parameter stopped
    stays stopped, also when the study is resumed (the rounds keep which were moved)."""
    while True:
        _run_rounds(study, specs, mapper, workers, log)
        early = [rd for rd in study.rounds() if rd.get("early")]
        moving = list(early[-1]["names"]) if early else list(study.names)
        counts = trajectory_counts(study)
        done = min(counts[n] for n in moving) if moving else r
        if done >= r:
            return
        df = screening_table(study, threshold)
        decided = set(df.loc[(df["class"] == "influential") & (df["ci_low"] >= threshold), "parameter"])
        stop = [n for n in moving if n in decided and not two_way(specs[n])]
        keep = [n for n in moving if n not in stop]
        if stop:
            log(f"[{_stamp()}] early stop after {done} trajectories: {', '.join(stop)} influential (μ* interval above "
                f"{threshold}), moved no more")
        if not keep:
            return
        rd = study.add_round(keep, 1, early=True)
        log(f"[{_stamp()}] round {rd['round']}: trajectory {done + 1} of {r}, moving {len(keep)} of "
            f"{len(study.names)} ({len(keep) + 1} runs)")


def more_trajectories(study: Study, specs: dict, mapper: str, r: int, max_trajectories: int, threshold: float,
                      workers: int | None, log=print) -> None:
    """Rounds of more trajectories for the parameters that need them: run the rounds planned before (a stopped one
    continues), then, while some parameter is undecided (on the mean or the sites) or never active, and moved by
    fewer than max_trajectories trajectories, plan another round of r trajectories (fewer near the cap) that moves
    only those parameters, run it, and classify again. A parameter's class only changes when it is moved again, so a
    decided one stays decided."""
    while True:
        _run_rounds(study, specs, mapper, workers, log)
        counts = trajectory_counts(study)
        df = screening_table(study, threshold)
        need = set(df.loc[df["class"].isin(NEEDS_MORE), "parameter"])
        need = [n for n in study.names if n in need and counts[n] < max_trajectories]
        if not need:
            return
        size = min(r, max_trajectories - max(counts[n] for n in need))
        rd = study.add_round(need, size)
        log(f"[{_stamp()}] round {rd['round']}: {size} more trajectories ({size * (len(need) + 1)} runs) for "
            f"{len(need)} undecided: {', '.join(need)}")


def classify(n: int, mean_ci: tuple[float, float], site_ci: tuple[float, float], threshold: float) -> str:
    """A candidate's class from the 95% intervals of μ* (the sites' mean MCC) and of site μ* (a site's MCC). The mean
    decides first; only a parameter whose effect on the mean is negligible is judged on the sites, so that one which
    moves sites both ways, cancelling in the mean, isn't fixed as if it changed nothing."""
    if n < MIN_EFFECTS:
        return "undecided"
    if mean_ci[0] >= threshold:
        return "influential"
    if mean_ci[1] >= threshold:
        return "undecided"
    if site_ci[0] >= threshold:
        return "trades sites"
    return "negligible" if site_ci[1] < threshold else "undecided (sites)"


def screening_table(study: Study, threshold: float = 0.01, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per candidate: μ*, its bootstrap 95% interval, μ, σ; site μ* (a site's mean |change|) and its interval; the
    number of sites a step moves by the threshold or more (up, down); the site it moves most; the number of effects;
    and its class (classify). For a switch (or a two-way choice), the value it favours (switch_direction). Then what
    to do with it (action; Ricky, 2026-11-23 and 2026-11-30): "calibrate" every candidate but the negligible, except a
    switch clearly better one way, which is fixed at that value: "default" when that is its value in the settings
    file already (set_to names it), "change" when the value must be changed to set_to. Negligible and never-active
    ones: "default". Every one stays a screening candidate. Sorted by μ*."""
    eff = morris_effects(study)
    rng = np.random.default_rng(seed)
    rng_switch = np.random.default_rng(seed + 1)     # its own draws, so the classes don't depend on it
    try:
        S = settings.current()
    except Exception:                                # noqa: BLE001 - no settings file loaded: no defaults to compare
        S = None
    rows = []
    for n in study.names:
        spec = study.specs[n]
        e = eff[eff["name"] == n] if len(eff) else eff
        default = S.default(n, study.mapper) if S is not None and n in S.entries else None
        base = {"parameter": n, "kind": spec.kind + (f" (when {settings.describe_when(spec.when)})" if spec.when else ""),
                "n": len(e), "default": default}
        if len(e) == 0:
            rows.append({**base, "class": "never active", "action": "default"})
            continue
        d = e["effect"].to_numpy(float)
        a = np.abs(d)
        D = e[study.sites].to_numpy(float)           # each step's signed change at each site
        m = np.nanmean(np.abs(D), axis=1)            # each step's mean |site change|
        idx = rng.integers(0, len(a), (n_boot, len(a)))
        lo, hi = np.percentile(a[idx].mean(axis=1), [2.5, 97.5])
        slo, shi = np.percentile(m[idx].mean(axis=1), [2.5, 97.5])
        per_site = e[study.sites].abs().mean(axis=0)
        cls = classify(len(a), (lo, hi), (slo, shi), threshold)
        sw = switch_direction(e, spec, threshold, rng_switch, n_boot) or {}
        if cls == "negligible":
            action, set_to = "default", None
        elif sw.get("clear"):
            set_to = sw["favours"]
            action = "default" if default is not None and default == set_to else "change"
        else:
            action, set_to = "calibrate", None
        rows.append({**base, "mu_star": a.mean(), "ci_low": lo, "ci_high": hi, "mu": d.mean(),
                     "sigma": d.std(ddof=1) if len(d) > 1 else np.nan, "site_mu_star": float(per_site.mean()),
                     "site_ci_low": slo, "site_ci_high": shi,
                     "sites_moved": float((np.abs(D) >= threshold).sum(axis=1).mean()),
                     "sites_up": float((D >= threshold).sum(axis=1).mean()),
                     "sites_down": float((D <= -threshold).sum(axis=1).mean()),
                     "top_site": per_site.idxmax(), "top_site_mu_star": float(per_site.max()),
                     "class": cls, **{k: v for k, v in sw.items() if k not in ("clear",)},
                     "action": action, "set_to": set_to})
    df = pd.DataFrame(rows)
    return df.sort_values("mu_star", ascending=False, na_position="last").reset_index(drop=True)


def action_text(x) -> str:
    """A screening row's action, for the printout."""
    a = x.get("action")
    if a == "calibrate":
        return "calibrate"
    if a == "change":
        return f"change to {x['set_to']}, fix"
    if x.get("set_to") is not None and x.get("set_to") == x.get("set_to"):     # a clear switch already at its value
        return f"fix at default ({x['set_to']})"
    return "leave default"


def _switch_note(x, digits: int) -> str:
    return (f"{x['favours']} over {x['over']} by {_f(x['favour_effect'], digits)} "
            f"[{_f(x['favour_ci_low'], digits)}, {_f(x['favour_ci_high'], digits)}]")


def site_effects(study: Study) -> pd.DataFrame:
    """Per candidate and site: the number of effects, the mean signed change in the site's MCC for a rise of the
    parameter (μ) and the mean |change| (μ*). Which sites a parameter helps and hurts."""
    eff = morris_effects(study)
    if not len(eff):
        return pd.DataFrame(columns=["parameter", "site", "n", "mu", "mu_star"])
    g = eff.groupby("name", sort=False)[study.sites]
    mu = g.mean().stack().rename("mu")
    mu_star = eff[study.sites].abs().groupby(eff["name"], sort=False).mean().stack().rename("mu_star")
    n = g.count().stack().rename("n")
    out = pd.concat([n, mu, mu_star], axis=1).reset_index()
    out.columns = ["parameter", "site", "n", "mu", "mu_star"]
    return out


# --------------------------------------------------------------------------------------------------------------------
# 2. Identifiability
# --------------------------------------------------------------------------------------------------------------------

def _outputs(study: Study, base: dict) -> list[tuple[str, str]]:
    return [(s, st) for s in study.sites for st in base["stages"].get(s, [])]


def _vector(row: dict, keys: list[tuple[str, str]]) -> np.ndarray:
    look = {}
    for s, stages in row["stages"].items():
        for st, v in zip(stages, row["mcc"][s]):
            look[(s, st)] = 0.0 if v is None else float(v)
    return np.array([look.get(k, 0.0) for k in keys])


def _gamma(G: np.ndarray, idx: list[int]) -> float:
    lam = np.linalg.eigvalsh(G[np.ix_(idx, idx)])[0]
    return float(1.0 / np.sqrt(max(lam, 1e-12)))


def identifiability(study: Study, ref_hash: str, names: list[str], gamma_crit: float = 5.0,
                    prefer: list[str] | None = None) -> dict:
    """Brun's analysis from a study's local runs at one reference set."""
    base = study.rows.get(f"L{ref_hash}.base")
    if base is None:
        raise ValueError("the reference set hasn't been run")
    keys = _outputs(study, base)
    y0, v0 = _vector(base, keys), base["value"]
    cols, used, table = [], [], []
    for n in names:
        up, dn = study.rows.get(f"L{ref_hash}.{n}+"), study.rows.get(f"L{ref_hash}.{n}-")
        if up is None and dn is None:
            continue
        u0 = (up or dn)["u0"]
        yu, vu, uu = (_vector(up, keys), up["value"], up["unit"]) if up else (y0, v0, u0)
        yd, vd, ud = (_vector(dn, keys), dn["value"], dn["unit"]) if dn else (y0, v0, u0)
        s = (yu - yd) / (uu - ud)
        cols.append(s)
        used.append(n)
        table.append({"parameter": n, "delta": float(np.sqrt(np.mean(s ** 2))), "d_objective": (vu - vd) / (uu - ud),
                      "outputs_moved": int(np.sum(np.abs(yu - yd) >= 0.01))})
    out = {"outputs": len(keys), "table": pd.DataFrame(table), "combos": [], "selected": [], "left_out": {},
           "no_effect": [], "gamma_all": np.nan, "cos": None}
    if not used:
        return out
    S = np.column_stack(cols)
    norms = np.linalg.norm(S, axis=0)
    moved = [r["outputs_moved"] for r in table]
    live = [i for i in range(len(used)) if norms[i] > 1e-12 and moved[i] > 0]
    out["no_effect"] = [used[i] for i in range(len(used)) if i not in live]
    lnames = [used[i] for i in live]
    if not lnames:
        return out
    St = S[:, live] / norms[live]
    G = St.T @ St
    out["cos"] = pd.DataFrame(G, index=lnames, columns=lnames)
    out["gamma_all"] = _gamma(G, list(range(len(lnames))))
    lam, V = np.linalg.eigh(G)
    for i, l in enumerate(lam):
        g = 1.0 / np.sqrt(max(l, 1e-12))
        if g < gamma_crit:
            continue
        v = V[:, i] * (np.sign(V[np.argmax(np.abs(V[:, i])), i]) or 1.0)
        out["combos"].append((float(g), [(lnames[j], float(v[j])) for j in np.argsort(-np.abs(v)) if abs(v[j]) >= 0.2]))
    delta = dict(zip(out["table"]["parameter"], out["table"]["delta"]))
    first = [p for p in (prefer or []) if p in lnames]
    order = first + sorted([p for p in lnames if p not in first], key=lambda p: -delta[p])
    sel: list[int] = []
    for n in order:
        j = lnames.index(n)
        g = _gamma(G, sel + [j])
        if g < gamma_crit:
            sel.append(j)
            continue
        A = St[:, sel]
        beta, *_ = np.linalg.lstsq(A, St[:, j], rcond=None)
        r2 = float(1.0 - np.sum((St[:, j] - A @ beta) ** 2))
        by = sorted(zip([lnames[i] for i in sel], beta), key=lambda t: -abs(t[1]))[:3]
        out["left_out"][n] = {"gamma": g, "r2": r2, "by": [(b, float(c)) for b, c in by]}
    out["selected"] = [lnames[i] for i in sel]
    out["gamma_selected"] = _gamma(G, sel) if sel else np.nan
    t = out["table"]
    vif = np.diag(np.linalg.pinv(G))           # 1 / (1 - R²) of each vector regressed on all the others
    t["r2_with_rest"] = [float(1.0 - 1.0 / max(vif[lnames.index(p)], 1.0)) if p in lnames else np.nan
                         for p in t["parameter"]]
    t["decision"] = ["too weak here" if p in out["no_effect"] else "calibrate" if p in out["selected"]
                     else "left out" for p in t["parameter"]]
    out["table"] = t.sort_values("delta", ascending=False).reset_index(drop=True)
    return out


# --------------------------------------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------------------------------------

def _f(v, digits: int) -> str:
    return "—" if v is None or v != v else f"{v:.{digits}f}"


def print_screening(df: pd.DataFrame, study: Study, threshold: float, digits: int) -> None:
    r = complete_trajectories(study)
    k = len(study.names)
    print(f"\nScreening: {study.mapper} on {study.header['dem']}, {len(study.sites)} sites, {k} parameters, {r} Morris "
          f"trajectories ({r * (k + 1)} runs)")
    early = [rd for rd in study.rounds() if rd.get("early")]
    if early:
        moving, stops = list(study.names), []
        for i, rd in enumerate(early):
            stops += [f"{n} after {r + i}" for n in moving if n not in rd["names"]]
            moving = rd["names"]
        print(f"  then {len(early)} more one at a time with the early stop "
              f"({sum(len(rd['names']) + 1 for rd in early)} runs); moved no more once influential: "
              f"{', '.join(stops) or 'none'}")
    for rd in study.rounds():
        if not rd.get("early"):
            print(f"  round {rd['round']}: {rd['trajectories']} more trajectories of the {len(rd['names'])} that "
                  f"needed them ({rd['trajectories'] * (len(rd['names']) + 1)} runs)")
    print(f"effect = change in the sites' mean MCC when a parameter rises by 2/3 of its range (a switch: turned on); "
          f"threshold {threshold}")
    print(f"site μ* = a site's mean |change in MCC|; moved = sites a step changes by {threshold} or more (up/down), "
          f"of {len(study.sites)}")
    w = max(len(n) for n in df["parameter"])
    acts = {i: action_text(x) for i, x in df.iterrows()}
    wa = max([len("action")] + [len(a) for a in acts.values()])
    print(f"{'parameter':<{w}}  {'μ*':>6}  {'95% interval':>14}  {'μ':>6}  {'σ':>6}  {'site μ*':>7}  "
          f"{'site interval':>14}  {'moved (up/dn)':>13}  {'n':>3}  {'class':<17}  {'action':<{wa}}  most moved site")
    for i, x in df.iterrows():
        if x["class"] == "never active":
            print(f"{x['parameter']:<{w}}  {'':>6}  {'':>14}  {'':>6}  {'':>6}  {'':>7}  {'':>14}  {'':>13}  {0:>3}  "
                  f"{'never active':<17}  {acts[i]:<{wa}}  ({x['kind']})")
            continue
        ci = f"[{_f(x['ci_low'], digits)}, {_f(x['ci_high'], digits)}]"
        sci = f"[{_f(x['site_ci_low'], digits)}, {_f(x['site_ci_high'], digits)}]"
        c = lambda v: "<1" if 0 < v < 0.5 else f"{v:.0f}"      # a mean count per step
        moved = f"{c(x['sites_moved'])} ({c(x['sites_up'])}/{c(x['sites_down'])})"
        top = f"{x['top_site'][:34]} ({_f(x['top_site_mu_star'], digits)})"
        print(f"{x['parameter']:<{w}}  {_f(x['mu_star'], digits):>6}  {ci:>14}  {_f(x['mu'], digits):>6}  "
              f"{_f(x['sigma'], digits):>6}  {_f(x['site_mu_star'], digits):>7}  {sci:>14}  {moved:>13}  "
              f"{x['n']:>3}  {x['class']:<17}  {acts[i]:<{wa}}  {top}")
    sw = df[df["favours"].notna()] if "favours" in df else df.iloc[0:0]
    if len(sw):
        print(f"\nSwitches and two-way choices: the better value, by how much (mean MCC, with its 95% interval) and the "
              f"share of flips that agree; clearly better = interval above {threshold}")
        for _, x in sw.iterrows():
            print(f"  {x['parameter']:<{w}}  {_switch_note(x, digits):<40}  agree {x['favour_agree']:.0%}"
                  + ("   clearly better" if x["favour_ci_low"] >= threshold else ""))


def print_identifiability(res: dict, ref_desc: str, step: float, gamma_crit: float, skipped: dict,
                          digits: int) -> None:
    t = res["table"]
    print(f"\nIdentifiability at {ref_desc}: each number ±{step:g} of its range; {res['outputs']} outputs "
          f"(site × stage MCC)")
    if len(t) == 0:
        print("  nothing to test")
        return
    w = max(len(n) for n in t["parameter"])
    print(f"{'parameter':<{w}}  {'δ':>6}  {'∂obj':>6}  {'moved':>5}  {'R² rest':>7}  decision")
    for _, x in t.iterrows():
        print(f"{x['parameter']:<{w}}  {_f(x['delta'], digits):>6}  {_f(x['d_objective'], digits):>6}  "
              f"{x['outputs_moved']:>5}  {_f(x.get('r2_with_rest'), 2):>7}  {x['decision']}")
    print("δ: RMS change of the site × stage MCCs per unit of range; ∂obj: the objective's change per unit of range; "
          "moved: site-stages whose MCC the move changes by 0.01 or more (none: too weak here to judge); R² rest: "
          "the share of its effect the others can reproduce")
    for n, why in skipped.items():
        print(f"  {n}: not tested ({why})")
    print(f"\ncollinearity index of the {len(t) - len(res['no_effect'])} judged: γ = {_f(res['gamma_all'], 1)} "
          f"(identifiable below {gamma_crit:g})")
    if res["combos"]:
        print("combinations that compensate (moving them together this way leaves every site's MCC nearly unchanged):")
        for g, loads in sorted(res["combos"], key=lambda c: -c[0]):
            print(f"  γ {g:5.1f}:  " + "  ".join(f"{v:+.2f} {n}" for n, v in loads))
    if res["selected"]:
        print(f"identifiable subset (γ = {_f(res['gamma_selected'], 1)}): {', '.join(res['selected'])}")
    for n, info in res["left_out"].items():
        by = ", ".join(f"{b} ({c:+.2f})" for b, c in info["by"])
        print(f"  left out {n}: γ {info['gamma']:.1f} with the subset; R² {info['r2']:.2f} from {by}")


CONTROL = "slope_adjustment_factor"


def control_names(mapper: str) -> list[str]:
    """The positive control's parameters: the slope factor and every n class (empty if the file lacks the factor)."""
    S = settings.current()
    if CONTROL not in S.entries or "range" not in S.entries[CONTROL].raw:
        return []
    return [CONTROL] + [k for k, e in S.entries.items() if e.section == "mannings_n" and "range" in e.raw]


def control_check(study: Study, ref_hash: str, names: list[str]) -> dict | None:
    """How collinear the slope factor's sensitivity vector is with the n values' (R², and γ = 1/sqrt(1 - R²))."""
    res = identifiability(study, ref_hash, names, gamma_crit=1e9)
    t = res["table"]
    row = t[t["parameter"] == CONTROL] if len(t) else t
    if len(row) == 0 or row["decision"].iloc[0] == "too weak here":
        return None
    r2 = float(row["r2_with_rest"].iloc[0])
    return {"r2": r2, "gamma": float(1.0 / np.sqrt(max(1.0 - r2, 1e-12))),
            "n_live": [n for n in t["parameter"] if n != CONTROL and n not in res["no_effect"]]}


def print_control(ctrl: dict | None, gamma_crit: float) -> None:
    if ctrl is None:
        print("positive control: the slope factor's move changes no site-stage MCC by 0.01 here; not informative")
        return
    print(f"positive control: {CONTROL}, an exact duplicate of dividing every n by it, has R² {ctrl['r2']:.2f} with "
          f"the n values here (γ {ctrl['gamma']:.1f}).")
    print(f"  A set with γ near {ctrl['gamma']:.1f} is as confounded as an exact duplicate on this output"
          + ("." if ctrl["gamma"] > gamma_crit else f"; γ_crit {gamma_crit:g} is above that, so lower --gamma."))


def print_summary(df: pd.DataFrame, res: dict | None, threshold: float, counts: dict[str, int], r: int) -> None:
    """The suggestions. counts: the trajectories that moved each parameter; r: the trajectories of a round."""
    def names(cls, numbers=None):
        sel = df[df["class"] == cls]
        return [n for n, k in zip(sel["parameter"], sel["kind"])
                if numbers is None or (k.split()[0] in ("float", "int")) == numbers]

    infl, und = names("influential", True), names("undecided")
    neg, never = names("negligible"), names("never active")
    act = df["action"] if "action" in df else pd.Series("calibrate", index=df.index)
    search = list(df.loc[act == "calibrate", "parameter"])
    fixed_sw = df[(act == "default") & df.get("set_to", pd.Series(dtype=object)).notna()]
    change = df[act == "change"]
    digits = 2
    # Rules (Ricky): every candidate but the negligible is calibrated (2026-11-23), except a switch the screen finds
    # clearly better one way, which is fixed at that value (2026-11-30). All stay screening candidates.
    print("\nWhat to do (calibrate every candidate but the negligible; a switch clearly better one way is fixed at that "
          "value; all stay screened)")
    print(f"  calibrate (optimize: true)                        {len(search)}: {', '.join(search) or '—'}")
    print(f"  leave at default (optimize: false)                {len(neg) + len(fixed_sw)}: "
          f"{len(neg)} negligible (μ* and site μ* intervals below {threshold}): {', '.join(neg) or '—'}")
    for _, x in fixed_sw.iterrows():
        print(f"      {x['parameter']}: keep {x['set_to']} ({_switch_note(x, digits)})")
    print(f"  change the value and fix it (optimize: false)     {len(change)}"
          + (":" if len(change) else ""))
    for _, x in change.iterrows():
        print(f"      {x['parameter']}: {x['default']} -> {x['set_to']} ({_switch_note(x, digits)})")
    if never:
        print(f"  never active (left as is):                        {', '.join(never)}")
    print("Notes")
    if res is not None and len(res["table"]):
        judged = set(res["table"]["parameter"])
        tie = [n for n in res["left_out"] if n in infl or n in und]
        if tie:
            print(f"  compensated:        {', '.join(tie)} (the kept numbers reproduce their effect: the search can "
                  f"trade them against those)")
        weak = [n for n in res["no_effect"] if n in infl]
        if weak:
            print(f"  influential, but too weak at the reference to judge: {', '.join(weak)}")
        untested = [n for n in infl if n not in judged]
        if untested:
            print(f"  influential, not tested (their switch is off at the reference): {', '.join(untested)}")
    open_sw = [n for n in names("influential", False) if n in search]
    if open_sw:
        print(f"  switches / choices: {', '.join(open_sw)} (influential, but neither value clearly better: calibrated)")
    trade, und_sites = names("trades sites"), names("undecided (sites)")
    if trade:
        print(f"  trades sites:       {', '.join(trade)} (no change in the mean MCC, but sites move both ways: its value "
              f"picks which sites do well; _site_effects.csv says which)")
    if und or und_sites:
        most = max(counts.get(n, 0) for n in und + und_sites)
        more = (f"after {most} trajectories; another round, which may find some negligible: "
                f"--max-trajectories {most + r}")
    if und:
        print(f"  undecided:          {', '.join(und)} ({more})")
    if und_sites:
        print(f"  undecided (sites):  {', '.join(und_sites)} (no change in the mean MCC; unclear whether they move "
              f"sites; {more})")


def run(mapper: str, name: str | None = None, trajectories: int = 20, seed: int = 0, threshold: float = 0.01,
        stage: str = "both", only: list[str] | None = None, identify: list[str] | None = None,
        reference: str | None = None, step: float = 0.1, gamma_crit: float = 5.0, prefer: list[str] | None = None,
        site_list: list[str] | None = None, workers: int | None = None, dry_run: bool = False,
        digits: int = 2, max_trajectories: int = 60, log=None, early_stop: int | None = None) -> None:
    from . import sites
    log = log or (lambda *x: print(*x, flush=True))
    S = settings.current()
    name = name or S.dem
    site_list = site_list or sites.calib_sites()
    specs, left_out = S.candidates(mapper, only)
    if not specs:
        raise SystemExit("no candidates to screen")
    names = list(specs)
    header = {"kind": "header", "mapper": mapper, "dem": S.dem, "names": names,
              "specs": {k: asdict(v) for k, v in specs.items()}, "sites": site_list, "seed": seed,
              "setup": setup_fingerprint(mapper, specs), "levels": LEVELS, "settings": str(S.path),
              "created": time.time()}
    if dry_run:
        print(f"{len(names)} candidates for {mapper} on {S.dem} ({len(site_list)} sites); {trajectories} trajectories "
              f"= {trajectories * (len(names) + 1)} runs, then about {2 * len(names) + 1} or fewer for the "
              f"collinearity test")
        if early_stop and early_stop < trajectories:
            print(f"early stop: after {early_stop} trajectories, each further one moves only the parameters not yet "
                  f"decided influential (switches and two-way choices always), so fewer runs than that")
        if max_trajectories > trajectories:
            print(f"then, while some are undecided, rounds of {trajectories} more trajectories that move only those, "
                  f"until each has {max_trajectories}: a round costs {trajectories} × (undecided + 1) runs, at most "
                  f"{(max_trajectories - trajectories) * (len(names) + 1)} in all if every one stayed undecided")
        for k, s in specs.items():
            print(f"  {k:<30} {s.kind:<6} {settings.describe_spec(s)}")
        for k, why in left_out.items():
            if not why.endswith(" only"):
                print(f"  not screened: {k} ({why})")
        return
    study = Study(mapper, name, header)
    log(f"study {study.path}")
    if stage in ("both", "screen"):
        full = trajectories
        if early_stop:
            full = min(early_stop, trajectories)
            if not any(rd.get("early") for rd in study.rounds()):
                # the full trajectories a study run before without the early stop has already count as they are
                full = max(full, min(complete_trajectories(study), trajectories))
        design = morris_design(names, full, seed)
        for pt in design:
            pt["params"] = params.from_unit(pt["unit"], mapper, names, specs)
        study.run(design, workers, log, "screening")
        if early_stop:
            early_stop_rounds(study, specs, mapper, trajectories, threshold, workers, log)
        more_trajectories(study, specs, mapper, trajectories, max_trajectories, threshold, workers, log)
    screened = complete_trajectories(study) > 0
    if not screened and not (stage == "identify" and identify):
        raise SystemExit("no complete trajectory yet: run the screening first (or name --identify parameters)")
    df = screening_table(study, threshold) if screened else pd.DataFrame(columns=["parameter", "kind", "class"])
    if screened:
        print_screening(df, study, threshold, digits)
        df.to_csv(study_path(mapper, name, "_screening.csv"), index=False)
        site_effects(study).to_csv(study_path(mapper, name, "_site_effects.csv"), index=False)
    res = None
    if stage in ("both", "identify"):
        if identify:
            bad = [n for n in identify if n not in specs]
            if bad:
                raise SystemExit(f"--identify: not candidates: {bad}")
            test = list(identify)
        else:
            test = list(df.loc[df["class"].isin(["influential", "undecided"]), "parameter"])
        control = control_names(mapper)
        all_specs = {**{k: S.spec(S.entries[k], mapper) for k in control}, **specs}
        ref = {**{k: S.default(k, mapper) for k in [*names, *control]}, **params.load(reference, mapper)}
        pts, skipped = local_design(ref, list(dict.fromkeys([*test, *control])), all_specs, mapper, step)
        skipped = {n: why for n, why in skipped.items() if n in test and (why != "a switch or choice" or identify)}
        study.run(pts, workers, log, "collinearity")
        tested = [n for n in test if any(pt["moved"] == n for pt in pts)]
        res = identifiability(study, pts[0]["ref"], tested, gamma_crit, prefer)
        print_identifiability(res, reference or "the settings file's defaults", step, gamma_crit, skipped, digits)
        if control:
            ctrl = control_check(study, pts[0]["ref"], [c for c in control if any(pt["moved"] == c for pt in pts)])
            print_control(ctrl, gamma_crit)
        if len(res["table"]):
            res["table"].to_csv(study_path(mapper, name, "_identifiability.csv"), index=False)
        if res["cos"] is not None:
            res["cos"].to_csv(study_path(mapper, name, "_collinearity.csv"))
    print_summary(df, res, threshold, trajectory_counts(study), trajectories)
    if study.failures():
        print(f"\nnote: {study.failures()} site runs failed and count as MCC 0 (each row's `failed` in {study.path})")
    print(f"\ntables: {study_path(mapper, name, '_*.csv')}")
