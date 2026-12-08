"""
Calibration: one general parameter set for every site, or each site's own.

Global searches score a parameter set by the study objective: the mean over the calibration sites of each site's mean
MCC over all its stages. The hold-out sites are scored on every evaluation too, but never optimized on.

    optuna      optuna's TPE (multivariate; tpe_explore: tilted toward exploring), CMA-ES, QMC or random sampler; a
                study resumes under the same name.
                Trials go to results/optuna_<mapper>.db.
                --warm-start (Ricky 2026-12-08: TPE shouldn't start blind when the screen has already scored ~700
                sets) first adds every run of the DEM's sensitivity screen as a finished trial: its parameters and its
                value, the mean score of the calibration sites, which is all the screen runs and the same objective.
                The sampler sees them like its own trials, so TPE skips its random start-up and starts from the
                screen's picture of the whole space. They aren't calibration trials: the screen moved the parameters
                the calibration fixes too, and never ran the hold-out sites, so they're never the study's best, and
                count in neither the trial budget nor the patience (calibration_trials, best_calibration_trial; marked
                by the user attribute screen_run). They go in in a random order (the study's seed): TPE weights a
                trial by its place in the study, the oldest least, and the screen's own order (trajectory by
                trajectory) means nothing; as the calibration's trials come in, the screen's weigh less, as any old
                trials do.
    sobol       a scrambled Sobol screen of the whole space
    cma         pycma CMA-ES on the continuous parameters, switches held where the start point has them
    coord       compass search: every continuous parameter +-step at once, the best gain taken, the step halved
                when nothing gains
    profile     1-D sweeps of each parameter through its range around one set
    switches    each switch flipped alone around one set
                The last five go to results/explore_<mapper>.jsonl.

Per-site tuning (persite) searches the settings file's persite section, written as deviations from a general set G,
for each site on its own (results/persite_<mapper>_<run>.jsonl).

What is searched, over what, and each default all come from the settings file (settings.yaml).

Every evaluation also goes to the archive.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from . import config, params, progress, scoring, settings, sites
from .runner import Runner

_lock = threading.Lock()


class WorkerCrash(Exception):
    """A worker process died during an optuna trial. Not a RuntimeError, so optuna stops the study on it."""


def _stamp() -> str:
    return time.strftime("%H:%M:%S")


# --------------------------------------------------------------------------------------------------------------------
# optuna
# --------------------------------------------------------------------------------------------------------------------

def optuna_storage(mapper: str) -> str:
    config.results_root().mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{config.results_path(f'optuna_{mapper}.db')}"


SCREEN_ATTR = "screen_run"     # user attribute of a trial added from the screen (--warm-start): its run's key


def is_screen_trial(t) -> bool:
    """A trial added from the sensitivity screen (--warm-start), not run by the calibration."""
    return SCREEN_ATTR in t.user_attrs


def calibration_trials(study, finished: bool = False) -> list:
    """The study's own trials, without those added from the screen, in number order: the complete ones, or with
    finished every finished one (complete, pruned or failed)."""
    import optuna
    st = optuna.trial.TrialState
    states = (st.COMPLETE, st.PRUNED, st.FAIL) if finished else (st.COMPLETE,)
    return sorted((t for t in study.get_trials(deepcopy=False, states=states) if not is_screen_trial(t)),
                  key=lambda t: t.number)


def best_calibration_trial(study):
    """The best of the study's own complete trials (the first of equals, as optuna's best_trial), never one added
    from the screen."""
    done = [t for t in calibration_trials(study) if t.value is not None]
    if not done:
        raise ValueError(f"study {study.study_name} has no complete calibration trial")
    return max(done, key=lambda t: (t.value, -t.number))


def _distribution(name: str, spec: settings.Spec):
    """The name and distribution optuna records for a searched parameter, as _suggest suggests it (see
    suggest_number), and a function turning its value into optuna's."""
    import optuna.distributions as od
    if spec.kind == "bool":
        return name, od.CategoricalDistribution([False, True]), bool
    if spec.kind == "choice":
        return name, od.CategoricalDistribution(list(spec.choices)), lambda v: v
    if spec.step:
        lo, hi = round(spec.low / spec.step), round(spec.high / spec.step)
        return (f"{name}_steps", od.IntDistribution(lo, hi, log=spec.log),
                lambda v: int(np.clip(round(v / spec.step), lo, hi)))
    if spec.kind == "int":
        lo, hi = int(spec.low), int(spec.high)
        return name, od.IntDistribution(lo, hi, log=spec.log), lambda v: int(np.clip(round(v), lo, hi))
    lo, hi = float(spec.low), float(spec.high)
    return name, od.FloatDistribution(lo, hi, log=spec.log), lambda v: float(np.clip(float(v), lo, hi))


def screen_trials(mapper: str, screen: str, fixed: dict | None = None) -> tuple[list, int]:
    """Every run of the sensitivity screen `screen` (results/sensitivity/<mapper>_<screen>.jsonl: its Morris and
    collinearity runs) as a finished optuna trial of the calibration's search space: the values of the parameters the
    calibration searches (those the screen didn't move at the settings' defaults, as it ran them), as _suggest would
    have suggested them (a `when` that doesn't hold leaves its parameter out), and the run's value, the mean score of
    the calibration sites, the only sites a screen runs. Returns the trials and the number of runs left out (a value
    outside the search space's choices)."""
    import optuna

    from . import sensitivity
    study = sensitivity.Study(mapper, screen)
    if set(study.sites) != set(sites.calib_sites()):
        raise SystemExit(f"--warm-start: screen {study.path} ran other sites than the calibration sites, so its values "
                         f"aren't this calibration's objective")
    S = settings.current()
    sp = params.space(mapper)
    order = settings.dependence_order({n: s.when for n, s in sp.items()})
    dists = {name: _distribution(name, sp[name]) for name in order}
    out, left_out = [], 0
    for key, row in study.rows.items():
        if row.get("value") is None or not isinstance(row.get("params"), dict):
            continue
        p, values, used = {}, {}, {}
        ok = True
        for name in order:
            spec = sp[name]
            if fixed and name in fixed:
                p[name] = fixed[name]
                continue
            if spec.when and not params.active(p, spec.when, mapper):
                continue
            v = row["params"].get(name, S.default(name, mapper))
            if spec.kind == "choice" and v not in spec.choices:
                ok = False
                break
            p[name] = v
            oname, dist, to_optuna = dists[name]
            values[oname], used[oname] = to_optuna(v), dist
        if not ok:
            left_out += 1
            continue
        out.append(optuna.trial.create_trial(value=float(row["value"]), params=values, distributions=used,
                                             user_attrs={SCREEN_ATTR: key, "screen": str(study.path)}))
    return out, left_out


def suggest_number(trial, name: str, spec: settings.Spec):
    """optuna's suggestion for a number. optuna can't step on a log scale, so a number with a step is suggested as its
    whole count of steps, <name>_steps (on a log scale if spec.log), and multiplied back."""
    if spec.step:
        k = trial.suggest_int(f"{name}_steps", round(spec.low / spec.step), round(spec.high / spec.step),
                              log=spec.log)
        v = k * spec.step
        return round(v) if spec.kind == "int" else float(v)
    if spec.kind == "int":
        return trial.suggest_int(name, int(spec.low), int(spec.high), log=spec.log)
    return trial.suggest_float(name, float(spec.low), float(spec.high), log=spec.log)


def optuna_values(p: dict, specs: dict) -> dict:
    """A set's values as optuna names them, for enqueue_trial (see suggest_number)."""
    out = {}
    for name, v in p.items():
        s = specs.get(name)
        if s is not None and s.step and v is not None:
            lo, hi = round(s.low / s.step), round(s.high / s.step)
            out[f"{name}_steps"] = int(np.clip(round(v / s.step), lo, hi))
        else:
            out[name] = v
    return out


def _suggest(trial, mapper: str, fixed: dict | None) -> dict:
    p = {}
    sp = params.space(mapper)
    for name in settings.dependence_order({n: s.when for n, s in sp.items()}):   # what a `when` names first
        spec = sp[name]
        if fixed and name in fixed:
            p[name] = fixed[name]
            continue
        if spec.when and not params.active(p, spec.when, mapper):
            continue
        if spec.kind == "bool":
            p[name] = trial.suggest_categorical(name, [False, True])
        elif spec.kind == "choice":
            p[name] = trial.suggest_categorical(name, list(spec.choices))
        else:
            p[name] = suggest_number(trial, name, spec)
    return p


def recent_gain(study, window: int) -> float | None:
    """How much the best score rose over the study's last `window` finished trials (None until it has more); the
    trials added from the screen don't count."""
    done = calibration_trials(study)
    if window <= 0 or len(done) <= window:
        return None
    return max(t.value for t in done) - max(t.value for t in done[:-window])


def stalled(gain: float | None, min_gain: float) -> bool:
    """A study stops when the best rose by less than min_gain over the window (by nothing at all if min_gain is 0)."""
    return gain is not None and (gain <= 0 or gain < min_gain - 1e-9)


def run_optuna(mapper: str, name: str, sampler: str = "tpe", trials: int = 1000, jobs: int = 3, workers: int | None = None,
               startup: int = 50, seed: int = 0, fixed: dict | None = None, enqueue: list[dict] | None = None,
               patience: int = 200, min_gain: float = 0.01, log=print, warm_start: str | None = None) -> dict:
    """A global optuna study (resumed if it exists). Returns the best trial's parameters. warm_start: the name of a
    sensitivity screen whose runs are added first as finished trials (see the module; once per study).

    It stops early, like optuna's terminator with a stagnation evaluator, once the best calibration score has risen by
    less than min_gain over the last `patience` finished trials (patience 0: never). optuna's own
    BestValueStagnationEvaluator counts any rise, and TPE keeps finding rises of 0.001, so it would rarely stop."""
    import warnings

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)    # TPE's group
    samplers = {
        "tpe": lambda: optuna.samplers.TPESampler(multivariate=True, group=True, constant_liar=True,
                                                  n_startup_trials=startup, seed=seed),
        # tpe tilted toward exploring (Ricky 2026-12-06: the calib_1204 USGS FLDPLN study had power_depth and rotate on
        # in every trial from #102 and never went back to where 12-01's better set lies, both off): a heavier flat prior
        # (10; optuna: 1), so the other side of a switch stays sampled, and fewer candidates per pick (8; optuna: 24), so
        # less greedy. Use it with a larger --startup (100). Not a wider "good" set (gamma): on a toy trap it filled with
        # trials from the switch's better-looking side and sampled the other side less (~/scripts/dems/tpe_toy.py).
        "tpe_explore": lambda: optuna.samplers.TPESampler(
            multivariate=True, group=True, constant_liar=True, n_startup_trials=startup, seed=seed,
            prior_weight=10.0, n_ei_candidates=8),
        "tpe_indep": lambda: optuna.samplers.TPESampler(constant_liar=True, n_startup_trials=startup, seed=seed),
        "cmaes": lambda: optuna.samplers.CmaEsSampler(n_startup_trials=startup, seed=seed, restart_strategy="ipop",
                                                      warn_independent_sampling=False),
        "qmc": lambda: optuna.samplers.QMCSampler(seed=seed, scramble=True),
        "random": lambda: optuna.samplers.RandomSampler(seed=seed),
    }
    study = optuna.create_study(study_name=name, storage=optuna_storage(mapper), load_if_exists=True,
                                direction="maximize", sampler=samplers[sampler]())
    study.set_user_attr("definition", {"mapper": mapper, "sampler": sampler, "fixed": fixed,
                                       "holdout": sites.holdout_sites(), "sites": sites.all_sites(),
                                       "setup": settings.current().fingerprint(mapper),
                                       "settings": str(settings.current().path)})
    if enqueue and not study.trials:
        for q in enqueue:
            study.enqueue_trial(optuna_values(params.searched(q, mapper), params.space(mapper)), skip_if_exists=True)
    if warm_start and not any(is_screen_trial(t) for t in study.get_trials(deepcopy=False)):
        added, left_out = screen_trials(mapper, warm_start, fixed)
        study.add_trials([added[i] for i in np.random.default_rng(seed).permutation(len(added))])
        log(f"[{_stamp()}] warm start: the {len(added)} runs of screen {warm_start} added as finished trials "
            f"(best {max((t.value for t in added), default=float('nan')):.4f})"
            + (f"; {left_out} left out (a choice outside the search space)" if left_out else ""))
    todo = trials - len(calibration_trials(study, finished=True))
    stopped, settled = [], []

    def why(gain: float) -> str:
        return f"the best rose {gain:.3f} over the last {patience} trials, under --min-gain {min_gain}"

    gain = recent_gain(study, patience)
    if todo > 0 and stalled(gain, min_gain):
        log(f"Study {name} has stopped improving: {why(gain)}. A larger --patience (0: none) continues it.")
        todo = 0
    with Runner(mapper, workers) as runner, progress.Progress(max(todo, 0), f"optuna {name}", "trial", log) as bar:
        if todo > 0:
            bar.write(f"[{_stamp()}] {runner.workers} workers x {runner.threads} numba threads, {jobs} trials in flight")
        def objective(trial):
            p = _suggest(trial, mapper, fixed)
            t = time.time()
            try:
                out = runner.objective(p, "optuna", f"{name}#{trial.number}")
            except BrokenProcessPool as e:
                # A worker died (a native crash): the pool is unusable, and BrokenProcessPool is a RuntimeError, which
                # optuna's catch would turn into a failed trial, then fail every later trial at once. Stop the study
                # instead; the same command resumes it.
                raise WorkerCrash(f"a worker process died ({e}); the same command resumes the study") from e
            trial.set_user_attr("holdout", out["holdout"])
            trial.set_user_attr("all", out["all"])
            trial.set_user_attr("site_scores", out["site_scores"])
            trial.set_user_attr("failed", out["failed"])
            trial.set_user_attr("wall_s", round(time.time() - t, 1))
            trial.set_user_attr("params_full", params.complete(p, mapper))
            return out["value"]

        def report(study, trial):
            if stopped:
                study.stop()                    # optuna only takes this from a callback or the objective
            if trial.value is None:
                bar.update()
                return
            best = best_calibration_trial(study)
            if best.number == trial.number:
                bar.write(f"[{_stamp()}] new best: #{trial.number} {trial.value:.4f} hold "
                          f"{trial.user_attrs['holdout']:.4f}")
            gain = recent_gain(study, patience)
            if stalled(gain, min_gain) and not settled:
                settled.append(why(gain))
                bar.write(f"[{_stamp()}] Stopping: {settled[0]} (finishing the running trials)")
                study.stop()
            bar.update(postfix=f"best #{best.number} {best.value:.4f} hold {best.user_attrs['holdout']:.4f}"
                               + ("" if gain is None else f", last {patience} +{gain:.3f}"))

        def stop():
            stopped.append(True)
            optuna.logging.set_verbosity(optuna.logging.ERROR)    # trials cut short by a second Ctrl-C fail
            bar.write("Stopping: finishing the running trials (Ctrl-C again to stop now)")

        if todo > 0:
            with progress.on_first_ctrl_c(stop):
                study.optimize(objective, n_trials=todo, n_jobs=jobs, callbacks=[report], catch=(RuntimeError,))
    best = best_calibration_trial(study)
    log(f"best #{best.number} {best.value:.4f} hold {best.user_attrs['holdout']:.4f}: "
        f"{params.describe(best.user_attrs['params_full'], mapper)}")
    if settled and not stopped:
        log(f"Stopped early after {len(calibration_trials(study, finished=True))} trials: {settled[0]}. "
            "A larger --patience (0: none) continues it.")
    if stopped:
        log(f"Stopped: {len(calibration_trials(study, finished=True))} trials are saved in study {name}. "
            "The same command continues from there.")
        raise KeyboardInterrupt
    return best.user_attrs["params_full"]


# --------------------------------------------------------------------------------------------------------------------
# Own searches
# --------------------------------------------------------------------------------------------------------------------

def explore_path(mapper: str) -> Path:
    return config.results_path(f"explore_{mapper}.jsonl")


def read_explore(mapper: str) -> list[dict]:
    return progress.read_jsonl(explore_path(mapper))


def best_so_far(mapper: str, fixed: dict | None = None) -> dict:
    """The best evaluated set over the own searches and the optuna studies (by calibration value), optionally only
    among those agreeing with fixed; the mapper's default set when there is none."""
    from . import results
    df = results.optimization_frame(mapper)
    if fixed and not df.empty:
        df = df[[all(p.get(k) == v for k, v in fixed.items()) for p in df["params"]]]
    if df.empty:
        return params.complete({}, mapper)
    return df.loc[df["value"].idxmax(), "params"]


class Evaluator:
    """Scores parameter sets on every site, a few sets in flight at once, and logs each to explore_<mapper>.jsonl."""

    def __init__(self, mapper: str, workers: int | None = None, jobs: int = 3, log=print):
        self.mapper, self.jobs, self._log = mapper, jobs, log
        self.runner = Runner(mapper, workers)
        self.t0, self.count, self.best = time.time(), 0, -1.0
        self.bar: progress.Progress | None = None
        explore_path(mapper).parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if self.bar is not None:
            self.bar.close()
        if exc_type is KeyboardInterrupt:
            self.log(f"Stopped: {self.count} evaluations are saved in {explore_path(self.mapper)}.")
        self.runner.__exit__(exc_type, *exc)

    def start(self, total: int | None, desc: str) -> None:
        """The progress bar for a search of total evaluations (None: not known beforehand)."""
        if self.bar is not None:
            self.bar.close()
        self.bar = progress.Progress(total, desc, "set", self._log)

    def log(self, msg: str) -> None:
        (self.bar.write if self.bar is not None else self._log)(msg)

    def one(self, p: dict, method: str, tag: str, extra: dict | None = None) -> dict:
        p = params.complete(p, self.mapper)
        t = time.time()
        out = self.runner.objective(p, method, tag)
        row = {"method": method, "tag": tag, "time": time.time(), "wall_s": round(time.time() - t, 1),
               "unit": [round(float(x), 6) for x in params.to_unit(p, self.mapper)], "params": p, **out,
               "setup": settings.current().fingerprint(self.mapper), **(extra or {})}
        with _lock:
            with open(explore_path(self.mapper), "a") as f:
                f.write(json.dumps(row, default=float) + "\n")
            self.count += 1
            if out["value"] > self.best:
                self.best = out["value"]
                self.log(f"[{_stamp()}] new best: {method} {tag}: {out['value']:.4f} hold {out['holdout']:.4f}")
            if self.bar is None:
                self.start(None, method)
            self.bar.update(postfix=f"best {self.best:.4f}")
        return row

    def many(self, ps: list[dict], method: str, tags: list[str], extras: list[dict] | None = None) -> list[dict]:
        extras = extras or [None] * len(ps)
        return progress.thread_map(lambda a: self.one(*a), list(zip(ps, [method] * len(ps), tags, extras)), self.jobs,
                                   self.log)


def continuous_names(mapper: str, base: dict, fixed: dict) -> list[str]:
    """The parameters CMA-ES and the compass search move: every number (not a switch or a choice) not fixed, whose
    switch, if any, is on in base."""
    names = []
    for name, spec in params.space(mapper).items():
        if spec.kind not in ("float", "int") or name in fixed:
            continue
        if spec.when and not params.active(base, spec.when, mapper):
            continue
        names.append(name)
    if not names:
        raise ValueError("nothing to search")
    return names


def _unit_bounds(mapper: str, names: list[str], bounds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Unit-cube limits per parameter: [0, 1] unless bounds gives {name: [lo, hi]} in the parameter's units."""
    lo, hi = np.zeros(len(names)), np.ones(len(names))
    for j, n in enumerate(names):
        if n in bounds:
            lo[j], hi[j] = (float(params.to_unit({n: v}, mapper, [n])[0]) for v in bounds[n])
    return lo, hi


def _start(mapper: str, x0: dict | None, fixed: dict) -> dict:
    base = x0 if x0 is not None else best_so_far(mapper, fixed or None)
    return {**params.complete(base, mapper), **fixed}


def sobol(ev: Evaluator, n: int = 1024, seed: int = 0) -> None:
    from scipy.stats import qmc
    names = params.space_names(ev.mapper)
    done = {r["tag"] for r in read_explore(ev.mapper) if r["method"] == "sobol"}
    pts = qmc.Sobol(len(names), scramble=True, seed=seed).random(n)
    todo = [(i, u) for i, u in enumerate(pts) if f"sobol{seed}_{i}" not in done]
    ev.start(len(todo), f"sobol{seed}")
    ev.many([params.from_unit(u, ev.mapper, names) for _, u in todo], "sobol", [f"sobol{seed}_{i}" for i, _ in todo])


def cma(ev: Evaluator, tag: str, budget: int = 600, popsize: int = 12, sigma: float = 0.2, seed: int = 0,
        x0: dict | None = None, fixed: dict | None = None, bounds: dict | None = None) -> None:
    import cma as pycma
    fixed = fixed or {}
    base = _start(ev.mapper, x0, fixed)
    names = continuous_names(ev.mapper, base, fixed)
    lo, hi = _unit_bounds(ev.mapper, names, bounds or {})
    x = np.clip(params.to_unit(base, ev.mapper, names), lo, hi)
    ev.log(f"CMA-ES over {names} from {np.round(x, 3)}")
    ev.start(budget, f"cma {tag}")
    es = pycma.CMAEvolutionStrategy(x, sigma, {"bounds": [list(lo), list(hi)], "popsize": popsize, "seed": seed + 1,
                                               "maxfevals": budget, "verbose": -9})
    gen = 0
    while not es.stop():
        xs = es.ask()
        ps = [{**base, **params.from_unit(np.array(u), ev.mapper, names)} for u in xs]
        rows = ev.many(ps, "cma", [f"{tag}_g{gen}_{i}" for i in range(len(ps))], [{"cma_names": names}] * len(ps))
        es.tell(xs, [-r["value"] for r in rows])
        gen += 1
        ev.log(f"  CMA generation {gen}: best {-es.result.fbest:.4f}, sigma {es.sigma:.3f}")


def coord(ev: Evaluator, tag: str, step: float = 0.1, min_step: float = 0.012, max_iter: int = 40,
          tol: float = 1e-4, x0: dict | None = None, fixed: dict | None = None, bounds: dict | None = None) -> dict:
    fixed = fixed or {}
    base = _start(ev.mapper, x0, fixed)
    names = continuous_names(ev.mapper, base, fixed)
    lo, hi = _unit_bounds(ev.mapper, names, bounds or {})

    def at(u):
        return {**base, **params.from_unit(u, ev.mapper, names)}

    x = np.clip(params.to_unit(base, ev.mapper, names), lo, hi)
    ev.start(None, f"coord {tag}")
    cur = ev.one(at(x), "coord", f"{tag}_start")["value"]
    it = 0
    while step >= min_step and it < max_iter:
        cands, tags = [], []
        for j, name in enumerate(names):
            for sgn in (-1, 1):
                y = x.copy()
                y[j] = np.clip(y[j] + sgn * step, lo[j], hi[j])
                if abs(y[j] - x[j]) < 1e-9 or at(y) == at(x):     # at a bound, or an integer that didn't move
                    continue
                cands.append(y)
                tags.append(f"{tag}_i{it}_{name}{'+' if sgn > 0 else '-'}")
        rows = ev.many([at(y) for y in cands], "coord", tags, [{"step": step}] * len(cands))
        k = int(np.argmax([r["value"] for r in rows])) if rows else -1
        if rows and rows[k]["value"] > cur + tol:
            x, cur = cands[k], rows[k]["value"]
            ev.log(f"  compass {it}: step {step:.3f}, took {tags[k]} -> {cur:.4f}")
        else:
            step /= 2
            ev.log(f"  compass {it}: no gain, step -> {step:.3f}")
        it += 1
    ev.log(f"compass search ends at {cur:.4f}: {params.describe(at(x), ev.mapper)}")
    return at(x)


def profile(ev: Evaluator, tag: str, points: int = 13, x0: dict | None = None, only: list[str] | None = None) -> None:
    base = _start(ev.mapper, x0, {})
    ps, tags, extras = [], [], []
    for name, spec in params.space(ev.mapper).items():
        if only and name not in only:
            continue
        if spec.kind == "bool":
            vals = [False, True]
        elif spec.kind == "choice":
            vals = list(spec.choices)
        else:
            vals = sorted({params.from_unit([u], ev.mapper, [name])[name] for u in np.linspace(0, 1, points)})
        for v in vals:
            q = {**base, name: v}
            for c, need in settings.conditions(spec.when):     # what it depends on, set so that it is used
                if c != settings.DEM_KEY and not params.active(q, {c: need}, ev.mapper):
                    q[c] = need[0]
            ps.append(q)
            tags.append(f"{tag}_{name}={v}")
            extras.append({"profile_param": name, "profile_value": v})
    ev.start(len(ps), f"profile {tag}")
    ev.many(ps, "profile", tags, extras)


def switches(ev: Evaluator, tag: str, bases: list[dict] | None = None) -> None:
    bases = bases or [best_so_far(ev.mapper)]
    ps, tags = [], []
    for b, base in enumerate(bases):
        base = params.complete(base, ev.mapper)
        ps.append(base)
        tags.append(f"{tag}_b{b}_base")
        for name, spec in params.space(ev.mapper).items():
            if spec.kind == "bool":
                ps.append({**base, name: not base[name]})
                tags.append(f"{tag}_b{b}_{name}={not base[name]}")
    ev.start(len(ps), f"switches {tag}")
    ev.many(ps, "switches", tags)


# --------------------------------------------------------------------------------------------------------------------
# Per-site tuning
# --------------------------------------------------------------------------------------------------------------------

def reduced_space(mapper: str) -> dict[str, dict]:
    """The settings file's persite section for a mapper: {name: {"scales": [...] or None, "spec": Spec}}."""
    return settings.current().persite(mapper)


def apply_reduced(base: dict, r: dict, reduced: dict) -> dict:
    """G with the reduced parameters r applied: a multiplier scales its parameters, any other sets its own."""
    p = dict(base)
    for name, v in r.items():
        scales = reduced[name]["scales"]
        if scales:
            for k in scales:
                p[k] = base[k] * v
        else:
            p[name] = v
    return p


def _reduced_from_unit(u, names, reduced):
    return {n: params.value_at(x, reduced[n]["spec"]) for x, n in zip(u, names)}


def _reduced_to_unit(r, names, reduced):
    out = []
    for n in names:
        sp = reduced[n]["spec"]
        lo, hi, v = sp.low, sp.high, r[n]
        out.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if sp.log else (v - lo) / (hi - lo))
    return np.clip(np.array(out), 0, 1)


def reduced_identity(base: dict, names: list[str], reduced: dict) -> dict:
    """The reduced parameters that give G itself."""
    return {n: (1.0 if reduced[n]["scales"] else base[n]) for n in names}


def persite_path(mapper: str, run: str) -> Path:
    return config.results_path(f"persite_{mapper}_{run}.jsonl")


class SiteSearch:
    def __init__(self, runner: Runner, site: str, base: dict, names: list[str], run: str, reduced: dict):
        self.runner, self.site, self.base, self.names, self.run = runner, site, base, names, run
        self.reduced = reduced
        self.out = persite_path(runner.mapper, run)
        self.cache = {}

    def score(self, r: dict, search: str) -> float:
        key = (search, json.dumps(r, sort_keys=True))
        if key in self.cache:
            return self.cache[key]
        p = params.complete(apply_reduced(self.base, r, self.reduced), self.runner.mapper)
        rec = self.runner.submit(self.site, p, None).result()
        self.runner.archive.add(f"persite_{search}", f"{self.run}|{self.site}", p, rec, None)
        v = scoring.site_score(rec)
        bias = [b for b in (rec.get("bias") or []) if b is not None]
        row = {"site": self.site, "search": search, "r": r, "value": v, "ok": rec["ok"], "time": time.time(),
               "bias_gmean": float(np.exp(np.mean(np.log(np.clip(bias, 1e-3, None))))) if bias else None}
        with _lock, open(self.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.cache[key] = v
        return v

    def tpe(self, budget: int, startup: int, seed: int) -> float:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
            multivariate=True, n_startup_trials=startup, seed=seed))
        specs = {n: self.reduced[n]["spec"] for n in self.names}
        st.enqueue_trial(optuna_values(reduced_identity(self.base, self.names, self.reduced), specs))
        for _ in range(budget):
            t = st.ask()
            r = {n: suggest_number(t, n, specs[n]) for n in self.names}
            st.tell(t, self.score(r, "tpe"))
        return st.best_value

    def own(self, n_sobol: int, seed: int, step: float = 0.125, min_step: float = 0.015) -> float:
        """A Sobol design, then a compass search from its best."""
        from scipy.stats import qmc
        pts = qmc.Sobol(len(self.names), scramble=True, seed=seed).random(n_sobol)
        cands = [reduced_identity(self.base, self.names, self.reduced)] + \
                [_reduced_from_unit(u, self.names, self.reduced) for u in pts]
        vals = [self.score(r, "own") for r in cands]
        k = int(np.argmax(vals))
        x, cur = _reduced_to_unit(cands[k], self.names, self.reduced), vals[k]
        while step >= min_step:
            best = (cur, None)
            for j in range(len(self.names)):
                for s in (-1, 1):
                    y = x.copy()
                    y[j] = np.clip(y[j] + s * step, 0, 1)
                    if abs(y[j] - x[j]) < 1e-9:
                        continue
                    v = self.score(_reduced_from_unit(y, self.names, self.reduced), "own")
                    if v > best[0] + 1e-5:
                        best = (v, y)
            if best[1] is None:
                step /= 2
            else:
                cur, x = best
        return cur


def run_persite(mapper: str, base: dict, run: str, site_list: list[str], names: list[str] | None = None,
                searches: tuple[str, ...] = ("tpe", "own"), budget: int = 150, startup: int = 24, n_sobol: int = 64,
                workers: int | None = None, seed: int = 0, log=print) -> None:
    base = params.complete(base, mapper)
    reduced = reduced_space(mapper)
    names = names or list(reduced)
    bad = [n for n in names if n not in reduced]
    if bad:
        raise SystemExit(f"not searched per site for {mapper} in the settings file's persite section: {bad}")
    persite_path(mapper, run).parent.mkdir(parents=True, exist_ok=True)
    meta = config.results_path(f"persite_{mapper}_{run}.base.json")
    meta.write_text(json.dumps({"base": base, "names": names}, indent=1, default=float))
    jobs = [(s, m) for s in site_list for m in searches]
    with Runner(mapper, workers) as runner, progress.Progress(len(jobs), f"persite {run}", "search", log) as bar:
        def job(item):
            site, search = item
            ss = SiteSearch(runner, site, base, names, run, reduced)
            v = ss.tpe(budget, startup, seed) if search == "tpe" else ss.own(n_sobol, seed)
            bar.write(f"[{_stamp()}] {search:<4} {site:<66} best {v:.4f} ({len(ss.cache)} evaluations)")
            bar.update()

        # each search has one evaluation in flight at a time, so keep enough searches going to fill the pool
        progress.thread_map(job, jobs, 3 * runner.workers, bar.write, finish_running=False)
