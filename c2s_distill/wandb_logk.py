"""wandb_logk -- the ONE place this project talks to Weights & Biases.

Every training script that wants curves logs through here, and here alone, so that:

  * LOGGING NEVER CRASHES A TRAINING RUN. If wandb is not importable, or `wandb.init` fails (compute nodes
    have no internet, so an *online* init would hang then raise), EVERY method degrades to a silent no-op and
    training proceeds byte-for-byte as if this module were absent. A one-line warning is printed ONCE. This is
    the whole reason the helper exists: a logging call that can abort a 12-hour GPU job is worse than no logging.

  * ONLINE BY DEFAULT (§6gz-wandb-default). `WANDB_MODE` (online|offline|disabled) is honoured; when it is unset
    the mode is resolved by `protocol.resolve_wandb_mode()`, which PROBES api.wandb.ai and answers `online` when
    it is reachable (verified 2026-07-23 from node-a, node-b AND node-c -- the old "compute nodes have no
    internet" rule is obsolete) and `offline` when it is not, so a network blip degrades the LOGGING instead of
    stalling the allocation. That probe has exactly one implementation, shared with the SLURM wrappers
    (`protocol.sh` -> `wandb_setup`), which normally export WANDB_MODE explicitly before python even starts.
    Offline runs are written under `<dir>/wandb/offline-run-*` and synced later from a login node with:
        wandb sync <dir>/wandb/offline-run-*
    `mode=disabled` makes wandb a total no-op (nothing written to disk at all).

  * NEVER /tmp. `WANDB_DIR` is resolved to the run's save_dir if given, else the node-a SSD, else the cwd --
    NEVER the machine-local /tmp (the never-use-/tmp rule), with the sole allowed exception of the node-a SSD
    sshfs mount (the /tmp-prefixed root that labkit defines), detected via labkit.SSD_ROOTS.

Two entry points, matching the two kinds of trainer in this repo:

  WandbRun(project, name, config, group=, tags=, save_dir=, mode=)   -- for HAND-ROLLED loops (m7/m8, bstar,
      run_distill). Call .log(metrics, step) per step / per eval, .summary(dict) for final numbers, .finish().

  wandb_trainer_setup(enabled, project, run_name, save_dir, mode=)   -- for HuggingFace/TRL `Trainer`s
      (GKDTrainer, SFTTrainer). Sets the WANDB_* env vars the built-in transformers `WandbCallback` reads,
      PERFORMS THE `wandb.init` ITSELF inside this module's try/except, and returns the `report_to` list to
      hand to the *Config, so per-step loss is auto-logged. Returns [] (i.e. report_to disabled) whenever
      logging is off, wandb is unusable, or the init failed/timed out.

WHY `wandb_trainer_setup` INITS (§6gz-guard-audit H1 -- the CRITICAL one). It used to only set env vars and
return ["wandb"]; the real `wandb.init` then happened inside transformers' `WandbCallback.setup`, which is NOT
wrapped, INSIDE `trainer.train()`, which is not wrapped either. So the module's headline guarantee ("logging
never crashes a run") held ONLY for the hand-rolled `WandbRun` path -- every NLP run was exposed. Reproduced by
the auditor: `wandb.init` raising `PermissionError` on an unwritable `WANDB_DIR`, and HANGING past 120 s while
ignoring `WANDB_INIT_TIMEOUT` against a TCP-open-but-dead backend. Doing the init here means:
  * every failure mode (auth, 5xx, wedged sshfs dir, hang) lands in OUR try/except and degrades to no logging;
  * a hang is bounded by `WANDB_INIT_TIMEOUT_S` because the init runs in a DAEMON thread we stop waiting on;
  * `WandbCallback.setup` skips its own init when `wandb.run` is already set (`if self._wandb.run is None:`),
    so the callback simply adopts our run -- and when we return [] it is never even installed.
`harden_trainer_callbacks(trainer)` is the belt-and-braces half: it wraps every W&B callback hook in
try/except so a failure DURING training (a backend that dies at step 9000) also cannot take the job down.

All API is OPT-IN: a trainer only logs when its `--wandb` flag is passed; with the flag off, `WandbRun` is
constructed with enabled=False (pure no-op) and `wandb_trainer_setup` returns [] -- byte-identical to before.
"""
from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------------------------------------------
# Import wandb defensively. A missing/broken wandb must NOT stop a module from importing -- the whole point is
# graceful degradation. `_WANDB` is None if unusable; every public call checks it.
# ---------------------------------------------------------------------------------------------------------------
try:
    import wandb as _WANDB  # type: ignore
    # A partial/namespace-shadowed install imports but lacks `init`; treat that as unusable, not a crash later.
    if not hasattr(_WANDB, "init"):
        _WANDB = None
except Exception:  # ImportError, AttributeError from a shadowing dir named `wandb/`, etc.
    _WANDB = None

_WARNED = False


def _warn_once(msg: str) -> None:
    """Print a single one-line warning to stderr; subsequent calls are silent so logs stay clean."""
    global _WARNED
    if not _WARNED:
        print(f"[wandb_logk] WARNING: {msg} -- logging is a NO-OP; training proceeds normally.",
              file=sys.stderr, flush=True)
        _WARNED = True


# ---------------------------------------------------------------------------------------------------------------
# PATHS. Never /tmp (except the node-a SSD sshfs mount). The SSD roots are NOT hardcoded here -- they come from
# labkit (the ONE approved home for those constants; test_repo_hygiene forbids a new file from baking them in).
# labkit is optional: where it is not importable (e.g. the rBio sys.path), the SSD fallback is simply disabled
# and every /tmp candidate is rejected -- callers always pass a save_dir, so this never bites in practice.
# ---------------------------------------------------------------------------------------------------------------
try:
    from labkit import SSD_ROOTS as _SSD_ROOTS   # (one entry per configured data-root mount)
except Exception:
    _SSD_ROOTS = ()

# The online/offline decision and the default project name live in protocol.py (the ONE definition, shared with
# the SLURM wrappers). Optional import for the same reason labkit is: a sys.path where protocol is unreachable
# (e.g. the rBio entrypoint) must degrade, not crash -- there it falls back to the historical `offline`.
try:
    import protocol as _PROTO
except Exception:
    _PROTO = None
# The one /tmp prefix that IS allowed (the node-a SSD sshfs mount), DERIVED from labkit's second root so no
# literal /tmp path is baked into this file. None => reject every /tmp path.
_ALLOWED_TMP = None
for _r in _SSD_ROOTS:
    if _r.startswith("/tmp/"):
        _ALLOWED_TMP = os.path.dirname(_r)   # the node-a SSD mount's /tmp-prefixed parent
        break


def _ssd_root():
    """The node-a SSD mount that exists on THIS node, or None if neither does / labkit was unavailable."""
    for r in _SSD_ROOTS:
        if os.path.isdir(r):
            return r
    return None


def _is_forbidden_tmp(path: str) -> bool:
    """True iff `path` is a machine-local /tmp path (i.e. under /tmp but NOT the allowed node-a SSD mount)."""
    if not path.startswith("/tmp/"):
        return False
    return _ALLOWED_TMP is None or not path.startswith(_ALLOWED_TMP)


def resolve_wandb_dir(save_dir: str | None = None) -> str:
    """Pick the directory wandb writes into (it will create `<dir>/wandb/...`). NEVER a machine-local /tmp.

    Precedence: explicit save_dir  >  $WANDB_DIR  >  node-a SSD root  >  cwd. Any candidate under /tmp that is
    NOT the node-a SSD mount is rejected and we fall through -- the never-use-/tmp rule, enforced not just
    documented.
    """
    candidates = [save_dir, os.environ.get("WANDB_DIR"), _ssd_root(), os.getcwd()]
    for c in candidates:
        if not c:
            continue
        c = os.path.abspath(c)
        if _is_forbidden_tmp(c):
            continue  # machine-local /tmp -> refuse, try the next candidate
        return c
    return os.getcwd()


def _writable_dir(d: str) -> bool:
    """True iff `d` exists (or can be created) AND a file can really be written inside it.

    `os.makedirs` succeeding is not enough: the §6gz-guard-audit H1 reproduction was a directory that EXISTS
    but is not writable, on which wandb printed "Falling back to temporary directory /tmp" and then raised
    PermissionError from `/tmp/wandb/...`. That fallback breaches the never-use-/tmp HARD rule AND killed the
    job. We therefore probe writability ourselves BEFORE handing the dir to wandb, and refuse to init at all
    if it fails -- degraded logging, never a /tmp write, never a dead job.
    """
    try:
        os.makedirs(d, exist_ok=True)
        probe = os.path.join(d, f".wandb_writetest_{os.getpid()}")
        with open(probe, "w") as fh:
            fh.write("ok")
        os.remove(probe)
        return True
    except Exception:
        return False


# A HARD wall on `wandb.init` from the Trainer path. wandb's own WANDB_INIT_TIMEOUT was observed to be ignored
# against a TCP-open-but-dead backend (>120 s, §6gz-guard-audit H1), so we impose our own by running the init in
# a daemon thread and giving up on it. Overridable with $WANDB_INIT_TIMEOUT_S for a slow-but-healthy endpoint.
WANDB_INIT_TIMEOUT_S = float(os.environ.get("WANDB_INIT_TIMEOUT_S", "90"))


def _init_with_timeout(kwargs: dict, timeout: float):
    """Run `wandb.init(**kwargs)` with a HARD wall-clock bound. Returns (run, error); run is None on failure.

    The init runs in a DAEMON thread: a hung `wandb.init` cannot be cancelled, but a daemon thread can never
    hold the process open, so abandoning it is safe and training proceeds. On timeout we return an error and
    the caller disables `report_to` entirely -- which also stops transformers' `WandbCallback` from being
    installed and re-attempting the same hanging init on the main thread.
    """
    import threading
    box = {}

    def _target():
        try:
            box["run"] = _WANDB.init(**kwargs)
        except BaseException as e:                      # noqa: BLE001 -- a logging failure may never propagate
            box["err"] = e

    th = threading.Thread(target=_target, name="wandb-init", daemon=True)
    th.start()
    th.join(float(timeout))
    if th.is_alive():
        return None, TimeoutError(f"wandb.init did not return within {float(timeout):g}s "
                                  f"(WANDB_INIT_TIMEOUT is not always honoured)")
    return box.get("run"), box.get("err")


def _redirect_wandb_dirs(d: str) -> None:
    """Point wandb's cache/data/config/artifact dirs under `d` so wandb-core stages NOTHING in machine-local /tmp.

    wandb-core otherwise creates transient `/tmp/wandb-<pid>-*` staging dirs (its default WANDB_DATA_DIR), which
    violate the never-use-/tmp rule and pile up when a job is killed mid-run. `setdefault` so an explicit user
    override always wins. The run-file dir itself is set separately via `dir=` in `wandb.init` / WANDB_DIR.
    """
    for var, sub in (("WANDB_CACHE_DIR", "cache"), ("WANDB_DATA_DIR", "data"),
                     ("WANDB_CONFIG_DIR", "config"), ("WANDB_ARTIFACT_DIR", "artifacts")):
        os.environ.setdefault(var, os.path.join(d, ".wandb_" + sub))


def _mode(explicit: str | None) -> str:
    """Resolve the wandb mode: explicit arg > $WANDB_MODE > ONLINE if api.wandb.ai is reachable, else offline.

    The last step is `protocol.resolve_wandb_mode()` -- the single implementation of the reachability probe,
    shared with `protocol.sh`'s `wandb_setup`. If protocol is not importable we keep the historical `offline`
    default, which is the safe direction (a run on disk, never a stalled `wandb.init`).
    """
    if _PROTO is not None:
        m = str(_PROTO.resolve_wandb_mode(explicit)).lower()
    else:
        m = (explicit or os.environ.get("WANDB_MODE") or "offline").lower()
    if m not in ("online", "offline", "disabled"):
        _warn_once(f"unknown WANDB_MODE={m!r}; falling back to 'offline'")
        m = "offline"
    return m


class WandbRun:
    """A crash-proof wrapper around a single `wandb.init` run for HAND-ROLLED training loops.

    Constructing with enabled=False (the default state for a trainer whose --wandb flag is off) or in a context
    where wandb is unusable yields an object on which every method is a silent no-op. `bool(run)` and `run.active`
    tell callers whether logging is live, but callers never NEED to check -- .log/.summary/.finish are always safe.
    """

    def __init__(self, project: str, name: str, config: dict | None = None, group: str | None = None,
                 tags=None, save_dir: str | None = None, mode: str | None = None, enabled: bool = True):
        self.run = None
        self._active = False
        if not enabled:
            return
        mode = _mode(mode)
        if mode == "disabled":
            return  # explicit total no-op; do not even touch disk
        if _WANDB is None:
            _warn_once("wandb is not importable")
            return
        d = resolve_wandb_dir(save_dir)
        try:
            os.makedirs(d, exist_ok=True)
        except Exception as e:
            _warn_once(f"cannot create WANDB_DIR {d!r}: {e}")
            return
        _redirect_wandb_dirs(d)
        project = os.environ.get("WANDB_PROJECT", project) or project
        try:
            # settings(start_method="thread") avoids a forked service process that can wedge on NFS/sshfs nodes.
            self.run = _WANDB.init(
                project=project, name=name, config=config or {}, group=group, tags=tags,
                dir=d, mode=mode, reinit=True, settings=_WANDB.Settings(start_method="thread"),
            )
            self._active = self.run is not None
        except Exception as e:
            _warn_once(f"wandb.init failed ({type(e).__name__}: {e})")
            self.run = None

    @property
    def active(self) -> bool:
        """True iff a live wandb run is backing this object (logging will actually be recorded)."""
        return self._active

    def __bool__(self) -> bool:
        return self._active

    def log(self, metrics: dict, step: int | None = None) -> None:
        """Log a dict of scalars, optionally at an explicit `step`. Silent no-op if logging is inactive."""
        if not self._active:
            return
        try:
            if step is None:
                self.run.log(metrics)
            else:
                self.run.log(metrics, step=int(step))
        except Exception as e:
            _warn_once(f"wandb.log failed ({type(e).__name__}: {e})")

    def summary(self, metrics: dict) -> None:
        """Write final/headline metrics into `run.summary`. Silent no-op if logging is inactive."""
        if not self._active:
            return
        try:
            for k, v in (metrics or {}).items():
                self.run.summary[k] = v
        except Exception as e:
            _warn_once(f"wandb.summary failed ({type(e).__name__}: {e})")

    def finish(self) -> None:
        """Close the run (flushes the offline shard). Safe to call even if inactive or already finished."""
        if not self._active:
            return
        try:
            self.run.finish()
        except Exception as e:
            _warn_once(f"wandb.finish failed ({type(e).__name__}: {e})")
        finally:
            self._active = False

    # Context-manager sugar so `with WandbRun(...) as wb:` always finishes cleanly.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish()
        return False


def wandb_trainer_setup(enabled: bool, project: str, run_name: str, save_dir: str | None = None,
                        mode: str | None = None, config: dict | None = None,
                        timeout: float | None = None) -> list:
    """Start the W&B run for a HuggingFace/TRL `Trainer` and return the `report_to` list to pass on.

    transformers' built-in `WandbCallback` (activated by `report_to=["wandb"]`) reads WANDB_PROJECT / WANDB_DIR /
    WANDB_MODE from the environment at Trainer-init time, so we set them HERE, before the Trainer is built. We
    then ALSO perform the `wandb.init` ourselves -- see the module docstring (§6gz-guard-audit H1): doing it
    here is the only way the "logging never crashes a run" guarantee can cover the Trainer path, because
    `WandbCallback.setup` runs its own unguarded init inside `trainer.train()`. `WandbCallback` skips that init
    when `wandb.run` is already set, so it simply adopts the run we opened.

    Returns ["wandb"] ONLY when a live run was actually opened; otherwise [] (report_to disabled -- the
    callback is never installed, so nothing can retry the failing init on the main thread). Never raises.
    """
    if not enabled:
        return []
    m = _mode(mode)
    if m == "disabled" or _WANDB is None:
        if _WANDB is None:
            _warn_once("wandb is not importable")
        return []
    try:
        project = os.environ.get("WANDB_PROJECT") or project
        os.environ["WANDB_PROJECT"] = project
        os.environ["WANDB_MODE"] = m
        # PIN the run dir to the run's own save_dir and PROVE it is writable before wandb gets a chance to
        # "fall back to /tmp" (a HARD project-rule breach, and the H1 crash). An unwritable dir => no logging.
        d = resolve_wandb_dir(save_dir)
        if _is_forbidden_tmp(d) or not _writable_dir(d):
            _warn_once(f"WANDB_DIR {d!r} is not usable (unwritable, or a machine-local /tmp path); refusing to "
                       f"let wandb fall back to /tmp")
            return []
        os.environ["WANDB_DIR"] = d
        if run_name:
            os.environ.setdefault("WANDB_NAME", run_name)
        _redirect_wandb_dirs(d)
        os.environ.setdefault("WANDB_INIT_TIMEOUT", str(int(timeout or WANDB_INIT_TIMEOUT_S)))
        run, err = _init_with_timeout(
            dict(project=project, name=(run_name or None), config=(config or {}), dir=d, mode=m, reinit=True,
                 settings=_WANDB.Settings(start_method="thread")),
            timeout or WANDB_INIT_TIMEOUT_S)
        if run is None:
            _warn_once(f"wandb.init failed for the Trainer path "
                       f"({type(err).__name__ if err else 'returned None'}: {err})")
            return []
        return ["wandb"]
    except Exception as e:
        _warn_once(f"wandb_trainer_setup failed ({type(e).__name__}: {e})")
        return []


# The transformers/TRL callbacks that talk to W&B. Matched by CLASS NAME so this needs no transformers import
# (wandb_logk is imported by scripts that run long before the heavy env is warm).
_WANDB_CALLBACK_NAMES = ("WandbCallback", "WandbLogger")


def harden_trainer_callbacks(trainer) -> int:
    """Make every W&B `TrainerCallback` on `trainer` CRASH-PROOF; return how many were hardened.

    Belt-and-braces for §6gz-guard-audit H1. `wandb_trainer_setup` removes the init hazard, but the callback
    still calls `wandb.log`/`wandb.finish` from inside `trainer.train()` at every logging step; a backend that
    dies at step 9000 of a 12-hour job must cost the CURVE, never the run. Each `on_*`/`setup` hook is replaced
    by a wrapper that swallows and warns once. Returns 0 (a silent no-op) when logging is off or the trainer
    has no W&B callback -- so calling it unconditionally is always safe.
    """
    n = 0
    try:
        callbacks = list(getattr(getattr(trainer, "callback_handler", None), "callbacks", []) or [])
    except Exception:
        return 0
    for cb in callbacks:
        if type(cb).__name__ not in _WANDB_CALLBACK_NAMES:
            continue
        for attr in [a for a in dir(cb) if a.startswith("on_") or a == "setup"]:
            try:
                fn = getattr(cb, attr)
            except Exception:
                continue
            if not callable(fn) or getattr(fn, "_wandb_hardened", False):
                continue
            setattr(cb, attr, _swallow(fn, f"{type(cb).__name__}.{attr}"))
        n += 1
    return n


def _swallow(fn, label: str):
    """Wrap a callback hook so ANY exception it raises is warned about once and then dropped."""
    def _wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as e:                          # noqa: BLE001 -- the entire point
            _warn_once(f"{label} raised ({type(e).__name__}: {e})")
            return None
    _wrapped._wandb_hardened = True
    return _wrapped


def log_active(metrics: dict, step: int | None = None) -> None:
    """Log to whatever run is CURRENTLY active (`wandb.run`), if any -- for the `Trainer` + custom-callback path.

    A custom `TrainerCallback` (e.g. best-val CE) that wants to add a series to the run the WandbCallback opened
    calls this. Total no-op when logging is off / wandb unusable / no run active. Swallows step-ordering errors
    (wandb rejects a step below the last committed one) so a stray log can NEVER crash training.
    """
    if _WANDB is None:
        return
    try:
        run = getattr(_WANDB, "run", None)
        if run is None:
            return
        if step is None:
            run.log(metrics)
        else:
            run.log(metrics, step=int(step))
    except Exception:
        pass


def summary_and_finish(metrics: dict | None = None) -> None:
    """For the `Trainer` path: write final `metrics` into the RUN STARTED BY THE WandbCallback, then finish it.

    transformers' `WandbCallback.on_train_end` does NOT finish the run, so after `trainer.train()` the run is
    still `wandb.run`; this is where per-step loss was auto-logged. We drop the final eval scalars into its
    summary and close it. Total no-op when logging was off, wandb is unusable, or no run is active -- so the
    per-step curve is never put at risk by a failure here.
    """
    if _WANDB is None:
        return
    try:
        run = getattr(_WANDB, "run", None)
        if run is None:
            return
        for k, v in (metrics or {}).items():
            try:
                run.summary[k] = v
            except Exception:
                pass
        run.finish()
    except Exception as e:
        _warn_once(f"summary_and_finish failed ({type(e).__name__}: {e})")


def default_project() -> str:
    """The project name to log under: $WANDB_PROJECT (set by `wandb_setup <family>`) else protocol's fallback."""
    fallback = getattr(_PROTO, "WANDB_FALLBACK_PROJECT", "scdistill")
    return os.environ.get("WANDB_PROJECT", fallback) or fallback
