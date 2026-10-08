"""Run tracking: a local record always, Weights & Biases when enabled.

Every stage of the pipeline records the same thing twice. The local record is a
newline-delimited JSON file under the run's output directory and is the
authoritative artefact: it needs no account, no network, and no service that has
to still exist when someone reproduces the work. The Weights & Biases mirror is
for live monitoring and cross-run comparison during development.

Enabling
--------
W&B is on when the config says so *and* the environment does not veto it::

    wandb:
      enable: true
      project: echoverse-pretraining

    ECHOVERSE_DISABLE_WANDB=1    # veto, whatever the config says

The veto exists so a published configuration can stay exactly as it was run
while a third party reproduces it without an account. ``RunTracker`` degrades to
local-only if the package is absent or ``wandb.init`` fails, so a tracking
outage never takes a training run with it.

Usage
-----
    tracker = RunTracker.from_config(cfg, out_dir=out_dir, default_name="pretrain")
    tracker.log({"train/loss": 0.31}, step=global_step)
    tracker.log_image("val/recon", panel, caption="epoch 40")
    tracker.set_summary("val/crps_norm_best", 0.194)
    tracker.finish()
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

DISABLE_ENV_VAR = "ECHOVERSE_DISABLE_WANDB"


def wandb_vetoed() -> bool:
    """True when the environment vetoes W&B regardless of configuration."""
    return os.environ.get(DISABLE_ENV_VAR, "").strip().lower() in {"1", "true", "yes", "on"}


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of a metric value to something json can hold."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    for attr in ("item", "tolist"):
        if hasattr(value, attr):
            try:
                return _jsonable(getattr(value, attr)())
            except Exception:  # noqa: BLE001 - fall through to repr
                pass
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return repr(value)


class RunTracker:
    """Mirror run metrics to a local JSONL file and, optionally, to W&B."""

    def __init__(
        self,
        out_dir: Path | str,
        *,
        use_wandb: bool = False,
        project: Optional[str] = None,
        name: Optional[str] = None,
        group: Optional[str] = None,
        job_type: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        config: Optional[Dict[str, Any]] = None,
        resume_id: Optional[str] = None,
        subdir: str = "tracking",
    ):
        self.dir = Path(out_dir) / subdir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.dir / "metrics.jsonl"
        self.meta_path = self.dir / "run_meta.json"
        self.summary_path = self.dir / "summary.json"

        self._summary: Dict[str, Any] = {}
        self._started = time.time()
        self.run = None
        self.wandb = None

        vetoed = wandb_vetoed()
        self.wandb_enabled = bool(use_wandb) and not vetoed
        wandb_status = "disabled"

        if use_wandb and vetoed:
            wandb_status = f"vetoed by {DISABLE_ENV_VAR}"
            print(f"[tracking] W&B {wandb_status}; recording locally only.")

        if self.wandb_enabled:
            try:
                import wandb  # noqa: PLC0415 - optional dependency, imported on demand

                self.wandb = wandb
                self.run = wandb.init(
                    project=project,
                    name=name,
                    group=group,
                    job_type=job_type,
                    tags=list(tags) if tags else [],
                    config=config or {},
                    id=resume_id,
                    resume="allow" if resume_id else None,
                )
                wandb_status = f"online (run {self.run.id})"
            except Exception as exc:  # noqa: BLE001 - tracking must never kill a run
                self.wandb_enabled = False
                self.run = None
                wandb_status = f"unavailable ({type(exc).__name__}: {exc})"
                print(f"[tracking] W&B {wandb_status}; recording locally only.")

        self.meta = {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "name": name,
            "project": project,
            "group": group,
            "job_type": job_type,
            "tags": list(tags) if tags else [],
            "wandb": wandb_status,
            "wandb_run_id": self.run.id if self.run is not None else None,
            "wandb_run_url": getattr(self.run, "url", None) if self.run is not None else None,
            "config": _jsonable(config or {}),
        }
        self.meta_path.write_text(json.dumps(self.meta, indent=2) + "\n")
        print(f"[tracking] local record: {self.metrics_path}   W&B: {wandb_status}")

    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: Dict[str, Any],
        out_dir: Path | str,
        *,
        default_name: str = "run",
        default_project: Optional[str] = None,
        extra_config: Optional[Dict[str, Any]] = None,
    ) -> "RunTracker":
        """Build a tracker from a config's ``wandb`` block."""
        wcfg = cfg.get("wandb", {}) or {}
        merged = dict(cfg)
        if extra_config:
            merged.update(extra_config)
        return cls(
            out_dir,
            use_wandb=bool(wcfg.get("enable", False)),
            project=wcfg.get("project", default_project),
            name=wcfg.get("name", cfg.get("run", {}).get("name", default_name)),
            group=wcfg.get("group"),
            job_type=wcfg.get("job_type"),
            tags=wcfg.get("tags", []),
            config=merged,
            resume_id=wcfg.get("resume_id"),
        )

    # ------------------------------------------------------------------
    @property
    def run_id(self) -> Optional[str]:
        return self.run.id if self.run is not None else None

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Record a metric dict locally and, when enabled, to W&B."""
        record = {"_step": step, "_elapsed_s": round(time.time() - self._started, 3)}
        record.update({k: _jsonable(v) for k, v in metrics.items()})
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        if self.run is not None:
            try:
                self.run.log(metrics, step=step)
            except Exception as exc:  # noqa: BLE001
                print(f"[tracking] W&B log failed ({type(exc).__name__}: {exc}); "
                      "continuing with the local record.")

    def log_image(self, key: str, image: Any, caption: str = "", step: Optional[int] = None) -> None:
        """Send a panel to W&B. Images are not duplicated into the JSONL."""
        if self.run is None or self.wandb is None:
            return
        try:
            self.run.log({key: self.wandb.Image(image, caption=caption)}, step=step)
        except Exception as exc:  # noqa: BLE001
            print(f"[tracking] W&B image log failed ({type(exc).__name__}: {exc}).")

    def set_summary(self, key: str, value: Any) -> None:
        self._summary[key] = _jsonable(value)
        self.summary_path.write_text(json.dumps(self._summary, indent=2) + "\n")
        if self.run is not None:
            try:
                self.run.summary[key] = value
            except Exception:  # noqa: BLE001
                pass

    def define_metric(self, name: str, step_metric: Optional[str] = None) -> None:
        if self.wandb is None or self.run is None:
            return
        try:
            self.wandb.define_metric(name, step_metric=step_metric) if step_metric \
                else self.wandb.define_metric(name)
        except Exception:  # noqa: BLE001
            pass

    def finish(self) -> None:
        self._summary.setdefault("wall_clock_s", round(time.time() - self._started, 1))
        self.summary_path.write_text(json.dumps(self._summary, indent=2) + "\n")
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:  # noqa: BLE001
                pass
            self.run = None

    def __enter__(self) -> "RunTracker":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.finish()
