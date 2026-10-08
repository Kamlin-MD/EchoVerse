"""End-to-end pipeline test on synthetic data.

Runs synthetic data generation, manifest building, fold generation, MAE
pretraining, encoder export, fine-tuning, checkpoint loading and labelled
evaluation, with no licensed data, GPU or network.

Assertions cover the artefacts and provenance each stage writes. No assertion is
made about metric values: one epoch of a small model on synthetic geometry
carries no information about model quality.

Marked ``slow``: run with ``pytest -m slow``, skip with ``pytest -m "not slow"``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tests.conftest import REPO_ROOT, run_script

pytestmark = pytest.mark.slow


def _write_cfg(base: Path, out: Path, overrides: dict) -> Path:
    """Copy a smoke config with paths redirected into the test's tmp dir."""
    cfg = yaml.safe_load(base.read_text())
    for dotted, value in overrides.items():
        node = cfg
        parts = dotted.split(".")
        for key in parts[:-1]:
            node = node.setdefault(key, {})
        node[parts[-1]] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run the pipeline once; the tests below assert on its artefacts.

    The scripts resolve config and data paths against the repo root, so the tmp
    workspace is symlinked in under a dotted name and removed on teardown.
    """
    work = tmp_path_factory.mktemp("pipeline")
    link_name = f".pytest_smoke_{work.name}"
    link = REPO_ROOT / link_name
    link.symlink_to(work, target_is_directory=True)
    try:
        rel = link_name  # repo-root-relative prefix

        # ---- 1. synthetic data -------------------------------------------------
        gen = run_script(
            "make_synthetic_dataset.py",
            "--out_dir", str(work / "data"), "--n_records", "8", "--seed", "0",
        )
        assert gen.returncode == 0, gen.stdout + gen.stderr

        # ---- 2. manifest from the records on disk -----------------------------
        built_manifest = work / "manifests" / "built.csv"
        build = run_script(
            "build_manifest.py",
            "--npz_dir", str(work / "data" / "npz"),
            "--labels", str(work / "data" / "manifests" / "synthetic_labelled.csv"),
            "--group_col", "group_id",
            "--out", str(built_manifest),
        )
        assert build.returncode == 0, build.stdout + build.stderr

        # ---- 3. cross-validation folds ----------------------------------------
        folds = work / "manifests" / "folds.csv"
        cv = run_script(
            "generate_cv_folds.py",
            "--manifest", str(built_manifest), "--out", str(folds),
            "--n_folds", "2", "--n_bins", "2", "--seed", "0",
        )
        assert cv.returncode == 0, cv.stdout + cv.stderr

        # ---- 4. pretraining ---------------------------------------------------
        _write_cfg(
            REPO_ROOT / "configs" / "smoke" / "pretrain_synthetic.yaml",
            work / "configs" / "pretrain.yaml",
            {
                "data.npz_dir": f"{rel}/data/npz",
                "data.flow_dir": f"{rel}/data/flow",
                "data.manifest": f"{rel}/data/manifests/synthetic_labelled.csv",
                "run.out_dir": f"{rel}/outputs/pretrain",
            },
        )
        pretrain = run_script("train_pretrain.py", "--config", f"{rel}/configs/pretrain.yaml")
        assert pretrain.returncode == 0, pretrain.stdout + pretrain.stderr

        # ---- 5. encoder export with embedding verification --------------------
        export = run_script(
            "export_encoder_checkpoint.py",
            "--src", f"{rel}/outputs/pretrain/checkpoints/last_pretrain.pt",
            "--dst", f"{rel}/outputs/pretrain/checkpoints/exported_encoder.pt",
            "--config", f"{rel}/configs/pretrain.yaml",
        )
        assert export.returncode == 0, export.stdout + export.stderr

        # ---- 6. fine-tuning from the exported encoder -------------------------
        _write_cfg(
            REPO_ROOT / "configs" / "smoke" / "finetune_synthetic.yaml",
            work / "configs" / "finetune.yaml",
            {
                "data.npz_dir": f"{rel}/data/npz",
                "data.manifest": f"{rel}/data/manifests/synthetic_labelled.csv",
                "run.out_dir": f"{rel}/outputs/finetune",
                "run.pretrained_encoder_ckpt": f"{rel}/outputs/pretrain/checkpoints/exported_encoder.pt",
            },
        )
        finetune = run_script("train_finetune_curve_mil.py", "--config", f"{rel}/configs/finetune.yaml")
        assert finetune.returncode == 0, finetune.stdout + finetune.stderr

        ckpts = sorted((work / "outputs" / "finetune" / "checkpoints").glob("*/best_finetune.pt"))
        assert ckpts, "fine-tuning produced no selected checkpoint"
        ckpt = ckpts[0]

        # ---- 7. labelled evaluation on the TEST split -------------------------
        evaluation = run_script(
            "eval_curve_mil.py",
            "--ckpt", f"{rel}/outputs/finetune/checkpoints/{ckpt.parent.name}/best_finetune.pt",
            "--norms", f"{rel}/outputs/finetune/checkpoints/{ckpt.parent.name}/norms.pt",
            "--npz_dir", f"{rel}/data/npz",
            "--manifest", f"{rel}/data/manifests/synthetic_labelled.csv",
            "--split", "TEST",
            "--window", "middle",
            "--out_dir", f"{rel}/outputs/eval_test",
            "--alpha", "8.0", "--batch_size", "2", "--num_workers", "0",
        )
        assert evaluation.returncode == 0, evaluation.stdout + evaluation.stderr

        yield {
            "work": work,
            "rel": rel,
            "manifest": work / "data" / "manifests" / "synthetic_labelled.csv",
            "built_manifest": built_manifest,
            "folds": folds,
            "ckpt_dir": ckpt.parent,
            "eval_dir": work / "outputs" / "eval_test",
            "pretrain_dir": work / "outputs" / "pretrain",
            "stdout": {
                "pretrain": pretrain.stdout,
                "export": export.stdout,
                "finetune": finetune.stdout,
                "eval": evaluation.stdout,
            },
        }
    finally:
        link.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Stage artefacts
# --------------------------------------------------------------------------

def test_preprocessing_and_manifest_stage(pipeline):
    npz = list((pipeline["work"] / "data" / "npz").glob("*.npz"))
    flow = list((pipeline["work"] / "data" / "flow").glob("*.npy"))
    assert len(npz) == 8
    assert len(flow) == 8
    assert pipeline["built_manifest"].exists()


def test_fold_generation_stage_records_its_level(pipeline):
    sidecar = pipeline["folds"].with_suffix(".folds.json")
    record = json.loads(sidecar.read_text())
    assert record["fold_level"] == "group", "manifest has group_id, so folds should be grouped"
    assert all(v == 0 for v in record["group_overlap_per_fold"].values())


def test_pretraining_stage_writes_encoder_and_provenance(pipeline):
    ckpt_dir = pipeline["pretrain_dir"] / "checkpoints"
    assert (ckpt_dir / "final_encoder_only.pt").exists()
    assert (ckpt_dir / "last_pretrain.pt").exists()

    record = json.loads((pipeline["pretrain_dir"] / "run_provenance.json").read_text())
    assert record["stage"] == "pretrain"
    assert record["dataset"]["manifest_sha256"]
    assert record["dataset"]["split"] == "TRAIN"
    # pretrain_split is set, so the regime is split-restricted, not transductive.
    assert "transductive" not in record["pretraining_regime"]


def test_encoder_export_stage_verified_equivalence(pipeline):
    assert "Embeddings match" in pipeline["stdout"]["export"]
    sidecar = pipeline["pretrain_dir"] / "checkpoints" / "exported_encoder.pt.provenance.json"
    record = json.loads(sidecar.read_text())
    assert record["verified_embedding_equivalence"] is True
    assert record["export_sha256"]


def test_finetuning_stage_loaded_the_encoder_and_applied_noise(pipeline):
    out = pipeline["stdout"]["finetune"]
    assert "Loaded encoder from" in out
    assert "[Label noise] level=medium" in out, "smoke config enables label noise"
    assert (pipeline["ckpt_dir"] / "best_finetune.pt").exists()
    assert (pipeline["ckpt_dir"] / "norms.pt").exists()


def test_finetuning_provenance_is_complete(pipeline):
    record = json.loads((pipeline["ckpt_dir"] / "run_provenance.json").read_text())
    assert record["stage"] == "finetune_phase1"
    assert record["seed"] == 0
    assert record["dataset"]["manifest_sha256"]
    assert record["dataset"]["split"] == "TRAIN"
    assert record["dataset"]["n_rows"] > 0
    assert record["effective_config"]["train"]["phase"] == 1
    assert record["checkpoint"]["source_checkpoint"]["checkpoint_sha256"]
    assert record["checkpoint"]["selected_checkpoint"]["checkpoint_sha256"]
    assert record["selection_metric"] == "val/crps_norm"
    assert record["best_epoch"] == 1
    assert record["dataset"]["label_noise_enabled"] is True


# --------------------------------------------------------------------------
# Evaluation outputs
# --------------------------------------------------------------------------

def test_evaluation_stage_writes_all_artefacts(pipeline):
    for name in ("predictions.csv", "metrics.json", "run_provenance.json"):
        assert (pipeline["eval_dir"] / name).exists(), f"missing {name}"


def test_evaluation_provenance_records_every_required_field(pipeline):
    record = json.loads((pipeline["eval_dir"] / "run_provenance.json").read_text())

    dataset = record["dataset"]
    assert dataset["manifest_sha256"], "manifest hash missing"
    assert dataset["split"] == "TEST", "split missing"
    assert dataset["n_rows"] > 0, "row count missing"
    assert "fold" in dataset

    assert record["seed"] is not None, "seed missing"
    assert record["effective_config"], "effective config missing"
    assert record["checkpoint"]["model"]["checkpoint_sha256"], "checkpoint hash missing"
    assert record["checkpoint"]["norms"]["checkpoint_sha256"], "norms hash missing"

    code = record["code"]
    assert code["package_version"] or code["git_commit"], "code version missing"

    assert record["split_isolation"]["split_isolation_checked"] is True
    assert record["split_isolation"]["n_evaluated_rows_also_in_train"] == 0
    assert record["n_evaluated_rows"] == dataset["n_rows"]


def test_metrics_json_embeds_the_provenance_block(pipeline):
    metrics = json.loads((pipeline["eval_dir"] / "metrics.json").read_text())
    assert "provenance" in metrics
    assert metrics["provenance"]["dataset"]["split"] == "TEST"
    assert metrics["n_valid"] == metrics["provenance"]["dataset"]["n_rows"]


def test_predictions_csv_is_stamped_with_provenance(pipeline):
    import pandas as pd

    df = pd.read_csv(pipeline["eval_dir"] / "predictions.csv")
    for col in (
        "prov_split", "prov_manifest_sha256", "prov_n_rows",
        "prov_checkpoint_sha256", "prov_code_version", "prov_seed",
    ):
        assert col in df.columns, f"predictions.csv missing {col}"
    assert set(df["prov_split"]) == {"TEST"}
    assert len(df) == int(df["prov_n_rows"].iloc[0])


def test_evaluation_scored_only_the_test_split(pipeline):
    import pandas as pd

    from echoverse_mae.data.manifest import load_manifest

    scored = set(pd.read_csv(pipeline["eval_dir"] / "predictions.csv")["stem"].astype(str))
    train = set(load_manifest(pipeline["manifest"], split="TRAIN").stems)
    test = set(load_manifest(pipeline["manifest"], split="TEST").stems)
    assert scored == test
    assert not scored & train


# --------------------------------------------------------------------------
# CLI guards
# --------------------------------------------------------------------------

def test_evaluation_without_split_is_refused(pipeline):
    rel, ckpt_dir = pipeline["rel"], pipeline["ckpt_dir"]
    result = run_script(
        "eval_curve_mil.py",
        "--ckpt", f"{rel}/outputs/finetune/checkpoints/{ckpt_dir.name}/best_finetune.pt",
        "--norms", f"{rel}/outputs/finetune/checkpoints/{ckpt_dir.name}/norms.pt",
        "--npz_dir", f"{rel}/data/npz",
        "--manifest", f"{rel}/data/manifests/synthetic_labelled.csv",
        "--window", "middle",
        "--out_dir", f"{rel}/outputs/eval_nosplit",
        "--alpha", "8.0", "--num_workers", "0",
    )
    assert result.returncode != 0, "labelled evaluation ran without --split"
    assert "requires --split" in result.stderr
    assert not (pipeline["work"] / "outputs" / "eval_nosplit" / "metrics.json").exists(), (
        "a rejected evaluation wrote metrics"
    )


def test_evaluation_of_train_split_is_refused_without_acknowledgement(pipeline):
    rel, ckpt_dir = pipeline["rel"], pipeline["ckpt_dir"]
    result = run_script(
        "eval_curve_mil.py",
        "--ckpt", f"{rel}/outputs/finetune/checkpoints/{ckpt_dir.name}/best_finetune.pt",
        "--norms", f"{rel}/outputs/finetune/checkpoints/{ckpt_dir.name}/norms.pt",
        "--npz_dir", f"{rel}/data/npz",
        "--manifest", f"{rel}/data/manifests/synthetic_labelled.csv",
        "--split", "TRAIN", "--window", "middle",
        "--out_dir", f"{rel}/outputs/eval_train",
        "--alpha", "8.0", "--num_workers", "0",
    )
    assert result.returncode != 0
    assert "not a held-out result" in result.stderr


def test_label_free_inference_runs_on_an_unlabelled_manifest(pipeline):
    """A cohort with no volumes is the reason --inference_only exists.

    External cohorts commonly publish EF but not EDV/ESV, which leaves the
    manifest with no label columns at all. The entropy window path handled
    that; every other window path dropped each row as unlabelled and then
    failed on the empty result, so the compute-matched baseline could not be
    run on such a cohort.
    """
    import pandas as pd

    rel, ckpt_dir, work = pipeline["rel"], pipeline["ckpt_dir"], pipeline["work"]

    stems = pd.read_csv(work / "data" / "manifests" / "synthetic_labelled.csv")["stem"]
    unlabelled = work / "data" / "manifests" / "synthetic_stems_only.csv"
    stems.to_frame("stem").to_csv(unlabelled, index=False)

    result = run_script(
        "eval_curve_mil.py",
        "--ckpt", f"{rel}/outputs/finetune/checkpoints/{ckpt_dir.name}/best_finetune.pt",
        "--norms", f"{rel}/outputs/finetune/checkpoints/{ckpt_dir.name}/norms.pt",
        "--npz_dir", f"{rel}/data/npz",
        "--manifest", f"{rel}/data/manifests/synthetic_stems_only.csv",
        "--inference_only", "--window", "middle",
        "--out_dir", f"{rel}/outputs/eval_inference_only",
        "--alpha", "8.0", "--num_workers", "0",
    )
    assert result.returncode == 0, result.stdout + result.stderr

    out = work / "outputs" / "eval_inference_only"
    preds = pd.read_csv(out / "predictions.csv")
    assert len(preds) == len(stems), "unlabelled rows were dropped"
    assert preds["edv_q0.50_ml"].notna().all()

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["inference_only"] is True
    assert metrics["n_valid"] == 0
    assert metrics["n_total"] == len(stems)
    # Sharpness needs no reference and is still reported; anything that scores
    # against one must be absent rather than silently NaN.
    assert "edv_sharpness_90" in metrics
    for gt_only in ("crps_edv_ml", "ef_mae", "edv_cov50", "edv_bias_ml"):
        assert gt_only not in metrics, f"{gt_only} computed without labels"
