import numpy as np
import pandas as pd
import pytest

from echoverse_mae.inference.window_policy import (
    POLICIES, ef_and_sigma, paired_summary, risk_coverage, select_windows, study_policies,
)

TAUS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


def test_labels_only_change_oracle():
    starts, scores, sigma, predicted = [0, 16, 32], [0.2, 0.9, 0.4], [3, 5, 1], [30, 50, 70]
    for policy in POLICIES:
        first = select_windows(policy, starts, scores, sigma, predicted, 30)
        second = select_windows(policy, starts, scores, sigma, predicted, 70)
        if policy == "oracle_ef":
            assert first.tolist() == [0] and second.tolist() == [2]
        else:
            np.testing.assert_array_equal(first, second)
    assert select_windows("min_sigma", starts, scores, sigma, predicted, 30).tolist() == [2]
    assert select_windows("entropy_top3", starts, scores, sigma, predicted, 30).tolist() == [1, 2, 0]


def test_stable_ties_and_small_candidate_sets():
    for policy in POLICIES:
        selected = select_windows(policy, [0], [0.2], [1], [40], 45)
        assert selected.tolist() == [0]
    assert select_windows("entropy_top3", [0, 16], [1, 1], [2, 2], [40, 40], 40).tolist() == [0, 1]


def _study(stem="one", group="patient1"):
    edv = np.array([[80, 90, 100, 110, 120], [100, 110, 120, 130, 140]], dtype=float)
    esv = np.array([[30, 35, 40, 45, 50], [50, 55, 60, 65, 70]], dtype=float)
    return study_policies(stem, group, edv, esv, np.array([0, 16]), [0.2, 0.8], TAUS, 100, 40)


def test_quantile_ensemble_and_paired_bootstrap():
    frame = _study()
    ensemble = frame[frame.policy == "entropy_top3"].iloc[0]
    assert ensemble.edv_pred_ml == 110
    assert ensemble.esv_pred_ml == 50
    assert ensemble.ef_pred_pct == pytest.approx(100 * (1 - 50 / 110))
    assert ensemble.ef_pred_pct != pytest.approx((60 + 50) / 2)
    joined = pd.concat([frame, _study("two", "patient1"), _study("three", "patient2")])
    summary = paired_summary(joined, n_boot=20)
    baseline = summary[summary.policy == "entropy_top3"]
    assert (baseline.delta_vs_top3 == 0).all()
    assert (baseline.delta_ci_low == 0).all()
    assert (summary.n_groups == 2).all()
    with pytest.raises(ValueError, match="same study set"):
        paired_summary(joined.iloc[1:], n_boot=20)


def test_sigma_matches_existing_confidence_script(tmp_path):
    import runpy
    from pathlib import Path

    existing = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/derive_ef_uncertainty.py"))
    edv = np.array([[80., 90., 100., 110., 120.]])
    esv = np.array([[30., 35., 40., 45., 50.]])
    row = {"stem": ["example"], "edv_true_ml": [100], "esv_true_ml": [40]}
    for index, tau in enumerate(TAUS):
        row[f"edv_q{tau:.2f}_ml"] = edv[:, index]
        row[f"esv_q{tau:.2f}_ml"] = esv[:, index]
    path = tmp_path / "predictions.csv"
    pd.DataFrame(row).to_csv(path, index=False)
    result = existing["load_predictions"](path)
    predicted, sigma = ef_and_sigma(edv, esv, TAUS)
    np.testing.assert_allclose(sigma, result.sigma_ef_pp)
    np.testing.assert_allclose(predicted, result.ef_pred_pct)


def test_risk_coverage_retains_ties_and_excludes_oracle():
    frame = pd.concat([_study(), _study("two", "patient2")])
    risk = risk_coverage(frame)
    assert "oracle_ef" not in set(risk.policy)
    assert (risk.coverage == 1).all()


def test_invalid_predictions_are_not_silently_clipped():
    with pytest.raises(ValueError, match="non-positive"):
        ef_and_sigma(np.zeros((1, 5)), np.ones((1, 5)), TAUS)


def test_candidate_inference_retains_window_geometry_and_short_padding():
    import runpy
    from pathlib import Path
    import torch
    from echoverse_mae.models import EchoVerseViViTQuantileCurveMIL
    from echoverse_mae.utils.normalization import ZScoreNorm

    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval_window_policies.py"))
    model = EchoVerseViViTQuantileCurveMIL(
        tubelet=(2, 8, 8), input_shape=(1, 4, 16, 16), enc_dim=32, enc_depth=2,
        enc_heads=2, enc_mlp=64, head_hidden=16, num_quantiles=5, return_pool_weights=True,
    ).eval()
    for length in (3, 8):
        arrays = runner["infer_windows"](model, ZScoreNorm(mean=100, std=20),
                                        np.ones((length, 16, 16), dtype=np.float32),
                                        torch.device("cpu"), 2, 2, TAUS, False)
        assert arrays["edv_q_ml"].shape[-1] == 5
        assert arrays["v_q_ml"].shape[1:] == (5, 2)
        assert arrays["frame_indices"].shape[1] == 4
        if length == 3:
            assert arrays["frame_indices"].tolist() == [[0, 1, 2, -1]]
        np.testing.assert_array_equal(arrays["w_ed"].argmax(-1), arrays["v_q_ml"].argmax(-1))
        np.testing.assert_array_equal(arrays["w_es"].argmax(-1), arrays["v_q_ml"].argmin(-1))


def test_analysis_cache_roundtrip_and_integrity(tmp_path):
    import runpy
    from pathlib import Path
    from echoverse_mae.data.manifest import sha256_file

    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/eval_window_policies.py"))
    (tmp_path / "windows").mkdir()
    cache = tmp_path / "windows" / "001.npz"
    np.savez_compressed(cache, edv_q_ml=np.array([[80, 90, 100, 110, 120]]),
                        esv_q_ml=np.array([[30, 35, 40, 45, 50]]), taus=TAUS,
                        starts=[0], entropy_score=[0.5], temporal_stride=[1],
                        w_ed=np.ones((1, 5, 2)) / 2, w_es=np.ones((1, 5, 2)) / 2)
    pd.DataFrame([{"stem": "001", "group_id": "001", "edv_true_ml": 100, "esv_true_ml": 40,
                   "cache_sha256": sha256_file(cache)}]).to_csv(tmp_path / "cache_manifest.csv", index=False)
    runner["analyse"](tmp_path, 20, 42)
    predictions = pd.read_csv(tmp_path / "policy_predictions.csv", dtype={"stem": str})
    assert set(predictions.policy) == set(POLICIES)
    assert set(predictions.stem) == {"001"}
    assert (predictions.edv_error_ml == 0).all()
    assert (predictions.esv_error_ml == 0).all()
    assert (tmp_path / "risk_coverage.csv").exists()
    cache.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        runner["analyse"](tmp_path, 20, 42)