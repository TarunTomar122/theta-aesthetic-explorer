"""Full pipeline on CPU: real tiny Theta + LoRA bank + CRN generate + (Playwright if present) + report + resume."""
import json

import pytest

from tests.test_renderer import _chromium_available

pytestmark = pytest.mark.skipif(not _chromium_available(), reason="playwright chromium not installed")


@pytest.mark.parametrize("space", ["theta", "raw", "best_of_n"])
def test_dry_run_and_resume(space, tmp_path):
    import run_ttt

    rd = tmp_path / space
    args = ["--dry-run", "--space", space, "--run-dir", str(rd), "--rounds", "2", "--pairs", "2"]
    assert run_ttt.main(args) == 0
    j = [json.loads(l) for l in (rd / "journal.jsonl").read_text().splitlines()]
    assert [x["round"] for x in j] == [0, 1]
    for f in ("report.html", "evolution_grid.png", "scores.png", "config.json", "state.pt"):
        assert (rd / f).exists(), f
    if space == "theta":
        assert (rd / "delta_z.pt").exists() and (rd / "adapter_final" / "adapter_model.safetensors").exists()
    if space == "raw":
        assert (rd / "delta_w.pt").exists()
    if space != "best_of_n":  # elitist ES (default on) persists its trust-region state for resume
        import torch

        st = torch.load(rd / "state.pt", map_location="cpu", weights_only=False)
        assert st["best_center"] is not None and st["best_center_score"] >= max(x["center_score"] for x in j)
        assert {"lr_mult", "prev_center_score", "n_rollbacks"} <= set(st["es"])
        assert all({"n_elite", "rolled_back"} <= set(x["es"]) for x in j)
    assert run_ttt.main(args[:-4] + ["--rounds", "3", "--pairs", "2"]) == 0  # resumes at round 2
    j = [json.loads(l) for l in (rd / "journal.jsonl").read_text().splitlines()]
    assert [x["round"] for x in j] == [0, 1, 2]
