import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloudshadow.config import Config
from main import cmd_bench, cmd_gen, cmd_train, cmd_validate


def _small_cfg(out_dir):
    return Config(
        n_stations=12,
        days=8,
        holdout_days=2,
        epochs=2,
        batch_size=256,
        out_dir=str(out_dir),
    )


def test_end_to_end(tmp_path):
    cfg = _small_cfg(tmp_path)
    cmd_gen(cfg)
    cmd_train(cfg)
    assert cmd_validate(cfg), "三席与单席对齐差距超过容差"
    assert cmd_bench(cfg), "吞吐低于 4 万条/分钟"


def test_alignment_report_values(tmp_path):
    import json

    cfg = _small_cfg(tmp_path)
    cmd_gen(cfg)
    cmd_train(cfg)
    assert cmd_validate(cfg)
    report = json.loads((tmp_path / "alignment_report.json").read_text())
    assert report["n_matched"] == cfg.n_stations * cfg.holdout_days * cfg.slots_per_day
    assert report["n_single_only"] == 0 and report["n_three_only"] == 0
    assert report["max_abs_diff_kw"] <= cfg.tol_kw


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_end_to_end(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_alignment_report_values(Path(d))
    print("OK")
