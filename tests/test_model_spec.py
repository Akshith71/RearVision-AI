"""Tests for RearVisionNet-S architecture spec and cloud GPU notebook."""

import json
from pathlib import Path

from models.spec import build_rearvisionnet_s_spec, total_anchor_free_cells, total_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_rearvisionnet_s_spec_exact_shapes_and_params():
    specs = build_rearvisionnet_s_spec(input_size=320, num_classes=11, fpn_channels=96)
    by_name = {s.name: s for s in specs}

    # Multi-scale FPN head output dimensions
    assert by_name["head_p3_box_obj"].output_shape == (5, 40, 40)
    assert by_name["head_p3_cls"].output_shape == (11, 40, 40)
    assert by_name["head_p4_box_obj"].output_shape == (5, 20, 20)
    assert by_name["head_p4_cls"].output_shape == (11, 20, 20)
    assert by_name["head_p5_box_obj"].output_shape == (5, 10, 10)
    assert by_name["head_p5_cls"].output_shape == (11, 10, 10)

    assert total_anchor_free_cells(320) == 2100
    assert total_parameters(specs) == 1_148_112


def test_cloud_gpu_notebook_is_valid_json():
    nb_path = PROJECT_ROOT / "notebooks" / "00_cloud_gpu_setup.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 2
    source_all = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "torch.cuda.is_available()" in source_all
