"""Phase 2 tests for RearVisionNet-S, losses, NMS, metrics, checkpoints, and overfit."""

from pathlib import Path

import numpy as np
import torch

from models.rearvision_net import RearVisionNet
from models.spec import build_rearvisionnet_s_spec, total_parameters
from training.losses import RearVisionLoss, ciou_loss
from training.metrics import evaluate_detections
from training.train import load_checkpoint, save_checkpoint, set_seed


def test_rearvisionnet_exact_parameter_count():
    model = RearVisionNet(num_classes=11, fpn_channels=96)
    spec_total = total_parameters(build_rearvisionnet_s_spec(input_size=320, num_classes=11, fpn_channels=96))
    assert model.count_parameters() == spec_total
    assert model.count_parameters() == 1_148_112


def test_forward_shapes_and_predict():
    model = RearVisionNet(num_classes=11, fpn_channels=96)
    x = torch.randn(2, 3, 320, 320)
    outputs = model(x)
    assert len(outputs) == 3

    expected_hw = [(40, 40), (20, 20), (10, 10)]
    for (box_obj, cls_logits), (gh, gw) in zip(outputs, expected_hw):
        assert box_obj.shape == (2, 5, gh, gw)
        assert cls_logits.shape == (2, 11, gh, gw)

    preds = model.predict(x, conf_threshold=0.05, iou_threshold=0.45, max_detections=20)
    assert len(preds) == 2
    for p in preds:
        assert p["boxes"].ndim == 2 and p["boxes"].shape[1] == 4
        assert p["scores"].ndim == 1
        assert p["class_ids"].ndim == 1


def test_ciou_loss_properties():
    box = torch.tensor([[10.0, 20.0, 80.0, 120.0]])
    shifted = torch.tensor([[50.0, 60.0, 120.0, 160.0]])
    assert ciou_loss(box, box).item() < 1e-5
    assert ciou_loss(box, shifted).item() > 0.3


def test_missing_class_mask_blocks_gradient():
    model = RearVisionNet(num_classes=11, fpn_channels=96)
    criterion = RearVisionLoss(num_classes=11)
    x = torch.randn(1, 3, 320, 320)
    boxes = [torch.tensor([[100.0, 100.0, 160.0, 160.0]])]
    labels = [torch.tensor([1], dtype=torch.long)]  # Car
    # Mask out class 6 (Dog) and class 8 (Pole)
    class_mask = torch.ones((1, 11), dtype=torch.float32)
    class_mask[0, 6] = 0.0
    class_mask[0, 8] = 0.0

    outputs = model(x)
    losses = criterion(outputs, boxes, labels, class_mask, img_size=(320, 320))
    losses["loss"].backward()

    # The P4 head (stride 16) receives this 60x60 box; its masked class biases must get 0 grad.
    cls_bias_grad = model.head.heads[1].cls_pred.bias.grad
    assert cls_bias_grad is not None
    assert cls_bias_grad[6].item() == 0.0
    assert cls_bias_grad[8].item() == 0.0
    assert abs(cls_bias_grad[1].item()) > 0.0


def test_evaluation_metrics_perfect_and_empty():
    gt = [{"boxes": np.array([[10, 10, 60, 80]], dtype=np.float32), "class_ids": np.array([0])}]
    perfect_pred = [
        {
            "boxes": np.array([[10, 10, 60, 80]], dtype=np.float32),
            "scores": np.array([0.95], dtype=np.float32),
            "class_ids": np.array([0]),
        }
    ]
    m = evaluate_detections(perfect_pred, gt, num_classes=11)
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.map50 == 1.0
    assert m.map50_95 == 1.0

    empty_pred = [
        {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "class_ids": np.zeros((0,), dtype=np.int64),
        }
    ]
    m0 = evaluate_detections(empty_pred, gt, num_classes=11)
    assert m0.recall == 0.0
    assert m0.map50 == 0.0


def test_checkpoint_roundtrip(tmp_path: Path):
    model = RearVisionNet(num_classes=11, fpn_channels=96)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_path = save_checkpoint(
        tmp_path / "test.pt", model, opt, epoch=3, config={"seed": 42}, best_loss=1.23
    )

    model2 = RearVisionNet(num_classes=11, fpn_channels=96)
    ckpt = load_checkpoint(ckpt_path, model2)
    assert ckpt["epoch"] == 3
    assert ckpt["best_loss"] == 1.23
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_tiny_synthetic_overfit_reduces_loss():
    set_seed(42)
    model = RearVisionNet(num_classes=11, fpn_channels=96)
    criterion = RearVisionLoss(num_classes=11)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    images = torch.randn(2, 3, 320, 320)
    boxes = [
        torch.tensor([[80.0, 90.0, 150.0, 170.0]]),
        torch.tensor([[160.0, 100.0, 260.0, 220.0]]),
    ]
    labels = [
        torch.tensor([0], dtype=torch.long),
        torch.tensor([1], dtype=torch.long),
    ]
    masks = torch.ones((2, 11), dtype=torch.float32)

    losses_seen: list[float] = []
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        out = model(images)
        loss_dict = criterion(out, boxes, labels, masks, img_size=(320, 320))
        loss_dict["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        losses_seen.append(float(loss_dict["loss"].item()))

    assert np.isfinite(losses_seen[-1])
    assert losses_seen[-1] < losses_seen[0] * 0.8
