"""Tests for driving-safe augmentation, warmup scheduler, BatchNorm refresh, and HUD scaling."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from alerts.visual_alert import VisualAlertRenderer
from core.types import AnnotationBox, DatasetSampleRecord, DistanceEstimate, RiskAssessment, TrackState
from data_pipeline.dataset import RearVisionDataset, _augment_image_and_boxes, rearvision_collate_fn
from models.rearvision_net import RearVisionNet
from training.train import build_warmup_cosine_scheduler, update_batchnorm_stats


def test_augment_preserves_shapes_and_valid_boxes():
    img = np.full((240, 320, 3), 100, dtype=np.uint8)
    boxes = np.array([[40.0, 60.0, 120.0, 180.0]], dtype=np.float32)
    for _ in range(10):
        aug_img, aug_boxes = _augment_image_and_boxes(img, boxes)
        assert aug_img.shape == img.shape
        assert aug_img.dtype == np.uint8
        assert aug_boxes.shape == boxes.shape
        assert aug_boxes[0, 2] > aug_boxes[0, 0]
        assert aug_boxes[0, 3] > aug_boxes[0, 1]


def test_warmup_cosine_scheduler_curve():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = build_warmup_cosine_scheduler(opt, total_epochs=10, warmup_epochs=3, min_lr_ratio=0.1)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1] < lrs[2]  # linear warmup rises
    assert abs(lrs[2] - 1.0) < 1e-6
    assert lrs[-1] < lrs[2]          # cosine decays


def test_update_batchnorm_stats_restores_eval_mode(tmp_path):
    import cv2

    img_path = tmp_path / "img.jpg"
    cv2.imwrite(str(img_path), np.full((320, 320, 3), 80, dtype=np.uint8))
    rec = DatasetSampleRecord(
        image_id="r1",
        image_path=str(img_path),
        width=320,
        height=320,
        session_id="s1",
        dataset_name="bdd100k",
        boxes=[AnnotationBox((50.0, 50.0, 150.0, 150.0), 1, "Car", "car")],
        present_classes=(1,),
        missing_classes=tuple(i for i in range(11) if i != 1),
    )
    ds = RearVisionDataset([rec], num_classes=11, image_size=(320, 320), augment=True)
    loader = DataLoader(ds, batch_size=1, collate_fn=rearvision_collate_fn)
    model = RearVisionNet(num_classes=11)
    model.eval()
    update_batchnorm_stats(model, loader, torch.device("cpu"))
    assert model.training is False


def test_visual_alert_renderer_handles_tiny_and_hd_frames():
    renderer = VisualAlertRenderer()
    trk = TrackState(1, 1, "Car", (40.0, 60.0, 120.0, 140.0), None, 0.9, (0.0, 0.0), (0.0, 0.0))
    dists = {1: DistanceEstimate(1, 5.2, 0.5, "geometric", False)}
    risks = [RiskAssessment(1, "SAFE", None, False, "clear", 0.9)]
    for h, w in ((200, 200), (720, 1280)):
        out = renderer.render(np.zeros((h, w, 3), dtype=np.uint8), "driving", [trk], dists, risks, latency_ms=9.1)
        assert out.shape == (h, w, 3)
