"""Step 1 — Rigorous dataset audit & visual contact-sheet generator."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from core.types import DatasetSampleRecord
from data_pipeline.visualize import draw_sample_annotations


@dataclass(frozen=True)
class AuditReport:
    num_records: int
    num_sessions: int
    missing_image_files: int
    dimension_mismatches: int
    empty_images: int
    total_boxes: int
    invalid_boxes: int
    out_of_bounds_boxes: int
    possibly_normalized_boxes: int
    class_counts: dict[int, int]
    underrepresented_classes: list[int]
    box_height_px_stats: dict[str, float]


def audit_records(
    records: Sequence[DatasetSampleRecord],
    num_classes: int = 11,
    verify_image_dims: bool = True,
    max_dim_checks: int = 200,
    min_class_boxes: int = 20,
) -> AuditReport:
    """Audit annotation integrity, coordinate scale, class balance, and pairing."""
    missing_files = 0
    dim_mismatches = 0
    empty_images = 0
    total_boxes = 0
    invalid_boxes = 0
    oob_boxes = 0
    norm_suspect = 0
    class_counts: Counter[int] = Counter()
    heights: list[float] = []
    sessions: set[str] = set()

    dim_checked = 0
    for rec in records:
        sessions.add(rec.session_id)
        img_path = Path(rec.image_path)
        if not img_path.exists():
            missing_files += 1
        elif verify_image_dims and dim_checked < max_dim_checks:
            img = cv2.imread(str(img_path))
            dim_checked += 1
            if img is None:
                missing_files += 1
            else:
                ih, iw = img.shape[:2]
                if ih != rec.height or iw != rec.width:
                    dim_mismatches += 1

        if not rec.boxes:
            empty_images += 1
            continue

        for box in rec.boxes:
            total_boxes += 1
            x1, y1, x2, y2 = box.bbox_xyxy
            bw = x2 - x1
            bh = y2 - y1

            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.01 and max(rec.width, rec.height) > 10:
                norm_suspect += 1

            if bw <= 0.0 or bh <= 0.0 or not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                invalid_boxes += 1
                continue

            if x1 < 0.0 or y1 < 0.0 or x2 > rec.width + 0.5 or y2 > rec.height + 0.5:
                oob_boxes += 1

            class_counts[box.class_id] += 1
            heights.append(bh)

    underrep = [cid for cid in range(num_classes) if class_counts.get(cid, 0) < min_class_boxes]
    if heights:
        h_arr = np.asarray(heights, dtype=np.float32)
        h_stats = {
            "min": float(h_arr.min()),
            "p10": float(np.percentile(h_arr, 10)),
            "median": float(np.median(h_arr)),
            "p90": float(np.percentile(h_arr, 90)),
            "max": float(h_arr.max()),
        }
    else:
        h_stats = {"min": 0.0, "p10": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}

    return AuditReport(
        num_records=len(records),
        num_sessions=len(sessions),
        missing_image_files=missing_files,
        dimension_mismatches=dim_mismatches,
        empty_images=empty_images,
        total_boxes=total_boxes,
        invalid_boxes=invalid_boxes,
        out_of_bounds_boxes=oob_boxes,
        possibly_normalized_boxes=norm_suspect,
        class_counts={cid: int(class_counts.get(cid, 0)) for cid in range(num_classes)},
        underrepresented_classes=underrep,
        box_height_px_stats=h_stats,
    )


def format_audit_report(report: AuditReport, id_to_name: Optional[dict[int, str]] = None) -> str:
    """Format an AuditReport as a readable engineering summary."""
    lines = [
        "=== RearVision AI Dataset Audit Report ===",
        f"Records: {report.num_records} | Sessions: {report.num_sessions} | Empty images: {report.empty_images}",
        f"Missing/unreadable images: {report.missing_image_files} | Dimension mismatches: {report.dimension_mismatches}",
        f"Total boxes: {report.total_boxes} | Invalid: {report.invalid_boxes} | Out-of-bounds: {report.out_of_bounds_boxes} | Suspected normalized: {report.possibly_normalized_boxes}",
        f"Box height (px): min={report.box_height_px_stats['min']:.1f}, p10={report.box_height_px_stats['p10']:.1f}, median={report.box_height_px_stats['median']:.1f}, p90={report.box_height_px_stats['p90']:.1f}, max={report.box_height_px_stats['max']:.1f}",
        "",
        "Class Distribution:",
    ]
    total = max(report.total_boxes, 1)
    for cid, count in report.class_counts.items():
        name = id_to_name.get(cid, f"class_{cid}") if id_to_name else f"class_{cid}"
        pct = 100.0 * count / total
        flag = "  <-- UNDERREPRESENTED" if cid in report.underrepresented_classes else ""
        lines.append(f"  {cid:2d} {name:<16}: {count:6d} ({pct:5.2f}%){flag}")
    return "\n".join(lines)


def build_contact_sheet(
    records: Sequence[DatasetSampleRecord],
    output_path: str | Path,
    max_samples: int = 100,
    cols: int = 10,
    cell_size: tuple[int, int] = (256, 144),
    seed: int = 42,
) -> Path:
    """Render a grid contact sheet of up to `max_samples` random annotated images."""
    valid = [r for r in records if Path(r.image_path).exists()]
    if not valid:
        raise ValueError("No existing image files available for contact sheet.")

    rng = random.Random(seed)
    chosen = valid if len(valid) <= max_samples else rng.sample(valid, max_samples)
    cw, ch = cell_size
    rows = math.ceil(len(chosen) / cols)
    sheet = np.zeros((rows * ch, cols * cw, 3), dtype=np.uint8)

    for idx, rec in enumerate(chosen):
        vis = draw_sample_annotations(rec)
        thumb = cv2.resize(vis, (cw, ch), interpolation=cv2.INTER_AREA)
        r = idx // cols
        c = idx % cols
        sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = thumb

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), sheet):
        raise IOError(f"Failed to save contact sheet to {out}")
    return out
