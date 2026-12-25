"""Pseudo-label & merge script for adding road hazards (Pothole, Traffic Cone, Barrier).

Problem solved:
    If you fine-tune YOLO26s on a pothole-only dataset, unlabeled cars/people in
    those images are treated as background and the model forgets them.

Solution:
    1. Load your trained 11-class teacher model (e.g. yolo26s_640_full_ep50_cls1.0_best.pt).
    2. For each image in the hazard dataset:
       - Keep all ground-truth hazard boxes, remapped to v2 IDs (11=Pothole, 12=Traffic Cone, 13=Barrier).
       - Run the teacher model to auto-label existing classes (0..10) at high confidence.
       - Write combined YOLO label files.
    3. Optionally link/copy an existing BDD100K YOLO export into the same merged dataset
       and write a ready-to-train 14-class `data.yaml`.

Example usage:
    python -m data_pipeline.pseudo_label_merge \
        --teacher checkpoints/yolo26s_640_full_ep50_cls1.0_best.pt \
        --hazard-images datasets/potholes/images/train \
        --hazard-labels datasets/potholes/labels/train \
        --class-map "0:11" \
        --output datasets/merged_v2_hazards \
        --base-yolo-dir /kaggle/working/bdd100k_yolo_export_full_s42
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_class_map(raw: str) -> dict[int, int]:
    """Parse comma-separated 'src_id:dst_id' pairs, e.g. '0:11,1:12'."""
    mapping: dict[int, int] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        src, dst = pair.split(":")
        mapping[int(src.strip())] = int(dst.strip())
    return mapping


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def _load_taxonomy_names(taxonomy_yaml: Path) -> dict[int, str]:
    with taxonomy_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return {int(k): str(v["name"]) for k, v in data["classes"].items()}


def merge_hazard_dataset(
    teacher_weights: str | Path,
    hazard_images_dir: str | Path,
    hazard_labels_dir: str | Path,
    class_map: dict[int, int],
    output_dir: str | Path,
    taxonomy_yaml: str | Path = "configs/taxonomy_hazards_v2.yaml",
    base_yolo_dir: str | Path | None = None,
    split: str = "train",
    pseudo_conf: float = 0.45,
    imgsz: int = 640,
    device: str | int | None = None,
) -> Path:
    """Pseudo-label hazard images with teacher and merge with optional base YOLO export."""
    from ultralytics import YOLO

    out = Path(output_dir)
    img_out = out / "images" / split
    lbl_out = out / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    # 1. Optionally carry over existing base dataset splits (e.g. BDD100K)
    if base_yolo_dir is not None:
        base = Path(base_yolo_dir)
        for sp in ("train", "val", "test"):
            sp_img = base / "images" / sp
            sp_lbl = base / "labels" / sp
            if not sp_img.exists() or not sp_lbl.exists():
                continue
            dst_img_dir = out / "images" / sp
            dst_lbl_dir = out / "labels" / sp
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_lbl_dir.mkdir(parents=True, exist_ok=True)
            for p in sp_img.iterdir():
                if p.suffix.lower() in IMAGE_EXTS:
                    _link_or_copy(p, dst_img_dir / p.name)
            for p in sp_lbl.glob("*.txt"):
                _link_or_copy(p, dst_lbl_dir / p.name)

    # 2. Pseudo-label hazard images & merge with remapped GT hazard boxes
    teacher = YOLO(str(teacher_weights))
    h_imgs = sorted(p for p in Path(hazard_images_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    h_lbls = Path(hazard_labels_dir)

    kept_hazard_boxes = 0
    added_pseudo_boxes = 0
    for img_path in h_imgs:
        gt_path = h_lbls / f"{img_path.stem}.txt"
        lines: list[str] = []

        if gt_path.exists():
            for raw_line in gt_path.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) != 5:
                    continue
                src_cid = int(parts[0])
                if src_cid not in class_map:
                    continue
                dst_cid = class_map[src_cid]
                lines.append(f"{dst_cid} {' '.join(parts[1:])}")
                kept_hazard_boxes += 1

        # Teacher pseudo-labels for existing classes (0..10)
        kwargs: dict[str, object] = {"imgsz": imgsz, "conf": pseudo_conf, "verbose": False}
        if device is not None:
            kwargs["device"] = device
        res = teacher.predict(str(img_path), **kwargs)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            xywhn = res.boxes.xywhn.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for (cx, cy, bw, bh), cid in zip(xywhn, clss):
                if 0 <= int(cid) <= 10:
                    lines.append(f"{int(cid)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    added_pseudo_boxes += 1

        # Prefix with 'hz_' to avoid filename collisions with base dataset
        dst_name = f"hz_{img_path.name}"
        _link_or_copy(img_path, img_out / dst_name)
        (lbl_out / f"hz_{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # 3. Write 14-class data.yaml
    names = _load_taxonomy_names(Path(taxonomy_yaml))
    data_cfg: dict[str, object] = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    if (out / "images" / "test").exists():
        data_cfg["test"] = "images/test"

    yaml_path = out / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_cfg, handle, sort_keys=False)

    print(
        f"Merged {len(h_imgs)} hazard images: "
        f"{kept_hazard_boxes} GT hazard boxes + {added_pseudo_boxes} teacher pseudo-labels -> {yaml_path}"
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pseudo-label hazard images and merge into 14-class YOLO dataset.")
    parser.add_argument("--teacher", required=True, help="Path to trained 11-class teacher weights (.pt).")
    parser.add_argument("--hazard-images", required=True, help="Directory containing hazard images.")
    parser.add_argument("--hazard-labels", required=True, help="Directory containing YOLO hazard label .txt files.")
    parser.add_argument("--class-map", required=True, help="e.g. '0:11' (Pothole) or '0:11,1:12,2:13'.")
    parser.add_argument("--output", required=True, help="Output merged dataset directory.")
    parser.add_argument("--taxonomy", default="configs/taxonomy_hazards_v2.yaml", help="Extended taxonomy YAML.")
    parser.add_argument("--base-yolo-dir", default=None, help="Optional existing BDD100K YOLO export dir.")
    parser.add_argument("--split", default="train", help="Target split for hazard images.")
    parser.add_argument("--pseudo-conf", type=float, default=0.45, help="Teacher confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Teacher inference size.")
    parser.add_argument("--device", default=None, help="Device ('0', 'cpu', or None).")
    args = parser.parse_args()

    merge_hazard_dataset(
        teacher_weights=args.teacher,
        hazard_images_dir=args.hazard_images,
        hazard_labels_dir=args.hazard_labels,
        class_map=parse_class_map(args.class_map),
        output_dir=args.output,
        taxonomy_yaml=args.taxonomy,
        base_yolo_dir=args.base_yolo_dir,
        split=args.split,
        pseudo_conf=args.pseudo_conf,
        imgsz=args.imgsz,
        device=args.device,
    )


if __name__ == "__main__":
    main()
