"""Live real-time RearVision AI viewer (webcam, phone IP stream, RTSP/HLS URL, or video file).

Examples:
    python -m inference.run_live --weights checkpoints/yolo26s_640_full_ep50_cls1.0_best.pt --source 0
    python -m inference.run_live --weights checkpoints/yolo26s_640_full_ep50_cls1.0_best.pt --source http://192.168.1.5:8080/video
    python -m inference.run_live --weights checkpoints/yolo26s_640_full_ep50_cls1.0_best.pt --source path/to/video.mp4

Hotkeys inside the live window:
    q / ESC : Quit
    m       : Toggle mode (driving <-> reverse)
    c       : Toggle per-class colors <-> risk-only colors
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alerts.visual_alert import VisualAlertRenderer
from core.types import FramePacket, OperatingMode
from inference.realtime import RearVisionPipeline
from inference.yolo_detector import UltralyticsDetector
from tracking.tracker import KalmanIoUTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RearVision AI live on webcam, stream, or video.")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "yolo26s_640_full_ep50_cls1.0_best.pt"),
        help="Path to YOLO weights (.pt).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g. 0), IP stream URL, RTSP/HLS URL, or video file path.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Detector input resolution.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--min-box-h", type=float, default=20.0, help="Ignore detections shorter than N px.")
    parser.add_argument("--min-hits", type=int, default=3, help="Hits required before displaying/tracking.")
    parser.add_argument("--agnostic-nms", action="store_true", help="Suppress overlapping boxes across classes.")
    parser.add_argument("--mode", choices=("driving", "reverse"), default="driving", help="Initial mode.")
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', or None for auto).")
    parser.add_argument("--save", type=str, default=None, help="Optional output .mp4 path to record.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop automatically after N frames.")
    parser.add_argument("--no-display", action="store_true", help="Run headless (no cv2.imshow window).")
    parser.add_argument("--report-json", type=str, default=None, help="Write structured telemetry JSON here.")
    parser.add_argument("--snapshot-dir", type=str, default=None, help="Save annotated snapshots here.")
    parser.add_argument("--snapshot-every", type=int, default=30, help="Save snapshot every N frames.")
    return parser.parse_args()


def _resolve_stream_source(raw_source: str) -> int | str:
    if raw_source.isdigit():
        return int(raw_source)
    if any(host in raw_source.lower() for host in ("youtube.com/", "youtu.be/")):
        print(f"Resolving YouTube stream URL via yt-dlp: {raw_source}")
        res = subprocess.run(
            [
                "yt-dlp",
                "-f",
                "bestvideo[height<=720][ext=mp4]/bestvideo[height<=720]/best[height<=720]/best",
                "-g",
                raw_source,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        stream_url = res.stdout.strip().splitlines()[0]
        print("Resolved stream URL successfully.")
        return stream_url
    return raw_source


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "Download yolo26s_640_full_ep50_cls1.0_best.pt into RearVision-AI/checkpoints/ or pass --weights."
        )

    source = _resolve_stream_source(args.source)
    print(f"Loading detector: {weights_path} (imgsz={args.imgsz}, conf={args.conf})")
    detector = UltralyticsDetector(
        weights=str(weights_path),
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        min_box_height_px=args.min_box_h,
        agnostic_nms=args.agnostic_nms,
    )
    tracker = KalmanIoUTracker(min_hits=args.min_hits)
    renderer = VisualAlertRenderer(color_by_class=True, max_label_distance_m=60.0)
    pipeline = RearVisionPipeline(
        detector=detector,
        tracker=tracker,
        visual_renderer=renderer,
        parallel_branches=True,
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    print(f"Opened source ({width}x{height} @ ~{fps_in:.1f} FPS)")
    if not args.no_display:
        print("Hotkeys: [q/ESC] quit | [m] driving/reverse | [c] class/risk colors")

    writer: cv2.VideoWriter | None = None
    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height))
        print(f"Recording output to: {out_path}")

    snap_dir: Path | None = None
    saved_snapshots: list[str] = []
    if args.snapshot_dir:
        snap_dir = Path(args.snapshot_dir)
        snap_dir.mkdir(parents=True, exist_ok=True)

    mode: OperatingMode = args.mode
    window_name = "RearVision AI — Live"
    frame_id = 0
    t0 = time.perf_counter()

    # Telemetry accumulators
    stage_totals: dict[str, float] = defaultdict(float)
    class_counts: Counter[str] = Counter()
    class_conf_sums: dict[str, float] = defaultdict(float)
    track_max_hits: dict[int, int] = {}
    alert_counts: Counter[str] = Counter()
    total_dets = 0
    tiny_box_count = 0

    try:
        while True:
            if args.max_frames is not None and frame_id >= args.max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                if isinstance(source, int):
                    continue
                print("End of stream.")
                break

            now_s = time.perf_counter() - t0
            out = pipeline.process_frame(
                FramePacket(
                    frame_id=frame_id,
                    timestamp_s=now_s,
                    image_bgr=frame_bgr,
                    mode=mode,
                )
            )
            for k, v in out.latency_ms.items():
                stage_totals[k] += float(v)
            total_dets += len(out.detections)
            for d in out.detections:
                class_counts[d.class_name] += 1
                class_conf_sums[d.class_name] += float(d.confidence)
                if (d.bbox_xyxy[3] - d.bbox_xyxy[1]) < 20.0:
                    tiny_box_count += 1
            for trk in out.tracks:
                track_max_hits[trk.track_id] = max(track_max_hits.get(trk.track_id, 0), int(trk.hits))
            for a in out.alerts:
                alert_counts[a.level] += 1

            if snap_dir is not None and (frame_id % max(1, args.snapshot_every) == 0):
                snap_path = snap_dir / f"frame_{frame_id:04d}.jpg"
                cv2.imwrite(str(snap_path), out.annotated_bgr)
                saved_snapshots.append(str(snap_path))

            if writer is not None:
                writer.write(out.annotated_bgr)

            if not args.no_display:
                cv2.imshow(window_name, out.annotated_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("m"):
                    mode = "reverse" if mode == "driving" else "driving"
                    print(f"Mode switched to: {mode}")
                elif key == ord("c"):
                    renderer.color_by_class = not renderer.color_by_class
                    print(f"Color by class: {renderer.color_by_class}")

            frame_id += 1
    finally:
        elapsed = time.perf_counter() - t0
        cap.release()
        if writer is not None:
            writer.release()
        pipeline.close()
        if not args.no_display:
            cv2.destroyAllWindows()

        n = max(1, frame_id)
        avg_latency = {k: round(v / n, 2) for k, v in stage_totals.items()}
        short_tracks = sum(1 for h in track_max_hits.values() if h < 3)
        report = {
            "source": str(args.source),
            "weights": str(weights_path),
            "resolution": [width, height],
            "frames": frame_id,
            "elapsed_s": round(elapsed, 2),
            "fps": round(frame_id / max(elapsed, 1e-6), 2),
            "conf_threshold": args.conf,
            "avg_latency_ms": avg_latency,
            "total_detections": total_dets,
            "avg_dets_per_frame": round(total_dets / n, 2),
            "tiny_boxes_lt20px": tiny_box_count,
            "per_class": {
                cls: {
                    "count": cnt,
                    "avg_conf": round(class_conf_sums[cls] / cnt, 3),
                }
                for cls, cnt in class_counts.most_common()
            },
            "unique_tracks": len(track_max_hits),
            "short_lived_tracks_lt3_hits": short_tracks,
            "alerts_by_level": dict(alert_counts),
            "snapshots": saved_snapshots,
        }
        print("\n=== LIVE STREAM TELEMETRY ===")
        print(json.dumps(report, indent=2))
        if args.report_json:
            rp = Path(args.report_json)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Saved report JSON: {rp}")


if __name__ == "__main__":
    main()
