"""Frame-to-frame camera ego-motion estimation via sparse optical flow."""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from core.types import BaseMotionCompensator, EgoMotionEstimate


class OpticalFlowMotionCompensator(BaseMotionCompensator):
    """Estimates background camera shift using Lucas-Kanade flow + RANSAC homography.

    Foreground detection boxes are masked out before feature detection so moving
    vehicles/pedestrians do not corrupt ego-motion estimates.
    """

    def __init__(
        self,
        max_corners: int = 200,
        quality_level: float = 0.01,
        min_distance: int = 12,
        min_inliers: int = 10,
        ransac_reproj_threshold: float = 3.0,
        work_width: int | None = 320,
    ) -> None:
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.min_inliers = min_inliers
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.work_width = work_width

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _build_background_mask(
        self,
        height: int,
        width: int,
        exclude_boxes: Sequence[tuple[float, float, float, float]],
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> np.ndarray:
        mask = np.full((height, width), 255, dtype=np.uint8)
        for x1, y1, x2, y2 in exclude_boxes:
            ix1 = max(0, int(np.floor(x1 * scale_x)))
            iy1 = max(0, int(np.floor(y1 * scale_y)))
            ix2 = min(width, int(np.ceil(x2 * scale_x)))
            iy2 = min(height, int(np.ceil(y2 * scale_y)))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def estimate(
        self,
        prev_frame: Optional[np.ndarray],
        curr_frame: np.ndarray,
        exclude_boxes: Sequence[tuple[float, float, float, float]] = (),
    ) -> EgoMotionEstimate:
        if prev_frame is None or prev_frame.shape[:2] != curr_frame.shape[:2]:
            return EgoMotionEstimate(
                dx_px=0.0,
                dy_px=0.0,
                homography=np.eye(3, dtype=np.float64),
                confidence=0.0,
                method="identity",
            )

        prev_gray = self._to_gray(prev_frame)
        curr_gray = self._to_gray(curr_frame)
        orig_h, orig_w = prev_gray.shape[:2]

        # Downscale for fast optical flow on CPU (scaled back to original pixel coords)
        scale_x = 1.0
        scale_y = 1.0
        if self.work_width is not None and orig_w > self.work_width:
            scale = float(self.work_width) / float(orig_w)
            new_w = self.work_width
            new_h = max(32, int(round(orig_h * scale)))
            prev_gray = cv2.resize(prev_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            curr_gray = cv2.resize(curr_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale_x = float(new_w) / float(orig_w)
            scale_y = float(new_h) / float(orig_h)

        h, w = prev_gray.shape[:2]
        bg_mask = self._build_background_mask(h, w, exclude_boxes, scale_x=scale_x, scale_y=scale_y)

        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=bg_mask,
        )
        if prev_pts is None or len(prev_pts) < self.min_inliers:
            return EgoMotionEstimate(
                dx_px=0.0,
                dy_px=0.0,
                homography=np.eye(3, dtype=np.float64),
                confidence=0.0,
                method="identity",
            )

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if curr_pts is None or status is None:
            return EgoMotionEstimate(
                dx_px=0.0,
                dy_px=0.0,
                homography=np.eye(3, dtype=np.float64),
                confidence=0.0,
                method="identity",
            )

        good = status.reshape(-1) == 1
        src = prev_pts[good].reshape(-1, 2)
        dst = curr_pts[good].reshape(-1, 2)
        if len(src) < self.min_inliers:
            return EgoMotionEstimate(
                dx_px=0.0,
                dy_px=0.0,
                homography=np.eye(3, dtype=np.float64),
                confidence=0.0,
                method="identity",
            )

        homography, inlier_mask = cv2.findHomography(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_threshold,
        )
        if homography is None or inlier_mask is None:
            return EgoMotionEstimate(
                dx_px=0.0,
                dy_px=0.0,
                homography=np.eye(3, dtype=np.float64),
                confidence=0.0,
                method="identity",
            )

        inliers = inlier_mask.reshape(-1).astype(bool)
        num_inliers = int(inliers.sum())
        if num_inliers < self.min_inliers:
            return EgoMotionEstimate(
                dx_px=0.0,
                dy_px=0.0,
                homography=np.eye(3, dtype=np.float64),
                confidence=0.0,
                method="identity",
            )

        deltas = dst[inliers] - src[inliers]
        dx_px = float(np.median(deltas[:, 0])) / scale_x
        dy_px = float(np.median(deltas[:, 1])) / scale_y
        if scale_x != 1.0 or scale_y != 1.0:
            s_down = np.diag([scale_x, scale_y, 1.0])
            s_up = np.diag([1.0 / scale_x, 1.0 / scale_y, 1.0])
            homography = s_up @ homography @ s_down
        confidence = float(np.clip(num_inliers / max(len(src), 1), 0.0, 1.0))

        return EgoMotionEstimate(
            dx_px=dx_px,
            dy_px=dy_px,
            homography=homography.astype(np.float64),
            confidence=confidence,
            method="optical_flow",
        )
