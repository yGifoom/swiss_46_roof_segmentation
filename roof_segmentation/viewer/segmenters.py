"""Point-prompt segmentation and editable polygon proposals; CPU by default."""
import importlib.util
import threading
from pathlib import Path

import numpy as np


def cv_module():
    try:
        import cv2
    except ImportError as error:
        raise ValueError("Click segmentation needs requirements-labeling.txt; manual polygon drawing remains available") from error
    cv2.setNumThreads(1)
    return cv2


def polygonize(mask, tolerance=1.5):
    cv = cv_module()
    contours, hierarchy = cv.findContours(mask.astype(np.uint8), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    polygons = []
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1 or cv.contourArea(contour) < 4:
            continue
        points = cv.approxPolyDP(contour, tolerance, True).reshape(-1, 2)
        if len(points) < 3:
            continue
        holes = []
        child = hierarchy[0][index][2]
        while child != -1:
            ring = cv.approxPolyDP(contours[child], tolerance, True).reshape(-1, 2)
            if len(ring) >= 3:
                holes.append(ring.astype(float).tolist())
            child = hierarchy[0][child][0]
        polygons.append({"points": points.astype(float).tolist(), "holes": holes})
    return polygons


def prompted_component(mask, points, labels):
    """Keep prompted components, rather than unrelated islands elsewhere."""
    cv = cv_module()
    _, components = cv.connectedComponents(mask.astype(np.uint8), connectivity=8)
    keep = {int(components[int(y), int(x)]) for (x, y), label in zip(points, labels) if label == 1}
    keep.discard(0)
    return np.isin(components, list(keep))


class PointSegmenter:
    def __init__(self, checkpoint=None, model_type="vit_b"):
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.model_type = model_type
        self.predictor = None
        self.frame_id = None
        self.lock = threading.Lock()

    def capabilities(self):
        opencv = importlib.util.find_spec("cv2") is not None
        sam = bool(opencv and self.checkpoint and self.checkpoint.is_file()
                   and importlib.util.find_spec("segment_anything") is not None
                   and importlib.util.find_spec("torchvision") is not None)
        return {"sam": sam, "grabcut": opencv, "default": "sam" if sam else "grabcut" if opencv else "manual",
                "device": "cpu", "model_type": self.model_type}

    def propose(self, frame_id, image, points, labels, backend="sam", tolerance=1.5, radius=96):
        cv = cv_module()
        points = np.asarray(points, dtype=np.float32)
        labels = np.asarray(labels)
        if not 1 <= len(points) <= 64 or points.shape != (len(labels), 2) or not (labels == 1).any():
            raise ValueError("Provide 1–64 points, including at least one foreground click")
        h, w = image.shape[:2]
        if not np.isfinite(points).all() or (points < 0).any() or (points[:, 0] >= w).any() or (points[:, 1] >= h).any() or not np.isin(labels, [0, 1]).all():
            raise ValueError("Prompt points must be inside the image and labels must be 0 or 1")
        if not 0 <= tolerance <= 8 or type(radius) is not int or not 8 <= radius <= 512:
            raise ValueError("Simplification must be 0–8 px and search radius 8–512 px")
        with self.lock:
            if backend == "sam":
                if not self.capabilities()["sam"]:
                    raise ValueError("SAM is unavailable: configure --sam-checkpoint and install requirements-labeling.txt")
                import torch
                from segment_anything import SamPredictor, sam_model_registry
                with torch.inference_mode():
                    if self.predictor is None:
                        model = sam_model_registry[self.model_type](checkpoint=str(self.checkpoint))
                        model.eval().to("cpu")
                        self.predictor = SamPredictor(model)
                    if self.frame_id != frame_id:
                        self.predictor.set_image(image)
                        self.frame_id = frame_id
                    masks, scores, _ = self.predictor.predict(point_coords=points, point_labels=labels, multimask_output=True)
            elif backend == "grabcut":
                # A local color flood gives a point-only initialization for GrabCut.
                # Additional positive/negative clicks become hard constraints.
                x, y = points[labels == 1][0].astype(int)
                x0, y0, x1, y1 = max(0, x-radius), max(0, y-radius), min(w, x+radius+1), min(h, y+radius+1)
                marks = np.zeros((h, w), dtype=np.uint8)
                marks[y0:y1, x0:x1] = cv.GC_PR_BGD
                flood = np.zeros((h+2, w+2), dtype=np.uint8)
                cv.floodFill(image.copy(), flood, (int(x), int(y)), (0, 0, 0), (25, 25, 25), (25, 25, 25),
                             flags=4 | cv.FLOODFILL_MASK_ONLY | cv.FLOODFILL_FIXED_RANGE)
                probable = flood[1:-1, 1:-1] > 0
                marks[(marks == cv.GC_PR_BGD) & probable] = cv.GC_PR_FGD
                for (px, py), label in zip(points, labels):
                    cv.circle(marks, (int(px), int(py)), 2, cv.GC_FGD if label else cv.GC_BGD, -1)
                # A hard background frame is necessary even for a large radius.
                marks[[0, -1], :] = cv.GC_BGD
                marks[:, [0, -1]] = cv.GC_BGD
                try:
                    cv.grabCut(image, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv.GC_INIT_WITH_MASK)
                except cv.error as error:
                    raise ValueError("GrabCut could not separate this roof; add a background click, change radius, or draw a polygon") from error
                masks, scores = [np.isin(marks, [cv.GC_FGD, cv.GC_PR_FGD])], [None]
            else:
                raise ValueError("Choose sam or grabcut for click segmentation")
            candidates = []
            for mask, score in zip(masks, scores):
                selected = prompted_component(mask, points, labels)
                unmatched = sum(bool(selected[int(py),int(px)]) != bool(label)
                                for (px,py),label in zip(points,labels))
                polygons = polygonize(selected, tolerance)
                if polygons:
                    candidates.append({"polygons": polygons, "score": float(score) if score is not None else None,
                                       "area_pixels": int(selected.sum()),"unmatched_clicks":int(unmatched)})
            candidates.sort(key=lambda item:(item["unmatched_clicks"],-(item["score"] or 0)))
            if not candidates:
                raise ValueError("No usable roof polygon found; refine the clicks or use the polygon tool")
            conflicts = candidates[0]["unmatched_clicks"]
            warning = (f"The best proposal does not match {conflicts} click(s). Delete/refine clicks or edit the outline before accepting. " if conflicts else "")
            return {"candidates": candidates, "backend": backend,
                    "notice": warning+"Proposal only: review and accept the boundary before saving. SAM scores are model estimates, not measured accuracy."}
