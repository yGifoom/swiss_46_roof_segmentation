"""Manual annotations on original pixels, separate from supplied weak labels."""
import contextlib
import hashlib
import io
import json
import math
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import stat
import threading
import uuid

import numpy as np
from PIL import Image, ImageDraw
import torch

from .segmenters import PointSegmenter
from .service import PUBLIC_SOURCES, _geo_bounds, encode_png


class AnnotationConflict(ValueError):
    status_code = 409


@dataclass
class Frame:
    id: str
    image: np.ndarray
    coverage: np.ndarray
    metadata: dict


def _json(value):
    return json.dumps(value, default=str, allow_nan=False, ensure_ascii=False, indent=2).encode()


def _annotation_directory(path):
    """New artifact directories inherit parent sharing, even under umask 077.

    Existing directories and ACL entries are not rewritten. Setgid/default ACLs
    on the configured annotation root continue to govern group inheritance.
    """
    path = Path(path)
    missing = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for directory in reversed(missing):
        mode = stat.S_IMODE(directory.parent.stat().st_mode) & 0o2777
        try:
            directory.mkdir(mode=mode)
        except FileExistsError:
            continue
        directory.chmod(mode)


def _atomic(path, payload):
    path = Path(path)
    _annotation_directory(path.parent)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as stream:
            os.fchmod(stream.fileno(),stat.S_IMODE(path.parent.stat().st_mode)&0o666)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _ring(points, width, height):
    if not isinstance(points, list) or not 3 <= len(points) <= 512:
        raise ValueError("Polygon rings need 3–512 vertices")
    result = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each polygon vertex needs x,y coordinates")
        x, y = point
        if not all(type(v) in (int, float) and math.isfinite(v) for v in point) or not (0 <= x <= width-1 and 0 <= y <= height-1):
            raise ValueError("Polygon vertices must lie inside the original image")
        result.append([float(x), float(y)])
    if result[-1] == result[0]:
        result.pop()
    if len(result) < 3 or abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(result,result[1:]+result[:1]))) < 1:
        raise ValueError("Polygon has no usable area")
    def orientation(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    edges = list(zip(result,result[1:]+result[:1]))
    for i,(a,b) in enumerate(edges):
        for j in range(i+2,len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c,d = edges[j]
            if orientation(a,b,c)*orientation(a,b,d) < 0 and orientation(c,d,a)*orientation(c,d,b) < 0:
                raise ValueError("Polygon crosses itself; move or remove the crossing vertices")
    return result


def rasterize(polygons, width, height, reviewed, coverage):
    if type(reviewed) is not bool or not isinstance(polygons, list) or len(polygons) > 128:
        raise ValueError("Provide at most 128 polygons and a boolean fully_reviewed flag")
    labels = np.zeros((height,width), dtype=np.uint8)
    valid = np.full((height,width), int(reviewed), dtype=np.uint8)
    ignored = np.zeros((height,width),dtype=bool)
    cleaned, identifiers = [], set()
    for polygon in polygons:
        if not isinstance(polygon,dict):
            raise ValueError("Each annotation must be a polygon object")
        label = polygon.get("label", "roof")
        if label not in {"roof","background","ignore"}:
            raise ValueError("Polygon label must be roof, background or ignore")
        identifier = str(polygon.get("id",uuid.uuid4().hex))
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",identifier) or identifier in identifiers:
            raise ValueError("Polygon IDs must be unique simple identifiers")
        identifiers.add(identifier)
        if polygon.get("type") == "brush":
            points = polygon.get("points",[])
            radius = polygon.get("radius")
            if label != "roof" or not isinstance(points,list) or not 1<=len(points)<=2048:
                raise ValueError("Roof brush strokes need 1–2048 points")
            if type(radius) is not int or not 1<=radius<=32:
                raise ValueError("Brush radius must be an integer from 1 to 32 pixels")
            for point in points:
                if (not isinstance(point,(list,tuple)) or len(point)!=2
                    or not all(type(v) in (int,float) and math.isfinite(v) for v in point)
                    or not (0<=point[0]<=width-1 and 0<=point[1]<=height-1)):
                    raise ValueError("Brush points must lie inside the original image")
            region = Image.new("L",(width,height))
            draw = ImageDraw.Draw(region)
            coordinates=[(round(x),round(y)) for x,y in points]
            if len(coordinates)>1:
                draw.line(coordinates,fill=1,width=2*radius+1,joint="curve")
            for x,y in coordinates:
                draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=1)
            inside=np.asarray(region).astype(bool)
            labels[inside]=1
            valid[inside]=1
            cleaned.append({"id":identifier,"label":"roof","type":"brush","points":points,
                            "radius":radius,"holes":[],"origin":"brush"})
            continue
        points = _ring(polygon["points"],width,height)
        holes = polygon.get("holes",[])
        if not isinstance(holes,list) or len(holes)>32:
            raise ValueError("At most 32 holes are supported per polygon")
        holes = [_ring(ring,width,height) for ring in holes]
        region = Image.new("L",(width,height))
        draw = ImageDraw.Draw(region)
        draw.polygon([tuple(p) for p in points],fill=1)
        for hole in holes:
            if any(not region.getpixel((int(x),int(y))) for x,y in hole):
                raise ValueError("Polygon holes must lie inside their outer ring")
            draw.polygon([tuple(p) for p in hole],fill=0)
        inside = np.asarray(region).astype(bool)
        if label == "ignore":
            valid[inside] = 0
            ignored |= inside
        else:
            labels[inside] = int(label == "roof")
            valid[inside] = 1
        cleaned.append({"id":identifier,"label":label,"points":points,"holes":holes,
                        "origin":str(polygon.get("origin","manual"))[:80]})
    valid &= (coverage & ~ignored).astype(np.uint8)
    return labels,valid,cleaned


class LabelingService:
    def __init__(self, viewer, root, checkpoint=None):
        self.viewer = viewer
        self.root = Path(root).expanduser().resolve()
        self.segmenter = PointSegmenter(checkpoint)
        self.frames = OrderedDict()
        self.lock = threading.RLock()

    def state(self):
        index = self._index()
        return {"enabled":True,"directory":str(self.root),"catalog":str(self.root / "catalog.json"),
                "segmenter":self.segmenter.capabilities(),
                "saved":[{"frame_id":key,"title":doc["frame"]["title"],"source":doc["frame"]["source"],
                          "revision":doc["revision"],"updated_at":doc["updated_at"]}
                         for key,doc in index.get("_manual_annotations",{}).items()]}

    def _index(self):
        path = self.root / "catalog.json"
        return json.loads(path.read_text()) if path.exists() else {"scenes":[],"_manual_annotations":{}}

    def _remember(self, frame):
        self.frames.pop(frame.id,None)
        self.frames[frame.id] = frame
        while len(self.frames)>6:
            self.frames.popitem(last=False)
        return frame

    def _frame(self, identifier):
        if not isinstance(identifier,str) or not re.fullmatch(r"[0-9a-f]{32}",identifier):
            raise ValueError("Invalid labeling frame ID")
        if identifier in self.frames:
            return self._remember(self.frames[identifier])
        doc = self._index().get("_manual_annotations",{}).get(identifier)
        if doc is None:
            raise ValueError("This unsaved frame expired; reopen it from the workbench")
        with Image.open(self.root / "frames" / identifier / "image.png") as image:
            values = np.array(image.convert("RGB"))
        with Image.open(self.root / "frames" / identifier / "coverage.png") as image:
            coverage = np.array(image)>0
        return self._remember(Frame(identifier,values,coverage,doc["frame"]))

    def open(self, request):
        with self.lock, self.viewer.render_lock:
            if request.get("frame_id"):
                frame = self._frame(request["frame_id"])
            else:
                source = request["source"]
                if source not in {s["id"] for s in self.viewer.sources() if s["enabled"]}:
                    raise ValueError("Select an available imagery source")
                scene = self.viewer.by_id.get(request.get("scene_id"))
                size = request.get("size",768)
                if type(size) is not int or not 64<=size<=1024:
                    raise ValueError("Labeling resolution must be 64–1024 pixels")
                bounds = request.get("bounds")
                if source.startswith("catalog:"):
                    if scene is None or source.removeprefix("catalog:") not in scene.images:
                        raise ValueError("Choose a scene containing this local image source")
                    bounds = _geo_bounds(scene.images[source.removeprefix("catalog:")])
                elif (not isinstance(bounds,list) or len(bounds)!=4
                      or not all(type(v) in (int,float) and math.isfinite(v) for v in bounds)
                      or not (2400000<bounds[0]<bounds[2]<2900000 and 1000000<bounds[1]<bounds[3]<1400000)
                      or not (1<=bounds[2]-bounds[0]<=2048 and 1<=bounds[3]-bounds[1]<=2048)):
                    raise ValueError("Public labeling frames need a finite LV95 footprint, at most 2048 m per side")
                patch = self.viewer._patch(source,scene,bounds,(size,size))
                values = patch.image.detach().cpu()
                if values.shape[0] == 1:
                    values = values.expand(3,-1,-1)
                values = (values[:3].permute(1,2,0).clamp(0,1).numpy()*255).round().astype(np.uint8)
                coverage = patch.valid[0].cpu().numpy().astype(bool)
                logical = PUBLIC_SOURCES[source]["logical"] if source in PUBLIC_SOURCES else source.removeprefix("catalog:")
                split = scene.split if scene else request.get("split","train")
                if split not in {"train","val","test"}:
                    raise ValueError("Split must be train, val or test")
                # Inherit overlapping catalog splits rather than introducing leakage.
                if bounds:
                    overlaps = set()
                    for candidate in self.viewer.scenes:
                        for asset in candidate.images.values():
                            area = _geo_bounds(asset)
                            if area and bounds[0]<area[2] and bounds[2]>area[0] and bounds[1]<area[3] and bounds[3]>area[1]:
                                overlaps.add(candidate.split)
                    for doc in self._index().get("_manual_annotations",{}).values():
                        area=doc["frame"]["bounds"]
                        if area and bounds[0]<area[2] and bounds[2]>area[0] and bounds[1]<area[3] and bounds[3]>area[1]:
                            overlaps.add(doc["frame"]["split"])
                    if len(overlaps)>1:
                        raise ValueError("This footprint overlaps multiple dataset splits; choose a smaller footprint")
                    if overlaps:
                        split=overlaps.pop()
                metadata = {"source":source,"input_source":logical,"scene_id":scene.id if scene else None,
                            "bounds":list(bounds) if bounds else None,"crs":"EPSG:2056" if bounds else None,"width":size,"height":size,
                            "split":split,"title":request.get("title") or (scene.id if scene else f"{logical} · {bounds}"),
                            "source_detail":patch.detail,"original_pixels":True}
                identifier = hashlib.sha256(_json({k:v for k,v in metadata.items() if k not in {"title","source_detail"}})+values.tobytes()+coverage.tobytes()).hexdigest()[:32]
                frame = self._remember(Frame(identifier,values,coverage,metadata))
            doc = self._index().get("_manual_annotations",{}).get(frame.id)
            return {"frame_id":frame.id,"frame":frame.metadata,"image":encode_png(frame.image),
                    "annotations":doc or {"revision":None,"polygons":[],"fully_reviewed":False},
                    "segmenter":self.segmenter.capabilities()}

    def propose(self, request):
        with self.lock:
            frame = self._frame(request["frame_id"])
        # Predictor synchronization belongs to the segmenter. A long embedding
        # must not block saving annotations or opening the comparison image.
        return self.segmenter.propose(frame.id,frame.image,request["points"],request["labels"],
                                      request.get("backend","sam"),request.get("tolerance",1.5),request.get("radius",96))

    def reference(self, request):
        with self.lock:
            frame = self._frame(request["frame_id"])
        source = request.get("source","1946")
        if source not in {item["id"] for item in self.viewer.sources() if item["enabled"]}:
            raise ValueError("Select an available reference dataset")
        bounds = frame.metadata["bounds"]
        if bounds is None:
            raise ValueError("This frame has no geographic bounds for a same-place comparison")
        scene = self.viewer.by_id.get(frame.metadata["scene_id"])
        with self.viewer.render_lock:
            patch = self.viewer._patch(source,scene,bounds,(frame.metadata["height"],frame.metadata["width"]))
        return {"frame_id":frame.id,"source":source,"bounds":bounds,
                "width":frame.metadata["width"],"height":frame.metadata["height"],
                "image":encode_png(patch.image),"detail":patch.detail,
                "coverage_fraction":float(patch.valid.float().mean()),
                "notice":"Annotations are aligned by geographic footprint. A modern roof outline does not establish its presence or exact outline in 1946."}

    def output(self, request):
        with self.lock:
            frame = self._frame(request["frame_id"])
            mode = request.get("mode","draft")
            if mode == "saved":
                doc = self._index().get("_manual_annotations",{}).get(frame.id)
                if doc is None:
                    raise ValueError("Save this frame before viewing its saved training mask")
                with Image.open(doc["labels_path"]) as image:
                    labels = np.array(image)
                with Image.open(doc["validity_path"]) as image:
                    valid = np.array(image)
                revision = doc["revision"]
            elif mode == "draft":
                labels,valid,_ = rasterize(request.get("polygons",[]),frame.metadata["width"],frame.metadata["height"],
                                           request.get("fully_reviewed",False),frame.coverage)
                revision = None
            else:
                raise ValueError("Output mode must be draft or saved")
        roof = np.zeros((*labels.shape,4),np.uint8)
        roof[(labels>0)&(valid>0)] = [34,211,238,145]
        ignored = np.zeros_like(roof)
        ignored[valid==0] = [244,63,94,105]
        return {"frame_id":frame.id,"mode":mode,"revision":revision,
                "roof_overlay":encode_png(roof),"ignored_overlay":encode_png(ignored),
                "mask":encode_png(torch.from_numpy(labels).float()[None]),
                "validity":encode_png(torch.from_numpy(valid).float()[None]),
                "valid_pixels":int(valid.sum()),"roof_pixels":int(((labels>0)&(valid>0)).sum()),
                "notice":"Manual roof/background regions use their own validity, independent of the automatic annotation validity. Explicit ignore regions and missing image coverage remain excluded."}

    @contextlib.contextmanager
    def _file_lock(self):
        _annotation_directory(self.root)
        lock = self.root / ".writer.lock"
        mode = stat.S_IMODE(self.root.stat().st_mode)&0o666
        if lock.exists() and lock.stat().st_uid == os.getuid():
            lock.chmod(mode)
        with lock.open("a+b") as stream:
            if os.fstat(stream.fileno()).st_uid == os.getuid():
                os.fchmod(stream.fileno(),mode)
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream,fcntl.LOCK_UN)

    def save(self, request):
        with self.lock,self._file_lock():
            frame = self._frame(request["frame_id"])
            index = self._index()
            records = index.get("_manual_annotations",{})
            previous = records.get(frame.id)
            if request.get("base_revision") != (previous["revision"] if previous else None):
                raise AnnotationConflict("A newer annotation was saved in another window. Export your draft, then reload before saving.")
            labels,valid,polygons = rasterize(request.get("polygons",[]),frame.metadata["width"],frame.metadata["height"],
                                              request.get("fully_reviewed",False),frame.coverage)
            revision = uuid.uuid4().hex
            directory = self.root / "frames" / frame.id
            _atomic(directory / "image.png",_png(frame.image))
            _atomic(directory / "coverage.png",_png(frame.coverage.astype(np.uint8)))
            labels_path = directory / revision / "labels.png"
            valid_path = directory / revision / "validity.png"
            _atomic(labels_path,_png(labels))
            _atomic(valid_path,_png(valid))
            doc = {"format":"roof-manual-v1","frame_id":frame.id,"frame":frame.metadata,"revision":revision,
                   "updated_at":datetime.now(timezone.utc).isoformat(),"polygons":polygons,
                   "fully_reviewed":request.get("fully_reviewed",False),"valid_pixels":int(valid.sum()),
                   "labels_path":str(labels_path),"validity_path":str(valid_path)}
            _atomic(directory / revision / "annotations.json",_json(doc))
            records[frame.id] = doc
            # One atomic catalog commit publishes metadata and immutable raster revisions together.
            rows = {scene.id:json.loads(_json(asdict(scene))) for scene in self.viewer.scenes}
            for identifier,annotation in records.items():
                meta=annotation["frame"]
                original=rows.get(meta["scene_id"])
                matches = original and any(a.get("bounds")==meta["bounds"] for a in original["images"].values())
                scene_id = meta["scene_id"] if matches else "manual_"+identifier
                row = rows.setdefault(scene_id,{"id":scene_id,"split":meta["split"],"group":scene_id,
                                                "aligned":True,"images":{},"masks":{}})
                geo={"bounds":meta["bounds"],"crs":meta["crs"]}
                row["images"].setdefault(meta["input_source"],{"path":str(self.root/"frames"/identifier/"image.png"),**geo})
                row["masks"]["manual_"+meta["input_source"]] = {"path":annotation["labels_path"],
                    "validity":annotation["validity_path"],"valid_pixels":annotation["valid_pixels"],
                    "reference":meta["input_source"],"ignore_values":[255],**geo}
            _atomic(self.root / "catalog.json",_json({"scenes":list(rows.values()),"_manual_annotations":records}))
            return {"annotations":doc,"catalog":str(self.root/"catalog.json"),
                    "mask_source":"manual_"+frame.metadata["input_source"],"valid_pixels":int(valid.sum()),
                    "recipe":{"catalog":str(self.root/"catalog.json"),"task":"segmentation",
                              "input_source":frame.metadata["input_source"],"mask_sources":["manual_"+frame.metadata["input_source"]],
                              "pairing":"paired","size":256,"encoding":"binary"}}
