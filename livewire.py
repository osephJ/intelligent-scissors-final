"""Intelligent Scissors: image features and directed pixel costs."""

import math
import json
from array import array
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw


# (x, y), with y increasing down the image.
DIRECTIONS = ((-1, -1), (0, -1), (1, -1), (-1, 0),
              (1, 0), (-1, 1), (0, 1), (1, 1))
DEFAULT_WEIGHTS = (0.43, 0.43, 0.14)  # zero-crossing, direction, magnitude


def normalize_weights(weights):
    values = tuple(float(value) for value in weights)
    if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Three finite, nonnegative weights are required.")
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("At least one weight must be positive.")
    return tuple(value / total for value in values)


def neighbor_slices(height, width, dx, dy):
    """Aligned source and destination slices, excluding image borders."""
    source = (slice(max(0, -dy), min(height, height - dy)),
              slice(max(0, -dx), min(width, width - dx)))
    target = (slice(max(0, dy), min(height, height + dy)),
              slice(max(0, dx), min(width, width + dx)))
    return source, target


class EdgeFeatures:
    def __init__(self, gray):
        image = np.asarray(gray, dtype=np.float64)
        if image.ndim != 2 or not image.size or not np.isfinite(image).all():
            raise ValueError("A nonempty finite grayscale image is required.")
        self.height, self.width = image.shape

        # Centered first differences and 4-neighbor Laplacian.
        padded = np.pad(image, 1, mode="edge")
        left, right = padded[1:-1, :-2], padded[1:-1, 2:]
        up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
        ix, iy = (right - left) / 2, (down - up) / 2
        laplacian = left + right + up + down - 4 * image

        self.gradient = np.hypot(ix, iy)
        maximum = self.gradient.max()
        self.magnitude_cost = (1 - self.gradient / maximum if maximum > 0
                               else np.ones_like(image))

        zero = np.zeros(image.shape, dtype=bool)
        has_positive = zero.copy()
        has_negative = zero.copy()
        for dx, dy in DIRECTIONS:
            p, q = neighbor_slices(self.height, self.width, dx, dy)
            a, b = laplacian[p], laplacian[q]
            # Of a strict sign-changing pair, choose the sample closer to zero.
            # Equal magnitudes consistently favor the positive sample so that
            # diagonal links do not mark both sides of a straight step edge.
            crossing = (a * b < 0) & ((abs(a) < abs(b)) | ((abs(a) == abs(b)) & (a > 0)))
            zero[p] |= crossing
            has_positive[p] |= b > 0
            has_negative[p] |= b < 0
        # An exact zero must actually separate opposite signs, not a flat area.
        zero |= (laplacian == 0) & has_positive & has_negative
        self.zero_cost = (~zero).astype(np.float32)

        # Unit tangent perpendicular to the local gradient (paper Eq. 4–5).
        tx = np.divide(iy, self.gradient, out=np.zeros_like(iy), where=self.gradient > 0)
        ty = np.divide(-ix, self.gradient, out=np.zeros_like(ix), where=self.gradient > 0)
        self.direction_cost = np.zeros((*image.shape, 8), dtype=np.float32)
        for index, (dx, dy) in enumerate(DIRECTIONS):
            p, q = neighbor_slices(self.height, self.width, dx, dy)
            length = math.hypot(dx, dy)
            ux, uy = dx / length, dy / length
            dp = tx[p] * ux + ty[p] * uy
            sign = np.where(dp >= 0, 1, -1)
            dq = sign * (tx[q] * ux + ty[q] * uy)
            self.direction_cost[p + (index,)] = (
                np.arccos(np.clip(abs(dp), 0, 1)) + np.arccos(np.clip(dq, -1, 1))
            ) / math.pi

    def link_costs(self, weights=DEFAULT_WEIGHTS):
        """Return costs indexed by [row + 1, column + 1, direction].

        Padding and infinite invalid links keep the graph inside the image.
        """
        wz, wd, wg = normalize_weights(weights)
        costs = np.full((self.height + 2, self.width + 2, 8), np.inf, dtype=np.float32)
        interior = costs[1:-1, 1:-1]
        for index, (dx, dy) in enumerate(DIRECTIONS):
            p, q = neighbor_slices(self.height, self.width, dx, dy)
            # Eq. 3 distance correction only applies to the magnitude feature.
            scale = math.hypot(dx, dy) / math.sqrt(2)
            interior[p + (index,)] = (
                wz * self.zero_cost[q] + wd * self.direction_cost[p + (index,)]
                + wg * scale * self.magnitude_cost[q]
            )
        return costs


class PixelGraph:
    """Eight-connected directed graph stored as a padded array of link costs."""

    def __init__(self, features, weights=DEFAULT_WEIGHTS):
        self.width, self.height = features.width, features.height
        self.stride = self.width + 2
        self.size = (self.height + 2) * self.stride
        self.offsets = tuple(dy * self.stride + dx for dx, dy in DIRECTIONS)
        self.weights = normalize_weights(weights)
        # A flat float array is compact and returns Python numbers in the search.
        self.costs = array("f")
        self.costs.frombytes(features.link_costs(self.weights).tobytes())

    def index(self, point):
        x, y = point
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("Point is outside the image.")
        return (y + 1) * self.stride + x + 1

    def point(self, index):
        y, x = divmod(index, self.stride)
        return x - 1, y - 1

    def search(self, seed):
        """Single-source Dijkstra; no library shortest-path implementation."""
        began = perf_counter()
        start = self.index(seed)
        distances = [math.inf] * self.size
        previous = [-1] * self.size
        distances[start] = 0.0
        queue = [(0.0, start)]
        offsets, costs = self.offsets, self.costs

        while queue:
            distance, p = heappop(queue)
            if distance != distances[p]:
                continue  # An improved entry has already superseded this one.
            for direction, offset in enumerate(offsets):
                q = p + offset
                candidate = distance + costs[p * 8 + direction]
                if candidate < distances[q]:
                    distances[q] = candidate
                    previous[q] = p
                    heappush(queue, (candidate, q))

        return PathTree(self, start, distances, previous, perf_counter() - began)


class PathTree:
    def __init__(self, graph, start, distances, previous, seconds):
        self.graph = graph
        self.start = start
        self.distances = distances
        self.previous = previous
        self.seconds = seconds

    def trace(self, target):
        """Backtrack from an arbitrary cursor to the fixed seed, then reverse."""
        index = self.graph.index(target)
        if not math.isfinite(self.distances[index]):
            return []
        path = []
        while index != self.start:
            path.append(self.graph.point(index))
            index = self.previous[index]
        path.append(self.graph.point(self.start))
        path.reverse()
        return path


class PathCooling:
    """Track the unchanged prefix of paths from distinct cursor positions."""

    def __init__(self, hold_ms=300, min_positions=3, min_length=16, tail=8):
        if hold_ms < 0 or min_positions < 2 or min_length < 2 or tail < 1:
            raise ValueError("冷却参数无效：时间非负，重合次数和片段长度至少为 2。")
        self.hold_ms = hold_ms
        self.min_positions = min_positions
        self.min_length = min_length
        self.tail = tail
        self.reset()

    @property
    def settings(self):
        return dict(hold_ms=self.hold_ms, min_positions=self.min_positions,
                    min_length=self.min_length, tail=self.tail)

    def reset(self):
        self.path = []
        self.since = []
        self.positions = []

    def observe(self, path, now=None):
        """Return the farthest stable prefix endpoint, or None."""
        if not path:
            self.reset()
            return None
        now = perf_counter() if now is None else now
        common = 0
        for previous, current in zip(self.path, path):
            if previous != current:
                break
            common += 1
        cursor = path[-1]
        self.since = self.since[:common] + [now] * (len(path) - common)
        self.positions = self.positions[:common] + [{cursor} for _ in path[common:]]
        for positions in self.positions[:common]:
            positions.add(cursor)
        self.path = list(path)
        # Keep an unfrozen tail next to the cursor, where the path is unstable.
        for i in range(len(path) - 1 - self.tail, self.min_length - 1, -1):
            age_ms = (now - self.since[i]) * 1000
            if age_ms >= self.hold_ms and len(self.positions[i]) >= self.min_positions:
                return path[i]
        return None


@dataclass
class Segment:
    path: list
    weights: tuple
    kind: str  # manual, auto, or close


class Selection:
    """One contour, its confirmed segments, and the current seed's path tree."""

    def __init__(self, image, weights=DEFAULT_WEIGHTS):
        self.image = image.convert("RGB")
        gray = np.asarray(self.image.convert("L"), dtype=np.float64) / 255
        self.features = EdgeFeatures(gray)
        self.weights = normalize_weights(weights)
        self.graph = PixelGraph(self.features, self.weights)
        self.search_times = []
        self.reset()

    @property
    def anchors(self):
        if self.start is None:
            return []
        return [(self.start, "manual")] + [(s.path[-1], s.kind) for s in self.segments if s.kind != "close"]

    @property
    def active_anchor(self):
        return self.anchors[-1][0] if self.start is not None else None

    @property
    def contour(self):
        points = [] if self.start is None else [self.start]
        for segment in self.segments:
            points.extend(segment.path[1:])
        return points

    def rebuild(self):
        self.tree = None
        if self.start is not None and not self.closed:
            self.tree = self.graph.search(self.active_anchor)
            self.search_times.append(self.tree.seconds)

    def set_weights(self, weights):
        values = normalize_weights(weights)
        if values != self.weights:
            self.weights = values
            self.graph = PixelGraph(self.features, values)
            self.rebuild()

    def preview(self, point):
        return self.tree.trace(point) if self.tree is not None else []

    def add_anchor(self, point, kind="manual"):
        if self.closed:
            raise ValueError("请先撤销闭合或重置轮廓。")
        self.graph.index(point)
        if self.start is None:
            self.start = point
        elif point == self.active_anchor:
            return False
        else:
            self.segments.append(Segment(self.preview(point), self.weights, kind))
        self.rebuild()
        return True

    def close(self):
        if self.closed:
            return
        if len(self.anchors) < 2:
            raise ValueError("至少需要两个不同的锚点。")
        path = self.preview(self.start)
        points = self.contour + path[1:]
        area2 = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(points, points[1:]))
        if abs(area2) < 2:
            raise ValueError("闭合路径重合或面积太小，请沿另一侧添加锚点。")
        self.segments.append(Segment(path, self.weights, "close"))
        self.closed = True
        self.tree = None

    def undo(self):
        if self.segments:
            self.segments.pop()
            self.closed = False
        elif self.start is not None:
            self.start = None
        else:
            return False
        self.rebuild()
        return True

    def reset(self):
        self.start = None
        self.segments = []
        self.closed = False
        self.tree = None

    def mask(self):
        if not self.closed:
            raise ValueError("请先闭合轮廓。")
        mask = Image.new("L", self.image.size, 0)
        ImageDraw.Draw(mask).polygon(self.contour, fill=255)
        return mask

    def overlay(self):
        image = self.image.copy()
        if self.closed:
            tint = Image.blend(image, Image.new("RGB", image.size, "#36d3ca"), 0.22)
            image = Image.composite(tint, image, self.mask())
        draw = ImageDraw.Draw(image)
        if len(self.contour) >= 2:
            draw.line(self.contour, fill="#00e8dc", width=2)
        for (x, y), kind in self.anchors:
            color = "#ff963e" if kind == "auto" else "white"
            draw.ellipse((x-3, y-3, x+3, y+3), fill=color, outline="#20313b")
        return image

    def replay_matches(self):
        """Regenerate each confirmed path using its original anchor and weights."""
        for segment in self.segments:
            graph = PixelGraph(self.features, segment.weights)
            if graph.search(segment.path[0]).trace(segment.path[-1]) != segment.path:
                return False
        return True


def save_project(selection, filename, cooling=None, enabled=False):
    """Save a portable JSON file and the adjacent original/result PNGs."""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    source = filename.with_name(filename.stem + "_original.png")
    overlay = filename.with_name(filename.stem + "_overlay.png")
    mask = filename.with_name(filename.stem + "_mask.png")
    selection.image.save(source)
    selection.overlay().save(overlay)
    if selection.closed:
        selection.mask().save(mask)
    data = dict(version=1, image=source.name, overlay=overlay.name,
                mask=mask.name if selection.closed else None,
                weights=selection.weights, start=selection.start,
                closed=selection.closed, anchors=selection.anchors,
                segments=[dict(path=s.path, weights=s.weights, kind=s.kind) for s in selection.segments],
                cooling=(cooling or PathCooling()).settings, cooling_enabled=bool(enabled))
    filename.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_project(filename):
    filename = Path(filename)
    data = json.loads(filename.read_text(encoding="utf-8"))
    if data.get("version") != 1 or Path(data["image"]).name != data["image"]:
        raise ValueError("无法识别项目文件。")
    with Image.open(filename.parent / data["image"]) as image:
        selection = Selection(image, data["weights"])

    def point(values):
        if len(values) != 2 or not all(type(value) is int for value in values):
            raise ValueError("项目包含无效坐标。")
        result = tuple(values)
        selection.graph.index(result)
        return result

    selection.start = point(data["start"]) if data["start"] is not None else None
    for entry in data["segments"]:
        path = [point(values) for values in entry["path"]]
        kind = entry["kind"]
        if (selection.closed or kind not in ("manual", "auto", "close") or len(path) < 2
                or path[0] != selection.active_anchor
                or any(max(abs(a[0]-b[0]), abs(a[1]-b[1])) != 1 for a, b in zip(path, path[1:]))):
            raise ValueError("项目包含无效的轮廓片段。")
        if kind == "close":
            if path[-1] != selection.start:
                raise ValueError("项目中的闭合片段无效。")
            selection.closed = True
        selection.segments.append(Segment(path, normalize_weights(entry["weights"]), kind))
    if selection.closed != data["closed"]:
        raise ValueError("项目闭合状态不一致。")
    selection.rebuild()
    return selection, PathCooling(**data["cooling"]), bool(data["cooling_enabled"])
