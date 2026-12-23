"""Intelligent Scissors: image features and directed pixel costs."""

import math
from array import array
from heapq import heappop, heappush
from time import perf_counter

import numpy as np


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
