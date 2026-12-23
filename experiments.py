"""Reproducible feature, timing and cooling experiments with known masks."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from livewire import DEFAULT_WEIGHTS, PathCooling, Selection, load_project, save_project


WIDTH, HEIGHT = 256, 192
CASES = ("clear", "weak", "texture")


def outline(angles, scale=1):
    """A slightly concave closed shape with an analytic, reproducible outline."""
    theta = np.deg2rad(angles)
    radius = 1 + 0.12 * np.sin(3 * theta) + 0.065 * np.cos(5 * theta)
    x = WIDTH / 2 + 72 * scale * radius * np.cos(theta)
    y = HEIGHT / 2 + 58 * scale * radius * np.sin(theta)
    return list(zip(np.rint(x).astype(int).tolist(), np.rint(y).astype(int).tolist()))


def shape_mask(scale=1):
    mask = Image.new("L", (WIDTH, HEIGHT))
    ImageDraw.Draw(mask).polygon(outline(np.arange(360), scale), fill=255)
    return np.asarray(mask) > 0


def samples(folder):
    """Create the three controlled images and reference masks; no downloads."""
    rng = np.random.default_rng(15)
    inside = shape_mask()
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    # Strong independent edge, low-contrast object + nearby stronger arc,
    # and an object embedded in a high-frequency patterned background.
    clear = np.where(inside, 192, 52)
    weak = np.where(inside, 144, 132).astype(float)
    distractor = shape_mask(1.19) & ~shape_mask(1.09) & (x > 145) & (y < 115)
    weak[distractor] = 70
    texture = np.where(inside, 168 + 4 * np.sin(x / 15),
                       105 + 31 * np.sin(x * .23 + y * .10) + 24 * np.sin(y * .30 - x * .12))
    texture += rng.normal(0, 3, size=inside.shape)
    for name, intensity in zip(CASES, (clear, weak, texture)):
        # A slight color tint keeps the task visually legible in the RGB UI.
        image = np.stack((intensity + np.where(inside, 13, -9), intensity,
                          intensity + np.where(inside, -13, 9)), axis=-1)
        case_folder = folder / name
        case_folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.uint8(np.clip(image, 0, 255))).save(case_folder / "input.png")
        Image.fromarray(np.uint8(inside) * 255).save(case_folder / "reference.png")

    photo_folder = folder / "photo"
    photo_folder.mkdir(parents=True, exist_ok=True)
    with Image.open(Path(__file__).parent / "data" / "bookshelf.jpg") as image:
        image.convert("RGB").save(photo_folder / "input.png")


def iou(selection, reference):
    if reference is None:
        return None
    actual = np.asarray(selection.mask()) > 0
    expected = np.asarray(reference) > 0
    return float(np.count_nonzero(actual & expected) / np.count_nonzero(actual | expected))


def timed_preview(selection, point, timings):
    began = perf_counter()
    path = selection.preview(point)
    timings.append((perf_counter() - began) * 1000)
    return path


def metrics(selection, name, mode, reference, timings, seconds):
    manual = sum(kind == "manual" for _, kind in selection.anchors)
    automatic = sum(kind == "auto" for _, kind in selection.anchors)
    return dict(case=name, method=mode, iou=iou(selection, reference), manual=manual,
                auto=automatic, tree_builds=len(selection.search_times),
                tree_mean_ms=mean(selection.search_times) * 1000,
                tree_total_ms=sum(selection.search_times) * 1000,
                previews=len(timings), preview_mean_ms=mean(timings), compute_seconds=seconds)


def save_and_check(selection, path, cooling=None, enabled=False, replay=False):
    save_project(selection, path, cooling, enabled)
    restored, _, _ = load_project(path)
    assert restored.contour == selection.contour and restored.anchors == selection.anchors
    assert np.array_equal(np.asarray(restored.mask()), np.asarray(selection.mask()))
    if replay:
        assert restored.replay_matches(), f"Path replay mismatch: {path}"


def fixed_anchors(folder, name, weights, method, replay):
    image = Image.open(folder / name / "input.png").convert("RGB")
    reference = Image.open(folder / name / "reference.png") if name in CASES else None
    anchors = (outline(np.arange(0, 360, 45)) if name in CASES else
               [(52, 7), (94, 8), (137, 10), (139, 50), (138, 92), (94, 93), (52, 93), (53, 49)])
    timings = []
    began = perf_counter()
    selection = Selection(image, weights)
    selection.add_anchor(anchors[0])
    for i, target in enumerate(anchors[1:] + anchors[:1]):
        # For synthetic images sample true cursor moves between anchors.
        if name in CASES:
            for cursor in outline(np.arange(i * 45 + 5, (i + 1) * 45, 5)):
                timed_preview(selection, cursor, timings)
        else:
            timed_preview(selection, target, timings)
        timed_preview(selection, target, timings)
        if i == len(anchors) - 1:
            selection.close()
        else:
            selection.add_anchor(target)
    seconds = perf_counter() - began
    result = metrics(selection, name, method, reference, timings, seconds)
    save_and_check(selection, folder / name / f"{method}.json", replay=replay)
    return result


def cooling_trial(folder, name, mode, cooling, enabled, replay):
    image = Image.open(folder / name / "input.png").convert("RGB")
    reference = Image.open(folder / name / "reference.png")
    cursors = outline(np.arange(0, 360, 4))
    times = []
    last_anchor_index = 0
    began = perf_counter()
    selection = Selection(image)
    selection.add_anchor(cursors[0])
    for i, cursor in enumerate(cursors[1:], 1):
        path = timed_preview(selection, cursor, times)
        # Each simulated mouse event occurs 100 ms after the previous one.
        candidate = cooling.observe(path, now=i * .1) if enabled else None
        if candidate is not None:
            selection.add_anchor(candidate, "auto")
            cooling.reset()
            # A common manual policy: click after 12 cursor samples without
            # a confirmed location. Match an automatic point to the closest
            # passed cursor sample, preserving its lag behind the free point.
            last_anchor_index = min(range(last_anchor_index, i + 1),
                                    key=lambda j: (cursors[j][0] - candidate[0]) ** 2
                                    + (cursors[j][1] - candidate[1]) ** 2)
        if i - last_anchor_index >= 12 or i == len(cursors) - 1:
            selection.add_anchor(cursor)
            cooling.reset()
            last_anchor_index = i
    selection.close()
    seconds = perf_counter() - began
    result = metrics(selection, name, mode, reference, times, seconds)
    result.update(enabled=enabled, **cooling.settings, event_interval_ms=100, manual_interval=12)
    save_and_check(selection, folder / name / f"{mode}.json", cooling, enabled, replay)
    return result


def deviation_trial(folder, mode, cooling, enabled, replay):
    """A cursor briefly follows the stronger exterior arc in the weak image."""
    image = Image.open(folder / "weak" / "input.png").convert("RGB")
    reference = Image.open(folder / "weak" / "reference.png")
    near_reference = np.asarray(reference.filter(ImageFilter.MaxFilter(7))) > 0
    cursors = [outline([angle], 1 if angle < 284 else 1.15)[0]
               for angle in range(274, 334, 4)] + outline([334, 338, 342, 346])
    times = []
    began = perf_counter()
    selection = Selection(image)
    selection.add_anchor(outline([270])[0])
    for i, cursor in enumerate(cursors, 1):
        path = timed_preview(selection, cursor, times)
        candidate = cooling.observe(path, now=i * .1) if enabled else None
        if candidate is not None:
            selection.add_anchor(candidate, "auto")
            cooling.reset()
    # Return to the intended contour and finish with the same manual anchors.
    for point in outline([346, 0, 45, 90, 135, 180, 225]):
        selection.add_anchor(point)
    selection.close()
    result = metrics(selection, "weak_deviation", mode, reference, times, perf_counter() - began)
    result.update(enabled=enabled, **cooling.settings, event_interval_ms=100,
                  auto_outside_3px=sum(kind == "auto" and not near_reference[y, x]
                                         for (x, y), kind in selection.anchors))
    save_and_check(selection, folder / "weak" / f"{mode}.json", cooling, enabled, replay)
    return result


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--samples-only", action="store_true")
    parser.add_argument("--verify-replay", action="store_true", help="Recompute every saved segment from its weights.")
    args = parser.parse_args()
    samples(args.output)
    if args.samples_only:
        return

    rows = []
    for name in (*CASES, "photo"):
        for method, weights in [("gradient", (0, 0, 1)), ("combined", DEFAULT_WEIGHTS)]:
            row = fixed_anchors(args.output, name, weights, method, args.verify_replay)
            rows.append(row)
            print(name, method, "IoU", row["iou"], "tree ms", round(row["tree_mean_ms"], 2), flush=True)
    write_table(args.output / "cost_comparison.csv", rows)

    rows = []
    for name in ("clear", "weak"):
        for mode, enabled, cooling in [("cool_off", False, PathCooling()),
                                       ("cool_default", True, PathCooling()),
                                       ("cool_fast", True, PathCooling(100, 2)),
                                       ("cool_slow", True, PathCooling(700, 5))]:
            row = cooling_trial(args.output, name, mode, cooling, enabled, args.verify_replay)
            rows.append(row)
            print(name, mode, "manual/auto", row["manual"], row["auto"], "IoU", row["iou"], flush=True)
    write_table(args.output / "cooling_comparison.csv", rows)
    rows = []
    for mode, enabled, cooling in [("deviation_off", False, PathCooling()),
                                   ("deviation_fast", True, PathCooling(100, 2)),
                                   ("deviation_default", True, PathCooling()),
                                   ("deviation_slow", True, PathCooling(700, 5))]:
        row = deviation_trial(args.output, mode, cooling, enabled, args.verify_replay)
        rows.append(row)
        print(mode, "incorrect automatic anchors", row["auto_outside_3px"], "IoU", row["iou"], flush=True)
    write_table(args.output / "cooling_deviation.csv", rows)
    print("Saved experiments:", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
