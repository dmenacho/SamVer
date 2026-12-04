"""Class names and colors (same as vernata/resources/configs/dataset_configs/*.yaml)."""

import numpy as np

CLASSES = {
    "wildscenes": [
        "bush", "dirt", "fence", "grass", "gravel", "log", "mud", "object",
        "other-terrain", "rock", "structure", "tree-foliage", "tree-trunk",
    ],
    "semantickitti": [
        "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
        "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
        "vegetation", "trunk", "terrain", "pole", "traffic-sign",
    ],
}

COLORS = {
    "wildscenes": [
        (230, 25, 75), (60, 180, 75), (0, 128, 128), (128, 128, 128), (145, 30, 180),
        (128, 128, 0), (255, 225, 25), (250, 190, 190), (70, 240, 240), (170, 255, 195),
        (170, 110, 40), (210, 245, 60), (240, 50, 230),
    ],
    "semantickitti": [
        (100, 150, 245), (100, 230, 245), (30, 60, 150), (80, 30, 180), (100, 80, 250),
        (255, 30, 30), (255, 40, 200), (150, 30, 90), (255, 0, 255), (255, 150, 255),
        (75, 0, 75), (175, 0, 75), (255, 200, 0), (255, 120, 50), (0, 175, 0),
        (135, 60, 0), (150, 240, 80), (255, 240, 150), (255, 0, 0),
    ],
}
UNLABELLED_COLOR = (60, 60, 60)


def color_array(dataset: str, labels: np.ndarray) -> np.ndarray:
    """(N,) labels -> (N,3) RGB in 0..1; -1 (unlabelled) is dark grey."""
    table = np.array(COLORS[dataset] + [UNLABELLED_COLOR], dtype=np.float32) / 255.0
    idx = np.where(labels < 0, len(COLORS[dataset]), labels)
    return table[idx]
