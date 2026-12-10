"""Retina study plumbing: task switch, RGB loading, 384 px models, preprocessing, labels.

The fetal study must be untouched: a config without `task:` still means 4 grayscale
classes on the Spanish splits.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_retina_splits import frame  # noqa: E402
from retina_preprocess import retina_box, square  # noqa: E402
from src.data import build_transform  # noqa: E402
from src.models import build_model  # noqa: E402
from src.tasks import get_task  # noqa: E402


def test_default_task_is_fetal():
    t = get_task({})
    assert (t.name, t.num_classes, t.color, t.train_split, t.drive_subdir) == ("fetal", 4, "L", "spain_train", "")
    r = get_task({"task": "retina"})
    assert (r.num_classes, r.color, r.splits_dir, r.drive_subdir) == (2, "RGB", "splits/retina", "retina")


def test_transforms_keep_colour_only_for_retina():
    rgb = Image.fromarray(np.dstack([np.full((50, 60), v, np.uint8) for v in (200, 80, 30)]))
    x = build_transform(False, 384, mean=(0, 0, 0), std=(1, 1, 1), color="RGB")(rgb)
    assert x.shape == (3, 384, 384) and not torch.allclose(x[0], x[2])
    g = build_transform(False, 224, mean=(0, 0, 0), std=(1, 1, 1))(rgb.convert("L"))
    assert g.shape == (3, 224, 224) and torch.allclose(g[0], g[2])        # grey copied, as before


def test_transformers_built_at_384():
    for m in ("vits16", "dinov3s"):
        net = build_model(m, 2, 0.2, pretrained=False, image_size=384).eval()
        with torch.no_grad():
            assert net(torch.zeros(1, 3, 384, 384)).shape == (1, 2)


def test_retina_crop_and_square():
    img = np.zeros((480, 640, 3), np.uint8)
    img[40:440, 120:520] = 150                        # the "retina"
    assert retina_box(img) == (120, 40, 520, 440)
    assert retina_box(np.zeros((10, 10, 3), np.uint8)) is None
    assert square(Image.new("RGB", (300, 200))).size == (300, 300)


def test_referable_means_grade_two_or_more():
    df = frame(["a", "b", "c", "d", "e"], [0, 1, 2, 3, 4], ["p"] * 5, "aptos", "India")
    assert df["label"].tolist() == [0, 0, 1, 1, 1]
    assert df["path"].iloc[0] == "data/raw/retina/aptos/a.jpg"
