"""The two studies that share this code: fetal planes and diabetic retinopathy.

A config's optional `task:` key picks one (default "fetal", so every fetal config,
run and output stays exactly as it was). Everything that differs between the two
studies lives here; see docs/retina_protocol.md for why each value is what it is.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    num_classes: int
    color: str              # PIL mode the images are read in: "L" (grayscale) or "RGB"
    train_split: str        # split name, looked up in splits_dir
    val_split: str
    splits_dir: str         # relative to the project root
    drive_subdir: str       # runs/ and outputs/ live under DRIVE_ROOT / drive_subdir


TASKS = {
    "fetal": Task("fetal", 4, "L", "spain_train", "spain_val", "splits", ""),
    "retina": Task("retina", 2, "RGB", "eyepacs_train", "eyepacs_val", "splits/retina", "retina"),
}


def get_task(cfg_or_name) -> Task:
    name = cfg_or_name if isinstance(cfg_or_name, str) else cfg_or_name.get("task", "fetal")
    if name not in TASKS:
        raise ValueError(f"Unknown task '{name}'; choose from {sorted(TASKS)}")
    return TASKS[name]
