from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.data import (
    HARDVS30_CLASSES,
    _scan_dvs_lip,
    derive_class_subset_manifest,
    load_split_manifest,
    normalize_events,
)

REPO = Path(__file__).resolve().parents[1]
HARDVS_MANIFEST = REPO / "manifests" / "hardvs.json"


def _structured(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    events = np.zeros(n, dtype=[("t", "<i4"), ("x", "i1"), ("y", "i1"), ("p", "i1")])
    events["t"] = np.sort(rng.integers(0, 1_000_000, n))
    events["x"] = rng.integers(0, 128, n)
    events["y"] = rng.integers(0, 128, n)
    events["p"] = rng.integers(0, 2, n)
    return events


class DvsLipHardvs30Tests(unittest.TestCase):
    def test_structured_npy_events_are_normalized_field_by_field(self):
        events = _structured(50)
        out = normalize_events(events, ".npy")
        for key in "xyp":
            self.assertTrue(out[key].dtype == np.int64 and np.array_equal(out[key], events[key].astype(np.int64)))
        self.assertTrue(out["t"].dtype == np.float64 and np.array_equal(out["t"], events["t"].astype(np.float64)))

    def test_column_npy_events_are_unchanged(self):
        columns = np.arange(40, dtype=np.int64).reshape(10, 4)
        out = normalize_events(columns, ".npy")
        self.assertTrue(np.array_equal(out["x"], columns[:, 0]) and np.array_equal(out["t"], columns[:, 3].astype(np.float64)))

    def test_dvs_lip_scan_keeps_official_test_and_stratifies_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in (("train", 20), ("test", 5)):
                for word in ("bravo", "alpha"):
                    folder = root / "DVS-Lip" / split / word
                    folder.mkdir(parents=True)
                    for index in range(count):
                        np.save(folder / f"{index}.npy", _structured(5, index))
            splits = _scan_dvs_lip(root, 20240723)
        self.assertEqual({len(splits["train"]), len(splits["val"]), len(splits["test"])}, {36, 4, 10})
        self.assertTrue(all(row["id"].startswith("test/") for row in splits["test"]))
        labels = {row["id"].split("/")[1]: row["label"] for rows in splits.values() for row in rows}
        self.assertEqual(labels, {"alpha": 0, "bravo": 1})
        for name in ("train", "val"):
            self.assertEqual({row["label"] for row in splits[name]}, {0, 1})
        ids = [row["id"] for rows in splits.values() for row in rows]
        self.assertTrue(len(ids) == len(set(ids)) == 50)

    @unittest.skipUnless(HARDVS_MANIFEST.is_file(), "HARDVS manifest not present")
    def test_hardvs30_manifest_is_a_relabelled_class_subset(self):
        parent = json.loads(HARDVS_MANIFEST.read_text())
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "hardvs30.json"
            derived = derive_class_subset_manifest(HARDVS_MANIFEST, out)
            self.assertEqual(load_split_manifest(out)["split_hash"], derived["split_hash"])
        keep = {original: new for new, original in enumerate(HARDVS30_CLASSES)}
        for name, rows in parent["splits"].items():
            expected = [(row["id"], keep[row["label"]]) for row in rows if row["label"] in keep]
            self.assertEqual([(row["id"], row["label"]) for row in derived["splits"][name]], expected)
        self.assertEqual(derived["dataset_integrity"]["derived_from"]["split_hash"], parent["split_hash"])


if __name__ == "__main__":
    unittest.main()
