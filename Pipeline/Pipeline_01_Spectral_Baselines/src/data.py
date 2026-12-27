"""Load the Orobanche minor / red clover ASD spectra (Mendeley 10.17632/4kmm7j3kfz.1)."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "Data" / "raw"  # <project>/Data/raw

GROUPS = {
    "2024_GH": ("2024 GH.xlsx", "GH", 2024),
    "2024_Field": ("2024 Field.xlsx", "Field", 2024),
    "2025_GH": ("2025 GH.xlsx", "GH", 2025),
    "2025_Field": ("2025 Field.xlsx", "Field", 2025),
}


def load_all(raw_dir: Path = RAW_DIR):
    """Return X (n, 2151) float32, y (n,) int, meta DataFrame, wavelengths (2151,) int."""
    frames, wl = [], None
    for g, (fname, domain, year) in GROUPS.items():
        df = pd.read_excel(raw_dir / fname)
        spec_cols = [c for c in df.columns if str(c).isdigit()]
        cur_wl = np.array([int(c) for c in spec_cols])
        if wl is None:
            wl = cur_wl
        assert np.array_equal(wl, cur_wl), f"wavelength grid differs in {fname}"
        part = pd.DataFrame({
            "group": g,
            "domain": domain,
            "year": year,
            "sample_id": df["sample_id"].astype(str),
            "treatment": df["treatment"],
            "y": df["treatment_code"].astype(int),
        })
        part = pd.concat([part, df[spec_cols].astype(np.float32).set_axis(spec_cols, axis=1)], axis=1)
        frames.append(part)
    full = pd.concat(frames, ignore_index=True)
    # sample_id is only unique within (group, treatment)
    full["uid"] = full["group"] + "|" + full["treatment"] + "|" + full["sample_id"]
    assert full["uid"].is_unique, "duplicate (group, treatment, sample_id)"
    X = full[[c for c in full.columns if str(c).isdigit()]].to_numpy(np.float32)
    assert X.shape[1] == len(wl) and np.isfinite(X).all()
    meta = full[["uid", "group", "domain", "year", "sample_id", "treatment", "y"]].copy()
    return X, meta["y"].to_numpy(), meta, wl


if __name__ == "__main__":
    X, y, meta, wl = load_all()
    print("X", X.shape, "wl", wl[0], "-", wl[-1])
    print(meta.groupby(["group", "treatment"]).size().unstack())
    print("reflectance range", X.min(), X.max())
