import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--sample_data_dir", type=str, required=True)
parser.add_argument("--panel", type=str, required=True)
parser.add_argument("--input", type=str, default="enhanced_9.tif", help="Named .tif to read from each sample dir")
parser.add_argument("--label", type=str, action="append", required=True,
                    help="Repeatable: name:ch1,ch2:min_size:max_size[:sigma][:save_big] — e.g. 'MK:CD61,CD31:133:2500:save_big'")
parser.add_argument("--sigma", type=float, default=1.0, help="Default Gaussian sigma (per-label sigma overrides this)")
args = parser.parse_args()

import os
import numpy as np
import pandas as pd
import tifffile
from pathlib import Path
from scipy.ndimage import label, generate_binary_structure
from skimage import filters


def label_components(binary_mask, sigma=1):
    img_out = filters.gaussian(binary_mask.astype(float), sigma=sigma)
    binary = img_out > filters.threshold_otsu(img_out)
    struct = generate_binary_structure(2, 2)  # 8-connectivity
    return label(binary, structure=struct)[0]


def filter_by_size(labeled_img, min_size=None, max_size=None):
    sizes = np.bincount(labeled_img.ravel())
    min_size = min_size if min_size is not None else 0
    max_size = max_size if max_size is not None else np.inf
    valid = (sizes >= min_size) & (sizes <= max_size)
    oversized = sizes > max_size
    return labeled_img * valid[labeled_img], labeled_img * oversized[labeled_img]


# Parse panel — channel order matches .tif axis 0
panel = pd.read_csv(args.panel)
_sort_col = "index" if "index" in panel.columns else "ind"
panel = panel.sort_values(_sort_col)
channel_names = panel["name"].tolist()

def ch_idx(marker):
    try:
        return channel_names.index(marker)
    except ValueError:
        raise ValueError(f"Marker '{marker}' not in panel. Available: {channel_names}")


# Parse label specs: name:ch1,ch2:min_size:max_size[:sigma][:save_big]
# Extra tokens after max_size: numeric → sigma override, "save_big" → write oversized tiff
label_specs = []
for spec in args.label:
    parts = spec.split(":")
    if len(parts) < 4:
        raise ValueError(f"--label must be name:channels:min_size:max_size[:sigma][:save_big], got: {spec!r}")
    name = parts[0]
    channels = parts[1].split(",")
    min_size = int(parts[2])
    max_size = int(parts[3])
    sigma = args.sigma
    save_big = False
    for token in parts[4:]:
        if token == "save_big":
            save_big = True
        else:
            sigma = float(token)
    label_specs.append(dict(name=name, channels=channels, min_size=min_size, max_size=max_size,
                            sigma=sigma, save_big=save_big))


for sample_dir in sorted(Path(args.sample_data_dir).iterdir()):

    if not sample_dir.is_dir():
        continue
    tif_path = sample_dir / args.input
    if not tif_path.exists():
        print(f"  Skipping {sample_dir.name}: {args.input} not found")
        continue

    print(sample_dir.name)
    img = tifffile.imread(tif_path)

    out_dir = sample_dir / "segmentation_masks"
    os.makedirs(out_dir, exist_ok=True)

    for spec in label_specs:
        indices = [ch_idx(ch) for ch in spec["channels"]]
        img_signal = np.mean(
            filters.gaussian(img[indices].astype(float), sigma=spec["sigma"]), axis=0
        )
        binary = img_signal > filters.threshold_yen(img_signal)
        comp = label_components(binary, sigma=spec["sigma"])
        comp_filt, comp_big = filter_by_size(comp, min_size=spec["min_size"], max_size=spec["max_size"])

        out_path = out_dir / f"{spec['name']}_mask.tiff"
        tifffile.imwrite(out_path, comp_filt.astype(np.int32))
        n_obj = len(np.unique(comp_filt)) - 1
        print(f"  {spec['name']}: {n_obj} objects → {out_path.name}")

        if spec["save_big"]:
            big_path = out_dir / f"{spec['name']}_big.tiff"
            tifffile.imwrite(big_path, comp_big.astype(np.int32))
            n_big = len(np.unique(comp_big)) - 1
            print(f"  {spec['name']} (big): {n_big} objects → {big_path.name}")
