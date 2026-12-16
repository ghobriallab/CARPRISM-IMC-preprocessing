"""Bone (collagen) mask per ROI -> out/sample_data/<sample>/segmentation_masks/<mask_id>__bone.tiff

Uses the adaptive-statistics bone segmenter from bone_marrow_seg (v3): a collagen channel is contrasted against
"non-bone" channels. Used for the CAR-PRISM cohort only (the RRMM panel has no collagen channel).
"""
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--proj_dir", type=str, required=True)
parser.add_argument("--mask_id", type=str, default="H3_maxB12__pctnorm", help="Output name prefix")
parser.add_argument("--input", type=str, default="corrected.tif")
parser.add_argument("--bone_channel", type=int, default=0, help="Collagen channel index")
parser.add_argument("--nonbone_channels", type=int, nargs="+", default=[29, 30, 31])
args = parser.parse_args()

import sys
import os
import numpy as np
import tifffile
from pathlib import Path

sys.path.append('/workspace/bone_marrow_seg/')
from bone_marrow_seg import v3 as bms

params = bms.BMSegmenterParams()
params.bone.bone_channel = args.bone_channel
params.bone.nonbone_channels = args.nonbone_channels

segmenter = bms.BMSegmenter()
segmenter.setup(params)

np.bool = np.bool_

for sample_dir in sorted(Path(args.proj_dir).glob("out/sample_data/*")):
    print(sample_dir)
    segmenter.new_input(tifffile.imread(sample_dir / args.input))
    bone_mask = segmenter.get_bone_mask()

    os.makedirs(sample_dir / "segmentation_masks", exist_ok=True)
    bone_path = sample_dir / "segmentation_masks" / f"{args.mask_id}__bone.tiff"
    tifffile.imwrite(bone_path, bone_mask)
    print(f"  Written: {bone_path}")
