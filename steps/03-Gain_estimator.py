import argparse

parser = argparse.ArgumentParser(
    description="Estimate BMS local gain and tissue mask for each IMC sample. "
                "Saves estimated_gain.tif and tissue_mask.npz into each sample directory."
)
parser.add_argument("--proj_dir", type=str, required=True)
parser.add_argument("--input",    type=str, default="corrected.tif",
                    help="Input image filename within each sample directory (default: corrected.tif)")
parser.add_argument("--samples",  type=str, nargs="*", default=None,
                    help="Sample IDs to process; omit to run all")
args = parser.parse_args()

import sys
import numpy as np
import tifffile
from pathlib import Path
from scipy.sparse import csr_matrix, save_npz
from tqdm import tqdm

sys.path.append("/workspace/bone_marrow_seg/")
from bone_marrow_seg import v3 as bms
np.bool = np.bool_

bms_params = bms.ImcLocalGainEstimatorParams()
bms_params.roi_size = 256
bms_params.target_variable = "fg"
bms_params.gain_scale_mode = "target"
bms_params.target_level = 10
estimator = bms.ImcLocalGainEstimator(bms_params)

proj_dir  = Path(args.proj_dir)
_all_dirs = sorted(d for d in (proj_dir / "out" / "sample_data").iterdir() if d.is_dir())
if args.samples:
    _keep       = set(args.samples)
    sample_dirs = [d for d in _all_dirs if d.name in _keep]
    missing     = _keep - {d.name for d in sample_dirs}
    if missing:
        print(f"WARNING: sample IDs not found in sample_data: {missing}")
else:
    sample_dirs = _all_dirs
n_samples = len(sample_dirs)

pbar = tqdm(sample_dirs, unit="sample")
for sample_dir in pbar:
    sid      = sample_dir.name
    pbar.set_description(sid)
    out_gain = sample_dir / "estimated_gain.tif"
    #if out_gain.exists():
    #    print(f"skip (estimated_gain.tif exists)")
    #    continue

    img_path = sample_dir / args.input
    if not img_path.exists():
        tqdm.write(f"{sid} — {args.input} missing, skipping")
        continue

    img = tifffile.imread(str(img_path)).astype(float)

    tissue_mask = bms.get_imc_tissue_mask(img, final_close=1)
    gain_img    = estimator.estimate_gain(img, tissue_mask)

    tifffile.imwrite(str(out_gain), gain_img.astype(np.float32))
    save_npz(str(sample_dir / "tissue_mask.npz"), csr_matrix(tissue_mask.astype(np.uint8)))

print("Done.")