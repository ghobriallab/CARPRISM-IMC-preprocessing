import argparse

# Normalisation options reference:
#  1  pctnorm                        baseline, no spatial corr.
#  2  pctnorm x gain                 pct first, then spatial corr.
#  3  gauss(pctnorm) x gain          smooth pct, then spatial corr.
#  4  log(gauss(pctnorm)) x gain     log-compress smooth pct, gain after
#  5  arcsinh(gauss) x gain          compress first, gain after
#  6  arctan(gauss) x gain           arctan compress first, gain after
#  7  arcsinh(gauss x gain, cf=0.5)  gain in linear, tight cofactor
#  8  arcsinh(gauss x gain, cf=1)    gain in linear, standard cofactor
#  9  arcsinh(gauss x gain, cf=2)    gain in linear, loose cofactor
# 10  sqrt(gauss x gain)             Poisson variance-stabilising
# 11  pctnorm(gauss x gain)          spatial corr. first -- correct order
# 12  arcsinh(gauss x gain^2)        amplified spatial correction

parser = argparse.ArgumentParser(
    description="Apply selected normalisation options to IMC stacks, "
                "saving one enhanced_N.tif per option per sample."
)
parser.add_argument("--proj_dir", type=str, required=True)
parser.add_argument("--options",  type=str, required=True,
                    help="Comma-separated option numbers to apply, e.g. 9,11")
parser.add_argument("--input",    type=str, default="corrected.tif")
parser.add_argument("--samples",  type=str, nargs="*", default=None,
                    help="Sample IDs to process; omit to run all")
args = parser.parse_args()

requested = set(int(x.strip()) for x in args.options.split(","))
invalid   = requested - set(range(1, 13))
if invalid:
    raise ValueError(f"Unknown option numbers: {invalid}. Valid range: 1-12.")

import sys
import numpy as np
import tifffile
from pathlib import Path
from skimage import filters, exposure

sys.path.append("/workspace/bone_marrow_seg/")
from bone_marrow_seg import v3 as bms
np.bool = np.bool_


def pctnorm(img, pct_lo=1, pct_hi=99.7):
    from skimage import exposure
    p_low, p_high = np.percentile(img, [pct_lo, pct_hi])
    return exposure.rescale_intensity(img, in_range=(p_low, p_high), out_range=(0, 1))

def pctnorm_stack(stack, pct_lo=1, pct_hi=99.7):
    out = stack.copy().astype(float)
    for i in range(stack.shape[0]):
        out[i] = pctnorm(stack[i], pct_lo=pct_lo, pct_hi=pct_hi)
    return out


# Determine which intermediates are actually needed
need_gain       = bool(requested - {1})
need_pct        = bool(requested & {1, 2, 3, 4})
need_gs         = bool(requested & {5, 6, 7, 8, 9, 10, 11, 12})
need_gsgain     = bool(requested & {7, 8, 9, 10, 11, 12})
need_gpct       = bool(requested & {3, 4})
need_pcn_gsgain = bool(requested & {11})

bms_params = bms.ImcLocalGainEstimatorParams()
bms_params.roi_size = 256
bms_params.target_variable = "fg"
bms_params.gain_scale_mode = "target"
bms_params.target_level = 10
estimator = bms.ImcLocalGainEstimator(bms_params)

proj_dir    = Path(args.proj_dir)
_all_dirs   = sorted(d for d in (proj_dir / "out" / "sample_data").iterdir() if d.is_dir())
if args.samples:
    _keep       = set(args.samples)
    sample_dirs = [d for d in _all_dirs if d.name in _keep]
    missing     = _keep - {d.name for d in sample_dirs}
    if missing:
        print(f"WARNING: sample IDs not found in sample_data: {missing}")
else:
    sample_dirs = _all_dirs
n_samples   = len(sample_dirs)

for s_idx, sample_dir in enumerate(sample_dirs, 1):
    sid      = sample_dir.name
    img_path = sample_dir / args.input
    if not img_path.exists():
        print(f"[{s_idx}/{n_samples}] {sid} — {args.input} missing, skipping")
        continue
    print(f"[{s_idx}/{n_samples}] {sid}")

    img = tifffile.imread(str(img_path)).astype(float)

    gain_img    = None
    _pct        = None
    _gs         = None
    _gsgain     = None
    _gpct       = None
    _pcn_gsgain = None

    if need_gain:
        tissue_mask = bms.get_imc_tissue_mask(img, final_close=1)
        gain_img    = estimator.estimate_gain(img, tissue_mask)
    if need_pct:
        _pct        = pctnorm_stack(img)
    if need_gs:
        _gs         = filters.gaussian(img, channel_axis=0, sigma=1)
    if need_gsgain:
        _gsgain     = _gs * gain_img
    if need_gpct:
        _gpct       = filters.gaussian(_pct, channel_axis=0, sigma=1)
    if need_pcn_gsgain:
        _pcn_gsgain = pctnorm_stack(_gsgain)

    def build(n):
        if   n == 1:  return _pct
        elif n == 2:  return _pct * gain_img
        elif n == 3:  return _gpct * gain_img
        elif n == 4:  return np.log1p(_gpct) * gain_img
        elif n == 5:  return np.arcsinh(_gs) * gain_img
        elif n == 6:  return np.arctan(_gs) * gain_img
        elif n == 7:  return np.arcsinh(_gsgain / 0.5)
        elif n == 8:  return np.arcsinh(_gsgain)
        elif n == 9:  return np.arcsinh(_gsgain / 2.0)
        elif n == 10: return np.sqrt(np.clip(_gsgain, 0, None))
        elif n == 11: return _pcn_gsgain
        elif n == 12: return np.arcsinh(_gs * gain_img ** 2)

    for n in sorted(requested):
        out_path = sample_dir / f"enhanced_{n}.tif"
        #if out_path.exists():
        #    print(f"  option {n:>2} — skip (exists)")
        #    continue
        print(f"  option {n:>2}", end=" ", flush=True)
        tifffile.imwrite(str(out_path), build(n).astype(np.float32))
        print(f"-> {out_path.name}")


print("Done.")