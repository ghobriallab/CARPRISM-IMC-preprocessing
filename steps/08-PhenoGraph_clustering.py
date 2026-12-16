import argparse
import gc
import os
import sys
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import phenograph


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="PhenoGraph clustering on pre-processed IMC .h5ad files (notebook import output)."
)
parser.add_argument("--adata",          type=str, required=True,
                    help="Path to input .h5ad.")
parser.add_argument("--markers",        action='append', metavar='NAME:M1,M2,...',
                    default=[],
                    help="Named marker set for clustering. Repeatable. "
                         "A 'pg-all' run over every panel marker is always included. "
                         "e.g. --markers linmin:CD163,CD11b,CD45,CD4,CD68,CD138,CD8a,CD3")
parser.add_argument("--mat",            type=str, default="X",
                    help="Comma-separated matrices to cluster on. 'X' = adata.X; "
                         "any other value is treated as a layer name. Default: X. "
                         "e.g. --mat X,enh   or   --mat enh")
parser.add_argument("--k",              type=int, default=30)
parser.add_argument("--subsample_frac", type=float, default=0.05)
parser.add_argument("--norm",           type=str, default="none",
                    choices=["none", "arcsinh", "log1p"],
                    help="Transform applied to X before clustering. "
                         "Default 'none' — correct for notebook .h5ad where X is "
                         "already arcsinh-transformed. Does not apply to named layers.")
parser.add_argument("--scale",          action="store_true",
                    help="Per-marker z-score (StandardScaler) applied to each "
                         "marker set immediately before PhenoGraph.")
parser.add_argument("--subset",         type=str, default=None,
                    help="Subset cells before clustering. Format: 'col:val1,val2'. "
                         "e.g. --subset source:it   or   --subset run_batch:Feb26,Jul25")
parser.add_argument("--out",            type=str, default=None,
                    help="Output CSV path for .obs. "
                         "Defaults to <adata_stem>-obs.csv next to the input file.")
args = parser.parse_args()

mat_names   = [m.strip() for m in args.mat.split(',') if m.strip()]
layer_names = [m for m in mat_names if m != 'X']


# ---------------------------------------------------------------------------
# PhenoGraph
# ---------------------------------------------------------------------------
def run_phenograph(adata, marker_sets, k, subsample_frac, scale, layer, mat_label):
    """Run PhenoGraph on one matrix source (X or a named layer) for all marker sets."""
    n       = len(adata)
    sub_idx = (np.random.choice(n, int(n * subsample_frac), replace=False)
               if subsample_frac < 1.0 else None)

    for label, markers in marker_sets.items():
        col = f'pg-{label}_{mat_label}'
        print(f"  [{col}]  {len(markers)} markers", flush=True)

        sub = adata[:, markers]
        src = sub.layers[layer] if layer else sub.X
        X   = np.nan_to_num(np.asarray(src, dtype=np.float64).copy(),
                            nan=0.0, posinf=0.0, neginf=0.0)
        if scale:
            X = np.nan_to_num(StandardScaler().fit_transform(X),
                              nan=0.0, posinf=0.0, neginf=0.0)

        if sub_idx is not None:
            print(f"    fitting graph on {len(sub_idx):,} / {n:,} cells, "
                  f"propagating via 1-NN ...", flush=True)
            comm, _, _ = phenograph.cluster(X[sub_idx], k=k)
            communities = KNeighborsClassifier(n_neighbors=1).fit(X[sub_idx], comm).predict(X)
        else:
            communities, _, _ = phenograph.cluster(X, k=k)

        adata.obs[col] = pd.Categorical(communities.astype(str))
        print(f"    → {len(set(communities.tolist()))} clusters", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# 1. Load
print(f"Loading {args.adata} ...", flush=True)
_raw = ad.read_h5ad(args.adata)
print(f"  {_raw.shape[0]:,} cells × {_raw.shape[1]} markers", flush=True)

# Validate requested layers exist before stripping
for lname in layer_names:
    if lname not in _raw.layers:
        sys.exit(f"Layer {lname!r} not found in {args.adata}. "
                 f"Available layers: {list(_raw.layers.keys())}")

# 2. Strip to lean AnnData — keep X + requested layers only; free everything else
X_dense = np.asarray(
    _raw.X.toarray() if scipy.sparse.issparse(_raw.X) else _raw.X,
    dtype=np.float32,
)
_obs    = _raw.obs.copy()
_var    = pd.DataFrame(index=_raw.var_names)
_layers = {
    lname: np.asarray(
        _raw.layers[lname].toarray() if scipy.sparse.issparse(_raw.layers[lname])
        else _raw.layers[lname],
        dtype=np.float32,
    )
    for lname in layer_names
}
del _raw
gc.collect()

adata = ad.AnnData(X=X_dense, obs=_obs, var=_var, layers=_layers)
del X_dense, _obs, _var, _layers
gc.collect()
layer_info = (', '.join(layer_names)) if layer_names else 'none'
print(f"  Stripped to X + obs. Extra layers kept: {layer_info}", flush=True)

# 3. Subset
if args.subset:
    if ':' not in args.subset:
        sys.exit(f"--subset must be 'col:val1,val2'. Got: {args.subset!r}")
    col, vals_str = args.subset.split(':', 1)
    vals = [v.strip() for v in vals_str.split(',')]
    if col not in adata.obs.columns:
        sys.exit(f"--subset column {col!r} not in obs. "
                 f"Available columns: {list(adata.obs.columns)}")
    mask  = adata.obs[col].astype(str).isin(vals)
    adata = adata[mask].copy()
    gc.collect()
    print(f"  Subset [{col} ∈ {vals}]: {len(adata):,} cells retained.", flush=True)

# 4. Normalization — applied to X only; layers are used as-is
if args.norm == 'arcsinh':
    print("  Applying arcsinh to X ...", flush=True)
    adata.X = np.arcsinh(np.asarray(adata.X, dtype=np.float32))
elif args.norm == 'log1p':
    print("  Applying log1p to X ...", flush=True)
    adata.X = np.log1p(np.asarray(adata.X, dtype=np.float32))
else:
    print("  Norm: none (X used as-is).", flush=True)

# 5. Marker sets — named sets from --markers, plus always-on 'all'
var_set = set(adata.var_names)
marker_sets = {}
for entry in (args.markers or []):
    if ':' not in entry:
        print(f"  WARNING: malformed --markers entry {entry!r} (expected NAME:M1,M2,...) — skipping.",
              file=sys.stderr)
        continue
    name, mlist = entry.split(':', 1)
    requested = [m.strip() for m in mlist.split(',') if m.strip()]
    found     = [m for m in requested if m in var_set]
    missing   = [m for m in requested if m not in var_set]
    if missing:
        print(f"  WARNING [{name}]: not in panel, ignoring: {missing}", file=sys.stderr)
    if not found:
        print(f"  ERROR [{name}]: no valid markers — skipping this set.", file=sys.stderr)
        continue
    marker_sets[name] = found
marker_sets['all'] = list(adata.var_names)

# 6. Cluster — once per matrix source
print(f"PhenoGraph: k={args.k}, subsample_frac={args.subsample_frac}, scale={args.scale}",
      flush=True)
for mat_name in mat_names:
    layer = None if mat_name == 'X' else mat_name
    print(f"\n  Matrix: {mat_name}", flush=True)
    run_phenograph(adata, marker_sets, k=args.k,
                   subsample_frac=args.subsample_frac,
                   scale=args.scale,
                   layer=layer,
                   mat_label=mat_name)

# 7. Save obs only
if args.out:
    out_path = args.out
else:
    stem       = os.path.splitext(args.adata)[0]
    subset_tag = f'_{args.subset.replace(":", "-")}' if args.subset else ''
    out_path   = f'{stem}-obs{subset_tag}.csv'
adata.obs.to_csv(out_path)
print(f"\n[saved] {out_path}  ({len(adata.obs):,} rows × {len(adata.obs.columns)} cols)",
      flush=True)