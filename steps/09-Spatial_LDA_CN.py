#!/usr/bin/env python
"""
Spatial-LDA cellular-neighborhood (CN) parameter sweep.

Fast pattern:
  * featurize once (cached to disk)
  * train topics on a 5% stratified subsample (cheap; components_ is well
    estimated from a subsample)
  * infer regularized topic weights on ALL cells once per topic count
  * write per-cell hard topic assignments to a single CSV, one column per CN
    count (CN_k3 ... CN_k11), alongside the original per-cell table.

K = 8 (CN_k8) is the CN assignment used downstream (cn_id).

Usage (long-running; ~2 h per K for inference on ~1.2M cells):
    IMC_DATA_ROOT=/path/to/imc python -u 09-Spatial_LDA_CN.py 2>&1 | tee sweep.log
"""

import functools
import logging
import os
import pickle
import sys
import time

# IMPORTANT: cap BLAS/OpenMP threads BEFORE numpy/pandas import. Each of the
# N_PARALLEL_PROCESSES workers otherwise spawns its own BLAS thread pool, and
# N_procs x T_threads oversubscribes the cores and *slows down* the solve.
# One BLAS thread per process lets n_parallel_processes scale cleanly.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------------
# tqdm: neutralize the Jupyter widget progress bar for headless runs.
# ----------------------------------------------------------------------------
import tqdm
from tqdm import tqdm as _tqdm
tqdm.tqdm_notebook = _tqdm
tqdm.tqdm_notebook.tqdm = _tqdm

import spatial_lda.featurization
import spatial_lda.online_lda
import spatial_lda.model
from spatial_lda.featurization import (
    featurize_samples,
    neighborhood_to_marker,
    make_merged_difference_matrices,
)

_silent_bar = functools.partial(_tqdm, disable=True)
for _m in (spatial_lda.featurization, spatial_lda.online_lda, spatial_lda.model):
    _m.tqdm = _silent_bar

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger()


def _atomic_pickle(obj, path):
    """Write a pickle atomically (tmp file + rename) so a kill can't corrupt it."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _atomic_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ============================================================================
# CONFIG
# ============================================================================

DATA_ROOT = os.environ.get("IMC_DATA_ROOT", "/path/to/imc")
RES_DIR = f"{DATA_ROOT}/immunotherapy_cohort/results/phenograph__cohorts_merged"

# study ROIs (de-identified sample table; see README)
cohort_sids = pd.read_csv(f"{DATA_ROOT}/study_samples.csv").sample_id.tolist()

# per-cell labels written by singlecell_object_assembly.ipynb ("Unified: Granular Subsets")
DATA_CSV = f"{RES_DIR}/h5ad/merged_cohort-ph_labels_full.csv"

OUTDIR = f"{RES_DIR}/spatial_LDA_sweep"              # model / weight caches
CELL_CSV = f"{RES_DIR}/output_data/cell_topics.csv"  # per-cell table + CN columns (CN_k8 = cn_id)

# --- data subsetting -------------------------------------------------------
# SUBSET_TESTING = True limits the run to the first N_TEST_SAMPLES samples.
SUBSET_TESTING = False
N_TEST_SAMPLES = 10
# ROIs excluded from the CN analysis
DROP_SAMPLE_IDS = ["RRMM_ide017_Pre_ROI1", "RRMM_ide007_Pre_ROI1", "CARP_008_BL1_ROI1"]

# --- featurization ---------------------------------------------------------
RADIUS = 100
N_PARALLEL_PROCESSES = 8      # featurize + train + infer; lower if RAM-bound

# --- sweep -----------------------------------------------------------------
N_TOPICS_SWEEP = [3, 4, 5, 6, 7, 8, 9, 10, 11]
DIFFERENCE_PENALTY = 0.25
TRAIN_FRACTION = 0.05         # learn topics from 5% of cells
N_ITERS = 3                   # drop to 2 for a faster ranking pass
RANDOM_STATE = 0

# --- model hyperparameters -------------------------------------------------
ADMM_RHO = 0.1
PRIMAL_DUAL_MU = 10
MAX_DIRICHLET_LS_ITER = 100
# ============================================================================


def load_and_prepare():
    """Load the label CSV and build the per-cell x/y/sample_id/label table."""
    logger.info("loading %s", DATA_CSV)
    cell_df = pd.read_csv(DATA_CSV)
    cell_df = cell_df[cell_df.is_cell]
    cell_df = cell_df[cell_df["size"] > 10]
    cell_df = cell_df[cell_df["sample_id"].isin(cohort_sids)]

    cell_df = (cell_df.groupby(["source", "sample_id", "cell_id", "lineage_geog_qc"])[["x", "y"]]
                      .mean()
                      .reset_index())
    cell_df["label"] = cell_df["lineage_geog_qc"]
    cell_df = cell_df[~cell_df["label"].isin(["qc", "bone"])]

    if SUBSET_TESTING:
        keep = cell_df.sample_id.unique()[:N_TEST_SAMPLES]
        cell_df = cell_df[cell_df.sample_id.isin(keep)]
        logger.info("SUBSET_TESTING on: using first %d samples", N_TEST_SAMPLES)

    cell_df = cell_df[~cell_df.sample_id.isin(DROP_SAMPLE_IDS)]
    cell_df.reset_index(drop=True, inplace=True)
    logger.info("prepared %d cells across %d samples",
                len(cell_df), cell_df.sample_id.nunique())
    return cell_df


def featurize(cell_df):
    """One-hot cell types -> neighborhood counts -> features + difference matrices.

    A stable per-sample `feat_pos` key is added to cell_df so inferred topic
    weights, which are indexed by (sample_id, position), map back onto the
    right original cells.
    """
    # stable ordering so within-sample position matches the featurized index
    cell_df = cell_df.sort_values("sample_id", kind="stable").reset_index(drop=True)
    cell_df["feat_pos"] = cell_df.groupby("sample_id", sort=True).cumcount()

    onehot = pd.get_dummies(cell_df["label"]).astype(float)
    cell_types = list(onehot.columns)
    logger.info("cell-type vocabulary: %s", cell_types)

    feat_frame = pd.concat(
        [cell_df[["x", "y", "sample_id"]].reset_index(drop=True),
         onehot.reset_index(drop=True)],
        axis=1,
    )
    feat_frame["is_index"] = True   # featurize every cell's neighborhood

    sample_dfs = {sid: sdf.reset_index(drop=True)
                  for sid, sdf in feat_frame.groupby("sample_id", sort=True)}

    feature_fn = functools.partial(neighborhood_to_marker, markers=cell_types)
    logger.info("featurizing (radius=%s)...", RADIUS)
    features_df = featurize_samples(
        sample_dfs, feature_fn, RADIUS,
        "is_index", "x", "y",
        n_processes=N_PARALLEL_PROCESSES,
        include_anchors=True,
    )
    logger.info("building difference matrices...")
    diff_matrices = make_merged_difference_matrices(features_df, sample_dfs, "x", "y")
    return cell_df, sample_dfs, features_df, diff_matrices, cell_types


def get_features():
    """Featurize once and cache to disk; reuse the cache on reruns."""
    feat_path = os.path.join(OUTDIR, "_features.pkl")
    if os.path.exists(feat_path):
        try:
            logger.info("loading cached features from %s", feat_path)
            with open(feat_path, "rb") as f:
                return pickle.load(f)
        except Exception as e:                     # corrupt/partial cache -> recompute
            logger.warning("feature cache unreadable (%s); recomputing", e)

    cell_df = load_and_prepare()
    bundle = featurize(cell_df)
    _atomic_pickle(bundle, feat_path)
    logger.info("cached features -> %s", feat_path)
    return bundle


def assign_topics(weights, n_topics):
    """Hard assignment (argmax topic) per cell, as a (sample_id, feat_pos) table."""
    return pd.DataFrame({
        "sample_id": [ix[0] for ix in weights.index],
        "feat_pos": [ix[1] for ix in weights.index],
        f"CN_k{n_topics}": weights.values.argmax(1),
    })


def sweep(cell_df, sample_dfs, features_df, diff_matrices):
    # one shared 5% stratified subsample + its difference matrices, reused for
    # every topic count (the subsample and its graph don't depend on n_topics)
    sample_idxs = features_df.index.map(lambda x: x[0])
    try:
        train_features, _ = train_test_split(
            features_df, train_size=TRAIN_FRACTION,
            stratify=sample_idxs, random_state=RANDOM_STATE,
        )
    except ValueError as e:
        # stratify fails if a sample has too few cells, or 5% < n_samples
        logger.warning("stratified split failed (%s); using random split", e)
        train_features, _ = train_test_split(
            features_df, train_size=TRAIN_FRACTION, random_state=RANDOM_STATE,
        )
    logger.info("training subsample: %d of %d cells (%.0f%%)",
                len(train_features), len(features_df), 100 * TRAIN_FRACTION)
    train_diff = make_merged_difference_matrices(train_features, sample_dfs, "x", "y")

    cell_out = cell_df.copy()   # per-cell table we append CN columns to

    for n_topics in N_TOPICS_SWEEP:
        tag = f"topics{n_topics}_pen{DIFFERENCE_PENALTY}"
        model_path = os.path.join(OUTDIR, f"spatial_lda_{tag}.pkl")
        weights_path = os.path.join(OUTDIR, f"_weights_k{n_topics}.pkl")

        # --- get per-cell weights, reusing cached work where possible --------
        weights = None
        if os.path.exists(weights_path):
            try:
                print(f"[{time.strftime('%H:%M:%S')}] load cached weights k={n_topics}", flush=True)
                with open(weights_path, "rb") as f:
                    weights = pickle.load(f)
            except Exception as e:                 # corrupt cache -> recompute below
                print(f"weights cache k={n_topics} unreadable ({e}); recomputing", flush=True)

        if weights is None:
            print(f"[{time.strftime('%H:%M:%S')}] training k={n_topics} ...", flush=True)
            t0 = time.time()
            try:
                model = None
                if os.path.exists(model_path):
                    try:
                        with open(model_path, "rb") as f:
                            model = pickle.load(f)
                    except Exception:
                        model = None               # corrupt model -> retrain
                if model is None:
                    model = spatial_lda.model.train(
                        train_features, train_diff,
                        n_topics=n_topics,
                        difference_penalty=DIFFERENCE_PENALTY,
                        n_parallel_processes=N_PARALLEL_PROCESSES,
                        n_iters=N_ITERS,
                        verbosity=1,
                        admm_rho=ADMM_RHO,
                        primal_dual_mu=PRIMAL_DUAL_MU,
                        max_dirichlet_ls_iter=MAX_DIRICHLET_LS_ITER,
                    )
                    _atomic_pickle(model, model_path)

                # infer regularized weights on ALL cells (once)
                inferred = spatial_lda.model.infer(
                    model.components_, features_df, diff_matrices,
                    difference_penalty=DIFFERENCE_PENALTY,
                    n_parallel_processes=N_PARALLEL_PROCESSES,
                )
                # infer returns a model-like object; .topic_weights holds the weights
                weights = getattr(inferred, "topic_weights", inferred)
                _atomic_pickle(weights, weights_path)
                print(f"[{time.strftime('%H:%M:%S')}] done k={n_topics} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            except Exception as e:
                print(f"FAILED k={n_topics}: {e}", flush=True)
                continue

        # --- append this CN column and rewrite the CSV (crash-safe) ----------
        assign = assign_topics(weights, n_topics)
        cell_out = cell_out.merge(assign, on=["sample_id", "feat_pos"], how="left")
        _atomic_csv(cell_out, CELL_CSV)
        print(f"[{time.strftime('%H:%M:%S')}] wrote {CELL_CSV} (+CN_k{n_topics})", flush=True)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(os.path.dirname(CELL_CSV), exist_ok=True)
    cell_df, sample_dfs, features_df, diff_matrices, cell_types = get_features()
    print(f"features: {features_df.shape[0]} cells x {features_df.shape[1]} cell types",
          flush=True)
    sweep(cell_df, sample_dfs, features_df, diff_matrices)
    print(f"sweep complete. per-cell assignments in {CELL_CSV}", flush=True)


if __name__ == "__main__":
    main()
