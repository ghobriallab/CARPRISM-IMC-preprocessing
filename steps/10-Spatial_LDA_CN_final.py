#!/usr/bin/env python
"""
Final cellular-neighbourhood (CN) assignment: K = 8 re-run on a larger subsample + stability check.

Retrains K = 8 on a different, larger subsample (25% of cells, seed 1; max_dirichlet_iter raised to 100),
re-infers topic weights for all cells and
  * compares to the sweep's K = 8 run (09-Spatial_LDA_CN.py): Hungarian-matched topic-signature
    correlation and adjusted Rand index of per-cell labels
  * writes the per-cell argmax of this run as CN_k8_final (0-based) into output_data/cell_topics.csv.
    cn_id = CN_k8_final + 1 (1 CN1_Mac, 2 CN2_MyeMac, 3 CN3_Tcell, 4 CN4_Other, 5 CN5_OtherMac,
    6 CN6_EC, 7 CN7_Mye, 8 CN8_PC).

Reuses the cached features and sweep pickles from 09-Spatial_LDA_CN.py.
    IMC_DATA_ROOT=/path/to/imc python -u 10-Spatial_LDA_CN_final.py 2>&1 | tee cn_final.log
"""

import os
import pickle
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import train_test_split

import functools
import tqdm
from tqdm import tqdm as _tqdm
tqdm.tqdm_notebook = _tqdm
tqdm.tqdm_notebook.tqdm = _tqdm

import spatial_lda.featurization
import spatial_lda.online_lda
import spatial_lda.model
from spatial_lda.featurization import make_merged_difference_matrices

_silent = functools.partial(_tqdm, disable=True)
for _m in (spatial_lda.featurization, spatial_lda.online_lda, spatial_lda.model):
    _m.tqdm = _silent


# ===================== CONFIG — same params as the sweep =====================

DATA_ROOT = os.environ.get("IMC_DATA_ROOT", "/path/to/imc")
RES_DIR = f"{DATA_ROOT}/immunotherapy_cohort/results/phenograph__cohorts_merged"
OUTDIR = f"{RES_DIR}/spatial_LDA_sweep"               # caches from 09-Spatial_LDA_CN.py
CELL_CSV = f"{RES_DIR}/output_data/cell_topics.csv"   # gets the CN_k8_final column
CHOSEN_K = 8

DIFFERENCE_PENALTY = 0.25
N_PARALLEL_PROCESSES = 8
ADMM_RHO = 0.1
PRIMAL_DUAL_MU = 10
MAX_DIRICHLET_LS_ITER = 100
MAX_DIRICHLET_ITER = 100      # raised from the default 20 (see convergence guard)

# second run: different seed, optionally a bigger slice
TRAIN_FRACTION_B = 0.25
RANDOM_STATE_B = 1
N_ITERS_B = 3

# inference on all cells (required for CN_k8_final)
RUN_INFERENCE = True
# ============================================================================


def norm_rows(M):
    M = np.asarray(M, dtype=float)
    return M / M.sum(axis=1, keepdims=True)


def match_topics(cA, cB):
    """Hungarian-match topics between two runs; return matched correlations."""
    A, B = norm_rows(cA), norm_rows(cB)
    C = np.corrcoef(A, B)[:len(A), len(A):]      # K x K cross-correlation
    row, col = linear_sum_assignment(-C)
    return col, C[row, col]


def main():
    with open(os.path.join(OUTDIR, "_features.pkl"), "rb") as f:
        cell_df, sample_dfs, features_df, diff_matrices, cell_types = pickle.load(f)
    print(f"features: {features_df.shape[0]} cells x {features_df.shape[1]} types", flush=True)

    # ---- run A: what the sweep already produced --------------------------
    model_a_path = os.path.join(OUTDIR, f"spatial_lda_topics{CHOSEN_K}_pen{DIFFERENCE_PENALTY}.pkl")
    with open(model_a_path, "rb") as f:
        model_a = pickle.load(f)
    print(f"loaded run A: {model_a_path}", flush=True)

    # ---- run B: retrain on a different subsample -------------------------
    sample_idxs = features_df.index.map(lambda x: x[0])
    try:
        train_b, _ = train_test_split(features_df, train_size=TRAIN_FRACTION_B,
                                      stratify=sample_idxs, random_state=RANDOM_STATE_B)
    except ValueError:
        train_b, _ = train_test_split(features_df, train_size=TRAIN_FRACTION_B,
                                      random_state=RANDOM_STATE_B)
    print(f"run B subsample: {len(train_b)} cells ({100*TRAIN_FRACTION_B:.0f}%), seed {RANDOM_STATE_B}",
          flush=True)
    diff_b = make_merged_difference_matrices(train_b, sample_dfs, "x", "y")

    model_b = spatial_lda.model.train(
        train_b, diff_b,
        n_topics=CHOSEN_K,
        difference_penalty=DIFFERENCE_PENALTY,
        n_parallel_processes=N_PARALLEL_PROCESSES,
        n_iters=N_ITERS_B,
        verbosity=1,
        admm_rho=ADMM_RHO,
        primal_dual_mu=PRIMAL_DUAL_MU,
        max_dirichlet_iter=MAX_DIRICHLET_ITER,
        max_dirichlet_ls_iter=MAX_DIRICHLET_LS_ITER,
    )
    with open(os.path.join(OUTDIR, f"_stability_model_k{CHOSEN_K}_seed{RANDOM_STATE_B}.pkl"), "wb") as f:
        pickle.dump(model_b, f)

    # ---- compare topic signatures ----------------------------------------
    order, corrs = match_topics(model_a.components_, model_b.components_)
    print("\n=== topic signature correlation (matched) ===", flush=True)
    for i, (j, r) in enumerate(zip(order, corrs)):
        print(f"  A topic {i}  <->  B topic {j}   r = {r:.3f}", flush=True)
    print(f"  mean r = {corrs.mean():.3f}   min r = {corrs.min():.3f}", flush=True)

    # ---- compare per-cell labels -----------------------------------------
    if RUN_INFERENCE:
        with open(os.path.join(OUTDIR, f"_weights_k{CHOSEN_K}.pkl"), "rb") as f:
            weights_a = pickle.load(f)
        inferred_b = spatial_lda.model.infer(
            model_b.components_, features_df, diff_matrices,
            difference_penalty=DIFFERENCE_PENALTY,
            n_parallel_processes=N_PARALLEL_PROCESSES,
        )
        weights_b = getattr(inferred_b, "topic_weights", inferred_b)
        with open(os.path.join(OUTDIR, f"_stability_weights_k{CHOSEN_K}_seed{RANDOM_STATE_B}.pkl"), "wb") as f:
            pickle.dump(weights_b, f)

        labels_a = weights_a.values.argmax(1)
        labels_b = weights_b.values.argmax(1)
        print(f"\nadjusted Rand index (A vs B): {adjusted_rand_score(labels_a, labels_b):.3f}",
              flush=True)

        # ---- final CN assignment -> cell_topics.csv ---------------------------
        final = pd.DataFrame({"sample_id": [ix[0] for ix in weights_b.index],
                              "feat_pos": [ix[1] for ix in weights_b.index],
                              f"CN_k{CHOSEN_K}_final": labels_b})
        cells = pd.read_csv(CELL_CSV).drop(columns=[f"CN_k{CHOSEN_K}_final"], errors="ignore")
        cells = cells.merge(final, on=["sample_id", "feat_pos"], how="left")
        cells.to_csv(CELL_CSV + ".tmp", index=False); os.replace(CELL_CSV + ".tmp", CELL_CSV)
        print(f"wrote CN_k{CHOSEN_K}_final -> {CELL_CSV}", flush=True)


if __name__ == "__main__":
    main()
