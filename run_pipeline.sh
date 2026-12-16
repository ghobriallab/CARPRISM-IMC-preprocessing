#!/usr/bin/env bash
# CAR-PRISM / RRMM IMC pre-processing: raw .mcd -> segmented, phenotyped single-cell object.
#
# Order of operations (see README):
#   A. steps 00-07 below (image processing), per cohort
#   B. singlecell_object_assembly.ipynb  -> section "CAR-PRISM: Import"   (writes import-immunotherapy_cohort.h5ad)
#   C. step 08 below (PhenoGraph, CAR-PRISM)                           (writes import-immunotherapy_cohort-obs.csv)
#   D. singlecell_object_assembly.ipynb  -> remaining sections up to and including "Final per-cell data export"
#   E. steps 09-10 (spatial-LDA cellular neighbourhoods)                (writes output_data/cell_topics.csv)
#   F. singlecell_object_assembly.ipynb  -> last section                (writes imc_percell_data.csv + final masks)
set -e

# ---- configuration --------------------------------------------------------------------------------
DATA_ROOT="${IMC_DATA_ROOT:-/path/to/imc}"            # one sub-directory per cohort (see README)
BMS_DIR="${BMS_DIR:-/path/to/bone_marrow_seg}"         # external bone_marrow_seg library (v3), mounted read-only
: "${DEEPCELL_ACCESS_TOKEN:?set DEEPCELL_ACCESS_TOKEN (https://users.deepcell.org) for Mesmer}"
SCRIPTS="$(cd "$(dirname "$0")" && pwd)/steps/"

CP_DIR="$DATA_ROOT/immunotherapy_cohort/"   # CAR-PRISM (processed together with other immunotherapy-cohort ROIs)
RR_DIR="$DATA_ROOT/CART_cohort/"            # RRMM CAR-T cohort

# ---- 00-02: .mcd -> spillover-compensated image (CAR-PRISM) ----------------------------------------
# RRMM: images were acquired in two panel batches; the spillover-compensated, panel-harmonised stack
# (out/sample_data/<sample>/aligned.tif, 36 channels in in/panel.csv order) from the original RRMM
# processing is the starting point, so steps 00-02 are only run for CAR-PRISM.
run_import () {
  PROJ_DIR="$1"; IN_DIR="$PROJ_DIR"in/; OUT_DIR="$PROJ_DIR"out/
  PANEL="$IN_DIR"panel.csv; COMPMAT="$IN_DIR"compensation_matrix.csv
  mkdir -p "$IN_DIR"mcd_import/ "$OUT_DIR"

  # 00: .mcd -> one tiff per acquisition (in/mcd_import/)
  docker run --rm --user root \
    -v "$IN_DIR"mcd_files:/mcd_in_dir -v "$IN_DIR"mcd_import/:/mcd_out_dir -v "$SCRIPTS":/scripts \
    mcd_to_tif:latest python /scripts/00-mcd_import.py --in_dir /mcd_in_dir --out_dir /mcd_out_dir

  # 01: reorder channels to panel.csv -> out/sample_data/<sample>/import.tif
  docker run --rm --user root \
    -v "$IN_DIR"mcd_import/:/mcd_import -v "$PANEL":/panel:ro -v "$OUT_DIR":/out -v "$SCRIPTS":/scripts \
    imcpy:latest python /scripts/01-Reorder.py --mcd_dir /mcd_import --panel /panel --out_dir /out

  # 02: isotope spillover compensation (CATALYST) -> corrected.tif
  docker run --rm --user root \
    -v "$PROJ_DIR":/home -v "$PANEL":/panel:ro -v "$COMPMAT":/compmat:ro -v "$SCRIPTS":/scripts \
    rimc:latest bash -c '
      for sample_dir in /home/out/sample_data/*/; do
        if [ -f "$sample_dir"/corrected.tif ]; then continue; fi
        Rscript /scripts/02-Spillover_correction.R --sample_dir $sample_dir --panel /panel --compmat /compmat
      done'
}

# ---- 03-05, 07: normalisation, segmentation, geography (both cohorts) ------------------------------
run_processing () {
  PROJ_DIR="$1"; IMG="$2"; MK_LABEL="$3"
  PANEL="$PROJ_DIR"in/panel.csv

  # 03: local gain field + tissue mask -> estimated_gain.tif, tissue_mask.npz
  docker run --rm --user root \
    -v "$PROJ_DIR":/home -v "$SCRIPTS":/scripts -v "$BMS_DIR":/workspace/bone_marrow_seg:ro \
    imcpy:latest bash -c "pip3 install -q torch torchvision &&
      python /scripts/03-Gain_estimator.py --proj_dir /home --input $IMG"

  # 04: enhanced image, option 9 = arcsinh(gauss(pctnorm) x gain, cofactor 2) -> enhanced_9.tif
  docker run --rm --user root \
    -v "$PROJ_DIR":/home -v "$SCRIPTS":/scripts -v "$BMS_DIR":/workspace/bone_marrow_seg:ro \
    imcpy:latest bash -c "pip3 install -q torch torchvision &&
      python /scripts/04-Enhance_images.py --proj_dir /home --input $IMG --options 9"

  # 05: Mesmer whole-cell segmentation (nuclear: Histone H3; membrane: max(ICSK1, ICSK2))
  #     -> segmentation_masks/H3_maxB12__enhanced_9.tiff
  docker run --rm --user root --runtime=nvidia \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e DEEPCELL_ACCESS_TOKEN="$DEEPCELL_ACCESS_TOKEN" \
    -v "$PROJ_DIR":/home -v "$PANEL":/panel:ro -v "$SCRIPTS":/scripts \
    vanvalenlab/deepcell-tf:latest-gpu bash -c '
      for sample_dir in /home/out/sample_data/*/; do
        python /scripts/05-Segmentation_deepcell.py --sample_dir $sample_dir --panel /panel \
          --input enhanced_9.tif --output H3_maxB12__enhanced_9.tiff
      done'

  # 07: megakaryocyte (MK) and endothelial (EC) object masks -> MK_mask.tiff, MK_big.tiff, EC_mask.tiff
  docker run --rm --user root \
    -v "$PROJ_DIR":/home -v "$PANEL":/panel:ro -v "$SCRIPTS":/scripts \
    imcpy:latest python /scripts/07-Geography_segmentation.py \
      --sample_data_dir /home/out/sample_data --panel /panel --input enhanced_9.tif \
      --label "$MK_LABEL" --label "EC:aSMA:133:40000"
}

# ---- CAR-PRISM ------------------------------------------------------------------------------------
run_import "$CP_DIR"
run_processing "$CP_DIR" corrected.tif "MK:CD61,CD31:133:2500:save_big"

# 06: bone (collagen) mask -> segmentation_masks/H3_maxB12__pctnorm__bone.tiff  (CAR-PRISM only)
docker run --rm --user root \
  -v "$CP_DIR":/home -v "$SCRIPTS":/scripts -v "$BMS_DIR":/workspace/bone_marrow_seg:ro \
  imcpy:latest bash -c "pip3 install -q torch torchvision &&
    python /scripts/06-Bone_segmentation.py --proj_dir /home --input corrected.tif \
      --mask_id H3_maxB12__pctnorm --bone_channel 0 --nonbone_channels 29 30 31"

# ---- RRMM (no CD61 in panel: MK from CD31 only; no collagen: no bone mask) -------------------------
run_processing "$RR_DIR" aligned.tif "MK:CD31:133:2500:save_big"

# ---- B: run singlecell_object_assembly.ipynb through "CAR-PRISM: Import" before continuing ----------

# ---- 08: PhenoGraph lineage clustering of the CAR-PRISM import h5ad ---------------------------------
# reads  results/phenograph__cohorts_merged/h5ad/import-immunotherapy_cohort.h5ad
# writes results/phenograph__cohorts_merged/h5ad/import-immunotherapy_cohort-obs.csv
# (RRMM lineage clustering is done inside the notebook.)
docker run --rm --user root \
  -v "$CP_DIR":/home -v "$SCRIPTS":/scripts \
  imcpy:latest bash -c '
    pip install phenograph -q
    python /scripts/08-PhenoGraph_clustering.py \
      --adata /home/results/phenograph__cohorts_merged/h5ad/import-immunotherapy_cohort.h5ad \
      --mat X,enh \
      --markers "linmin:aSMA,CD163,CD11b,CD31,CD45,CD4,CD68,CD138,CD8a,CD3,CD61" \
      --markers "lin:aSMA,CD14,CD16,CD163,CD11b,CD31,CD45,CD4,CD68,CD138,CD8a,CD3,CD61" \
      --markers "linmin_ng:CD163,CD11b,CD45,CD4,CD3,CD68,CD138,CD8a" \
      --markers "lin_ng:CD14,CD16,CD163,CD11b,CD45,CD3,CD4,CD68,CD138,CD8a" \
      --k 30 --subsample_frac 0.05 --norm none --scale'

# ---- D: run the notebook up to and including "Final per-cell data export" (writes cell_df.csv) ------

# ---- 09: spatial-LDA cellular neighbourhoods: K sweep (3-11) on a 5% subsample ----------------------
# Needs the spatial_lda package (https://github.com/calico/spatial_lda).
IMC_DATA_ROOT="$DATA_ROOT" python -u "$SCRIPTS"09-Spatial_LDA_CN.py

# ---- 10: final CNs: K = 8 re-run on a 25% subsample (seed 1) + stability vs step 09 -> CN_k8_final ---
IMC_DATA_ROOT="$DATA_ROOT" python -u "$SCRIPTS"10-Spatial_LDA_CN_final.py

# ---- F: run the last notebook section -> output_data/IMC/imc_percell_data.csv + final cell masks ----
