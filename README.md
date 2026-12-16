# CARPRISM-IMC-preprocessing

Imaging mass cytometry (IMC) pre-processing for the CAR-PRISM and RRMM CAR-T bone-marrow cohorts: raw `.mcd` acquisitions → spillover-compensated, normalised images → whole-cell segmentation → lineage/phenotype labels, tissue geography and cellular neighbourhoods → a single-cell table (`imc_percell_data.csv`) with matching cell masks.

Downstream statistical analysis and figure code are not included here.

## Repository contents

| Path | Purpose |
|---|---|
| `run_pipeline.sh` | Docker commands for every scripted step, in run order, for both cohorts. It also marks where the notebook is run. |
| `steps/` | One script per processing step, numbered in run order (see below). |
| `singlecell_object_assembly.ipynb` | Builds the per-cohort AnnData objects. It does QC, lineage and phenotype assignment and geography, merges both cohorts and exports `imc_percell_data.csv` and the final cell masks. |
| `study_samples.example.csv` | Format of the de-identified study sample table. |

## Inputs

Set `IMC_DATA_ROOT` to a directory with one folder per cohort:

```
$IMC_DATA_ROOT/
├── study_samples.csv                  # study ROIs: sample_id, cohort (CARPRISM|RRMM), patient_id, timepoint, product
├── immunotherapy_cohort/              # CAR-PRISM
│   ├── in/
│   │   ├── mcd_files/*.mcd            # raw acquisitions
│   │   ├── panel.csv                  # channel, ind, element, atomicmass, name, type  (ind = channel order)
│   │   ├── compensation_matrix.csv    # isotope spillover matrix (%), rows/cols by atomic mass
│   │   ├── sample_id__expType.csv     # sample_id, expType ('IMC_only' ROIs are imported)
│   │   └── sample_id__run_batch.csv   # sample_id, run_batch
│   └── results/
│       ├── manual_gating/<sample_id>/*.json        # manual region gates (see "Manual gates")
│       └── phenograph__cohorts_merged/             # merged results directory (both cohorts are written here)
│           ├── RRMM_CART_cohort-obs_update3.csv    # RRMM ROI list (sample_id column) from the original RRMM study
│           └── geog_consolidated/RR_CART-extra_ec_gating/<sample_id>.json   # extra RRMM EC gates
└── CART_cohort/                       # RRMM
    ├── in/
    │   ├── panel.csv                  # name, index  (index = channel order of aligned.tif)
    │   ├── sample_metadata.csv        # sample_id, batch
    │   ├── sample_id-particleQC.csv   # sample_id, marker, filter (yen|otsu), dilation: per-ROI particle artefact removal
    │   ├── sample_gating/<sample_id>/ # ROIs with a gating folder are analysed
    │   └── manual_gates/<sample_id>/*.json
    └── out/sample_data/<sample_id>/aligned.tif    # spillover-compensated, panel-harmonised stack (see below)
```

**Panels.** CAR-PRISM uses 32 channels and RRMM uses 36. Both include Histone H3 and the ICSK1/ICSK2 membrane stains. Only CAR-PRISM has CD61 and collagen.

**RRMM starting point.** The RRMM ROIs were acquired in two panel batches. The spillover-compensated stack harmonised to the 36-channel panel (`aligned.tif`) from the original RRMM processing is the input. Steps 00–02 are therefore run for CAR-PRISM only, and `aligned.tif` takes the place of `corrected.tif` for RRMM.

**Manual gates.** These are polygon/rectangle JSONs (`{"shapes": [...]}`) drawn on each ROI. They define QC regions (`qc`, `dim`, `pan_pos`), artefact spots (`spot-CD138`, `spot-CCR7`), corrections to the EC/MK/bone masks (`ec_like`/`ec_true`, `mk_like`/`mk_true`, `bone_like`) and, for RRMM, the analysable tissue area (`canvas_shapes` → `good`).

## External dependencies

- Docker images: `mcd_to_tif` (readimc), `imcpy` (Python: numpy, scikit-image, tifffile, scanpy/anndata, torch), `rimc` (R: cytomapper, CATALYST, ijtiff), `vanvalenlab/deepcell-tf:latest-gpu` (Mesmer).
- **bone_marrow_seg (v3)** (Getz lab): local gain estimation, tissue masks and bone segmentation in steps 03, 04 and 06. It is not distributed here and is available from the authors on request. Mount it with `BMS_DIR`. Parameters used: `ImcLocalGainEstimatorParams(roi_size=256, target_variable="fg", gain_scale_mode="target", target_level=10)`.
- **DeepCell access token** for the Mesmer weights (`DEEPCELL_ACCESS_TOKEN`, https://users.deepcell.org).
- `phenograph` (step 08 and the notebook) and `spatial_lda` (https://github.com/calico/spatial_lda, step 09).

## Steps

Run in the order listed. `run_pipeline.sh` gives the exact commands.

| Step | Script | What it does | Output (per ROI unless stated) |
|---|---|---|---|
| 00 | `00-mcd_import.py` | Reads each `.mcd` with readimc and writes every acquisition as a tiff, plus acquisition metadata. | `in/mcd_import/` |
| 01 | `01-Reorder.py` | Orders channels to match `panel.csv` and creates one folder per ROI. | `out/sample_data/<id>/import.tif` |
| 02 | `02-Spillover_correction.R` | Isotope spillover compensation (`compImage`) using the compensation matrix. | `corrected.tif` |
| 03 | `03-Gain_estimator.py` | Estimates a smooth local gain field (bone_marrow_seg) and a tissue mask. | `estimated_gain.tif`, `tissue_mask.npz` |
| 04 | `04-Enhance_images.py` | Normalised image used for segmentation and display. Option 9 = arcsinh(gaussian(percentile-norm) × gain, cofactor 2). | `enhanced_9.tif` |
| 05 | `05-Segmentation_deepcell.py` | Mesmer whole-cell segmentation (nuclear: Histone H3; membrane: max(ICSK1, ICSK2); `image_mpp = 2000/1414`). | `segmentation_masks/H3_maxB12__enhanced_9.tiff` |
| 06 | `06-Bone_segmentation.py` | Bone mask: collagen contrasted against non-bone channels (CAR-PRISM only). | `segmentation_masks/H3_maxB12__pctnorm__bone.tiff` |
| 07 | `07-Geography_segmentation.py` | Megakaryocyte (CD61/CD31; RRMM: CD31) and endothelial (aSMA) object masks, made by Otsu thresholding of smoothed channels with size filters. | `MK_mask.tiff`, `MK_big.tiff`, `EC_mask.tiff` |
| 08 | `08-PhenoGraph_clustering.py` | PhenoGraph (k = 30, 5% subsample, nearest-neighbour label transfer) on lineage marker sets (CAR-PRISM). | `h5ad/import-immunotherapy_cohort-obs.csv` |
| nb | `singlecell_object_assembly.ipynb` | See the next section. | h5ads, `merged_cohort-ph_labels_full.csv`, `cell_df.csv` |
| 09 | `09-Spatial_LDA_CN.py` | Cellular neighbourhoods by spatial LDA. Per-cell counts of 8 cell types within a 100 px radius, a K sweep (3–11), training on a 5% stratified subsample and inference on all cells (model selection: K = 8). | `output_data/cell_topics.csv` (`CN_k3`…`CN_k9`) |
| 10 | `10-Spatial_LDA_CN_final.py` | Final CNs: K = 8 retrained on a larger subsample (25%, seed 1) and inferred on all cells. Reports topic-signature correlation and adjusted Rand index against step 09. `cn_id = CN_k8_final + 1`. | `cell_topics.csv` (`CN_k8_final`) |
| nb | `singlecell_object_assembly.ipynb` (last section) | Single-cell export. | `output_data/IMC/imc_percell_data.csv`, final cell masks |

### `singlecell_object_assembly.ipynb`

1. **CAR-PRISM: Import.** For each ROI, per-cell expression is computed as the median of `corrected.tif` after percentile normalisation, gaussian smoothing and foreground subtraction, multiplied by the mean local gain, then arcsinh-transformed. This is the h5ad `.X`. The notebook also records centroids, size and perimeter, attaches the geography masks (bone, EC, MK; manual gate corrections), the fraction of each cell inside each mask, distances to each mask, and manual QC/artefact gate membership.
2. **CAR-PRISM: Lineage phenotyping.** PhenoGraph clusters (step 08) are mapped to lineages (PC, CD4, CD8, Mye, Mac, other). It then applies MK size filtering, merges MK fragments into one cell (new shared `cell_id`, with the mask updated), relabels "MK" cells inside vessel lumen as EC, and does targeted re-clustering of the "other" cells. Geography overrides lineage: bone if over 25% of the cell is in the bone mask, EC if over 25% is in the EC mask, MK if over 80% is in the MK mask. Last come cell QC (size, manual QC gates, pan-positive clusters, low local H3) and per-ROI artefact handling.
3. **RRMM: Import / Lineage phenotyping.** The same steps on `aligned.tif`. RRMM lineage clustering is done in the notebook (PhenoGraph/Leiden). Particle-artefact masks are derived per ROI from `sample_id-particleQC.csv`.
4. **Unified: Granular subsets.** Functional marker positivity uses per-cohort thresholds on `.X`. Subsets are then assigned:
   - **CD4/CD8 T cells:** Tn/Tcm/Tem/Temra from CD45RO/CD27. CCR6⁺ → Th17 (CD4). CD127⁻FoxP3⁺ (RRMM) or CD25⁺ (CAR-PRISM) → Treg (CD4). PD-1⁺ → Tex.
   - **Myeloid:** MacM1/MacM2 (CD163). cDC (HLA-DR⁺CD11c⁺CD14⁻). Mono14 (CD14⁺CD16⁻). Mono16 (CD16⁺).

   This writes `merged_cohort-ph_labels_full.csv`.
5. **Final per-cell data export.** Keeps the study ROIs (`study_samples.csv`) and cells with `is_cell`, size > 10 and label ≠ qc/bone. Writes `cell_df.csv`.
6. **Single-cell object.** After step 10, writes `imc_percell_data.csv` and the final cell masks (`<cohort>/Masks/<sample_id>.ome.tiff`; mask label = `cell_id`).

Some intermediate results are read back from checkpoint CSVs written by commented-out cells: the CAR-PRISM `pg2-linmin_ng_X`, `other_recluster` and `sample_recluster` files and the RRMM `other_recluster` file. The RRMM clustering checkpoint `cluster1-CART_cohort-obs.csv` is read back as `cluster1-CART_cohort-obs-V1.csv`. Generate or copy these before running the sections that read them. Run order matters where `run_phenograph` is redefined.

## Output: `imc_percell_data.csv`

One row per cell.

| Column | Description |
|---|---|
| `sample_id` | ROI (`<patient_id>_<timepoint>_ROI<n>`) |
| `cell_id` | Cell label in the matching mask |
| `cohort` | `CARPRISM` or `RRMM` |
| `patient_id` | De-identified patient ID |
| `product` | CAR-T product (`cil` = cilta-cel, `ide` = ide-cel) |
| `x`, `y` | Centroid in image pixels (origin top-left; 1 px = 1 µm) |
| `lineage` | PC, CD4, CD8, Mye, Mac, ec, mk, other |
| `ph` | Granular phenotype (e.g. `CD8_Tem`, `MacM2`, `Mono14`, `cDC`) |
| `cn_id` | Cellular neighbourhood (spatial LDA, K = 8): 1 CN1_Mac, 2 CN2_MyeMac, 3 CN3_Tcell, 4 CN4_Other, 5 CN5_OtherMac, 6 CN6_EC, 7 CN7_Mye, 8 CN8_PC |
| `HLADR_pos`, `Ki67_pos`, `pSTAT1_pos`, `PDL1_pos` | Marker positivity (per-cohort thresholds on `.X`) |
| `CD45` … `ICSK2` | Per-cell expression (h5ad `.X`). Markers absent from a cohort's panel are `NA` (CD61 and collagen in RRMM). |
