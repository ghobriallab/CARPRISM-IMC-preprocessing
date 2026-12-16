import argparse
import os
import numpy as np
import pandas as pd
import tifffile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--mcd_dir", type=str, required=True, help="Directory containing MCD imports (from mcd_import.py)")
parser.add_argument("--panel", type=str, required=True, help="Panel CSV with channel definitions")
parser.add_argument("--out_dir", type=str, required=True, help="Output directory for reordered imports")
args = parser.parse_args()

mcd_dir = Path(args.mcd_dir)
panel_path = Path(args.panel)
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# Create sample_preview and sample_data subdirectories
sample_preview_dir = out_dir / "preview_data"
sample_data_dir = out_dir / "sample_data"
sample_preview_dir.mkdir(parents=True, exist_ok=True)
sample_data_dir.mkdir(parents=True, exist_ok=True)

# Load panel
panel = pd.read_csv(panel_path)

# Iterate through MCD subdirectories
for mcd_subdir in sorted(mcd_dir.iterdir()):
    if not mcd_subdir.is_dir():
        continue
    
    mcd_id = mcd_subdir.name
    print(f"Processing {mcd_id}/...")

    # Iterate through acquisition subdirectories
    for acq_subdir in sorted(mcd_subdir.iterdir()):
        if not acq_subdir.is_dir():
            continue
        
        acq_id = acq_subdir.name
        is_preview = "Preview" in acq_id
        
        #print(f"Processing {mcd_id}/{acq_id}...")
        
        # Read image and channels
        img_path = acq_subdir / "import.tiff"
        channels_path = acq_subdir / "channels.csv"
        
        if not img_path.exists() or not channels_path.exists():
            print(f"  Warning: Missing import.tiff or channels.csv, skipping")
            continue
        
        img = tifffile.imread(str(img_path))  # shape: (c, y, x)
        channels_df = pd.read_csv(channels_path)
        
        # Map channel names/labels to panel indices
        # Create matching key: element + atomic mass from panel
        channels_df['match_key'] = channels_df['channel_names']
        
        panel_match = panel.copy()
        panel_match['match_key'] = panel_match['element'].astype(str) + panel_match['atomicmass'].astype(str)
        
        merged = channels_df.merge(
            panel_match[['match_key', 'ind']],
            on='match_key',
            how='left'
        )
        
        if merged['ind'].isna().any():
            missing = merged[merged['ind'].isna()]['channel_names'].tolist()
            print(f"  Warning: Could not find panel indices for: {missing}")
        
        # Reorder image based on panel indices
        n_channels = panel.shape[0]
        height, width = img.shape[1], img.shape[2]
        reordered_img = np.zeros((n_channels, height, width), dtype=np.float32)
        
        for orig_idx, row in merged.iterrows():
            if pd.notna(row['ind']):
                panel_idx = int(row['ind'])
                reordered_img[panel_idx, :, :] = img[orig_idx, :, :]
        
        # Create output directory based on preview status
        target_dir = sample_preview_dir if is_preview else sample_data_dir
        sample_out_dir = target_dir / f"{mcd_id}__{acq_id}"
        sample_out_dir.mkdir(parents=True, exist_ok=True)
        
        # Save reordered image
        tifffile.imwrite(
            str(sample_out_dir / "import.tif"),
            reordered_img,
            compression='lzw'
        )
        
        #print(f"  Saved to {sample_out_dir}")

print("\nDone.")