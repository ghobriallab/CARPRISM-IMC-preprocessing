import argparse
import os
from pathlib import Path
import pandas as pd
import tifffile
from readimc import MCDFile

parser = argparse.ArgumentParser()
parser.add_argument("--in_dir", type=str, required=True, help="Directory containing .mcd files")
parser.add_argument("--out_dir", type=str, required=True, help="Output directory for processed data")
args = parser.parse_args()

in_dir = Path(args.in_dir)
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# Process each MCD file
mcd_files = sorted([f for f in in_dir.glob("*.mcd")])

for mcd_path in mcd_files:
    mcd_id = mcd_path.stem
    mcd_out_dir = out_dir / mcd_id
    mcd_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing {mcd_id}...")

    acq_metadata_rows = []

    with MCDFile(str(mcd_path)) as f:
        # Iterate through all slides
        for slide_idx, slide in enumerate(f.slides):
            # AcSession: session folder name embedded in the slide's instrument Filename
            # e.g. "C:/.../<session_folder>/<slide>/<slide>.mcd" -> "<session_folder>"
            slide_filename = slide.metadata.get("Filename", "")
            parts = slide_filename.replace("\\", "/").rstrip("/").split("/")
            ac_session = parts[-3] if len(parts) >= 3 else ""

            # Iterate through all acquisitions in the slide
            for acq_idx, acquisition in enumerate(slide.acquisitions):
                acq_dir = mcd_out_dir / acquisition.description
                acq_dir.mkdir(parents=True, exist_ok=True)

                print(f"  Slide {slide_idx}, Acq {acq_idx}: {acquisition.description}")

                # Read acquisition image
                img = f.read_acquisition(acquisition)  # shape: (c, y, x), dtype: float32

                # Save image as TIFF
                tifffile.imwrite(
                    str(acq_dir / "import.tiff"),
                    img,
                    compression='lzw'
                )

                # Save channel metadata CSV
                channel_df = pd.DataFrame({
                    'channel_names': acquisition.channel_names,
                    'channel_labels': acquisition.channel_labels
                })
                channel_df.to_csv(acq_dir / "channels.csv", index=False)

                # Collect acquisition metadata row
                row = {"AcSession": ac_session, "mcd_id": mcd_id, "slide_idx": slide_idx}
                row.update(acquisition.metadata)
                row["width_px"] = acquisition.width_px
                row["height_px"] = acquisition.height_px
                row["pixel_size_x_um"] = acquisition.pixel_size_x_um
                row["pixel_size_y_um"] = acquisition.pixel_size_y_um
                row["num_channels"] = acquisition.num_channels
                acq_metadata_rows.append(row)

    pd.DataFrame(acq_metadata_rows).to_csv(mcd_out_dir / "acquisition_metadata.csv", index=False)

print("\nDone.")