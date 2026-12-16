import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--sample_dir", type=str)
parser.add_argument("--panel", type=str)
parser.add_argument("--input", type=str, default="corrected.tif")
parser.add_argument("--output", type=str, default="H3_maxB12__pctnorm.tiff")
args = parser.parse_args()

sample_dir=args.sample_dir
panel=args.panel
input_file=args.input
output_file=args.output

import os
# Mesmer weights require a DeepCell access token (https://users.deepcell.org):
# pass it into the container, e.g. `docker run -e DEEPCELL_ACCESS_TOKEN=...`
assert os.environ.get('DEEPCELL_ACCESS_TOKEN'), 'set DEEPCELL_ACCESS_TOKEN'

import argparse
import numpy as np
import pandas as pd
import tifffile
import cv2

# Cap GPU memory usage
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_logical_device_configuration(gpus[0],[tf.config.LogicalDeviceConfiguration(memory_limit=6144)])# 6GB limit
        print(f"GPU memory limited to 6GB")
    except RuntimeError as e:
        print(f"GPU config error: {e}")

# Import DeepCell
from deepcell.applications import Mesmer

# Tools
#Hotpixel filter
def pctnorm(img, pct_lo = 1, pct_hi = 99.7):
    from skimage import exposure
    p_low, p_high = np.percentile(img, [pct_lo, pct_hi])
    return exposure.rescale_intensity(img, in_range=(p_low, p_high), out_range=(0, 1))

#Match resolution
#1414pixel^2 = 2mm^2 
#pixel_per_um = 2000/1414 
def run_deepcell_mesmer(img, image_mpp=2000/1414):
    #reshape
    img = np.expand_dims(np.transpose(img, (1, 2, 0)), axis=0)
    X=img.copy()
    #mesmer
    app = Mesmer()
    segmentation_predictions = app.predict(X, image_mpp=image_mpp)
    mask = segmentation_predictions.squeeze()
    return mask
                 
# Get filenames and morphology stains
panel = pd.read_csv(panel)
panel = panel.sort_values('ind' if 'ind' in panel.columns else 'index')
ch_H3 = panel[panel['name'].isin(['HistoneH3','Histone_H3','histone','histoneH3'])].index[0]
ch_ICSK1 = panel[panel['name']=='ICSK1'].index[0]
ch_ICSK2 = panel[panel['name']=='ICSK2'].index[0]

# Get spillover-corrected images
stack = tifffile.imread( f"{sample_dir}/{input_file}" )

# Get morph channels
img = stack[[ch_H3,ch_ICSK2],:,:]
img[1,:,:] = np.max(stack[[ch_ICSK1,ch_ICSK2],:,:],axis=0) #take max ICSK1/2
    
# Normalise
img[0,:,:] = pctnorm(img[0,:,:])
img[1,:,:] = pctnorm(img[1,:,:])
                        
# Segmentation
mask = run_deepcell_mesmer(img)

# Save output as .png (cv2)
if not os.path.exists( f"{sample_dir}/segmentation_masks" ):
    os.makedirs( f"{sample_dir}/segmentation_masks" )
    
tifffile.imwrite(f"{sample_dir}/segmentation_masks/{output_file}", mask, compression='zlib')

# Clean GPU cache?
import tensorflow as tf
tf.keras.backend.clear_session()
