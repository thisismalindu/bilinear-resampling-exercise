# Bilinear interpolation exercise

This repository contains a from-scratch NumPy implementation of nearest-neighbour
and bilinear RGB image resampling. `src/resample.py` performs the interpolation;
`src/evaluate.py` reduces an image then reconstructs it with both methods, writing
outputs and full-reference metrics.

## Run

```powershell
python src/evaluate.py path/to/image.png --output-dir results
```

The downsampled image is shared by both reconstruction methods, so MAE, RMSE, and
PSNR can be compared fairly against the original reference image.

## Verify

```powershell
python -m unittest discover -s tests -v
```
