"""Place your downloaded public ISL dataset inside this folder.

Example structures:
1. Static image dataset:
   data/raw/kaggle_isl/
     A/  (image files)
     B/  (image files)
     ...
     1/  (image files)
     ...

2. Mendeley Multimodal ISL (RGB folder ONLY, English A-Z and 0-9):
   data/raw/mendeley_isl_rgb/
     A/
     B/
     ...
     0/
     ...

3. Video dataset (e.g. INCLUDE subset):
   data/raw/include_subset/
     Hello/  (mp4/mov files)
     Thank_You/
     ...

Optional signer/session metadata (for signer-independent evaluation):
   data/raw/<dataset_name>/metadata.csv
   Columns: filepath,signer_id,session_id,label

See DATASET_GUIDE.md for verified download links and exact Windows 11 steps.
"""
