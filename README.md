# DeepTrust — A to Z Starter Project
Explainable Deepfake Detection & Forensic Analysis (research/education starter)

## Important scope
This starter is a reproducible baseline, not a validated forensic product. Model scores are probabilities from a trained classifier and do not prove authenticity. Dataset access, licenses, consent, and storage requirements must be checked before use. Do not redistribute restricted datasets or extracted frames.

## Setup (Windows PowerShell)
1. Install Python 3.11 (recommended).
2. Open PowerShell in this folder:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Verify:
   ```powershell
   python -c "import torch; print('Torch',torch.__version__,'CUDA',torch.cuda.is_available())"
   ```
4. Dataset layout (after obtaining files legally):
   ```text
   data/raw/images/train/real/   (authentic training images)
   data/raw/images/train/fake/  (manipulated training images)
   data/raw/images/val/real/
   data/raw/images/val/fake/
   data/raw/images/test/real/
   data/raw/images/test/fake/
   ```
   You may use a folder dataset of still images to start the baseline. If only videos are available, extract frames first using `python scripts/extract_frames.py --input data/raw/videos --output data/raw/images` (the script writes frames to a class folder only if your input folder is organized as real/fake).
5. Validate dataset:
   ```powershell
   python scripts/check_dataset.py --root data/raw/images
   ```
6. Train baseline:
   ```powershell
   python -m src.train --data data/raw/images --epochs 5 --batch-size 8
   ```
7. Evaluate:
   ```powershell
   python -m src.evaluate --data data/raw/images --checkpoint outputs/models/best.pt
   ```
8. Run app:
   ```powershell
   streamlit run app.py
   ```

## Data sources / access
- FaceForensics++: https://github.com/ondyari/FaceForensics — request access and agree to terms. Research/education use only under its terms.
- Celeb-DF: https://github.com/yuezunli/celeb-deepfakeforensics — request access and follow the dataset terms.
- DFDC: https://ai.meta.com/datasets/dfdc/ — follow provider access terms.
Do not download unofficial re-uploads. Start with a small approved subset. Record dataset version, source, license, counts, and your split manifest. Avoid train/test leakage by splitting at source-video/person level when possible.

## A-to-Z modules
- `src/data.py`: dataset and transforms
- `src/model.py`: ResNet18 transfer learning baseline
- `src/train.py`: train/validation loop, checkpointing
- `src/evaluate.py`: metrics, confusion matrix, ROC curve
- `src/predict.py`: one-image inference
- `src/explain.py`: Grad-CAM heatmap
- `scripts/check_dataset.py`: file counts/validation
- `scripts/extract_frames.py`: video frame extraction
- `app.py`: Streamlit image-analysis interface

## Suggested research plan (do not claim novelty until measured)
1. Baseline ResNet18 transfer-learning results.
2. Cross-dataset evaluation with an independent dataset (if permissions allow).
3. Grad-CAM qualitative analysis and failure cases.
4. Optional frequency-domain feature experiment; compare against baseline using identical splits.
5. Video frame score aggregation and temporal variation analysis.
6. Report limitations, dataset bias, class balance, source-level split, and metrics.

Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix. Use group/source-separated splits; do not make test set part of training or tuning.
