"""Upload the dataset built by build_dataset.py to Hugging Face and Kaggle.

    python3 dataset/build_dataset.py
    python3 dataset/upload.py --hf          # needs `hf auth login` once
    python3 dataset/upload.py --kaggle      # needs the Kaggle CLI (pip install kaggle) and ~/.kaggle/kaggle.json
"""
import argparse
import shutil
import subprocess
from pathlib import Path

DIR = Path(__file__).resolve().parent / "hydro-shift-forecast-skill"
HF_REPO = "MHkhan50/hydro-shift-forecast-skill"


def hf():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(HF_REPO, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(DIR), repo_id=HF_REPO, repo_type="dataset",
                      ignore_patterns=["dataset-metadata.json"],
                      commit_message="Per-site forecast skill for CAMELS and USGS (hydro-shift-audit v0.3.0)")
    print("done: https://huggingface.co/datasets/" + HF_REPO)


def kaggle():
    if not shutil.which("kaggle"):
        raise SystemExit("Kaggle CLI not found: pip3 install --user kaggle, and put kaggle.json in ~/.kaggle/")
    r = subprocess.run(["kaggle", "datasets", "create", "-p", str(DIR), "--dir-mode", "zip"])
    if r.returncode != 0:   # already exists: add a new version instead
        subprocess.run(["kaggle", "datasets", "version", "-p", str(DIR), "--dir-mode", "zip",
                        "-m", "Updated from hydro-shift-audit"], check=True)
    print("done: https://www.kaggle.com/datasets/muzammalhussain11/hydro-shift-forecast-skill")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--kaggle", action="store_true")
    a = ap.parse_args()
    if not DIR.exists():
        raise SystemExit("run python3 dataset/build_dataset.py first")
    if a.hf:
        hf()
    if a.kaggle:
        kaggle()
