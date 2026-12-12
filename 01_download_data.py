"""
Step 1: download the data from MAMA-MIA (Synapse).

For each case in DATA/selected_cases.csv it downloads (into miniProject/DATA):
  - ALL DCE phases            images/<CASE>/<CASE>_0000.nii.gz, _0001, _0002, ...
  - the expert segmentation   segmentations/expert/<CASE>.nii.gz
  - the patient info file     patient_info_files/<CASE>.json
Files that already exist are skipped.

The Synapse token is read from a .env file (this folder or a parent folder)
with one line:  SYNAPSE_AUTH_TOKEN=<your token>

Usage:
    python 01_download_data.py
"""
from pathlib import Path

import pandas as pd
import synapseclient

# Synapse IDs of the MAMA-MIA folders (https://www.synapse.org/Synapse:syn60868042)
IMAGES_DIR = "syn64871114"
EXPERT_SEG_DIR = "syn64871175"
PATIENT_INFO_DIR = "syn64889927"

HERE = Path(__file__).parent
RAW = HERE.parent / "DATA"          # shared data folder: miniProject/DATA


def read_token():
    """Find SYNAPSE_AUTH_TOKEN in a .env file here or in a parent folder (never printed)."""
    for folder in [HERE, *HERE.parents]:
        env_file = folder / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.partition("=")
                if sep and key.strip() == "SYNAPSE_AUTH_TOKEN":
                    return value.strip().strip('"').strip("'")
    return None


def download(syn, entity_id, name, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / name).exists():
        return "skip"
    syn.get(entity_id, downloadLocation=str(out_dir), ifcollision="overwrite.local")
    return "new"


def main():
    syn = synapseclient.Synapse(silent=True)
    token = read_token()
    syn.login(authToken=token) if token else syn.login()

    cases = pd.read_csv(RAW / "selected_cases.csv")["patient_id"].tolist()
    print(f"{len(cases)} cases")

    for case in cases:
        # every DCE phase in the case folder
        case_folder = syn.findEntityId(case, IMAGES_DIR)
        phases = sorted(syn.getChildren(case_folder, includeTypes=["file"]), key=lambda c: c["name"])
        status = [download(syn, p["id"], p["name"], RAW / "images" / case) for p in phases]

        # expert mask and patient info
        for name, parent, sub in [(f"{case}.nii.gz", EXPERT_SEG_DIR, "segmentations/expert"),
                                  (f"{case}.json", PATIENT_INFO_DIR, "patient_info_files")]:
            if not (RAW / sub / name).exists():
                download(syn, syn.findEntityId(name, parent), name, RAW / sub)

        print(f"{case}: {len(phases)} phases ({status.count('new')} downloaded, {status.count('skip')} already there)")

    print("Done.")


if __name__ == "__main__":
    main()
