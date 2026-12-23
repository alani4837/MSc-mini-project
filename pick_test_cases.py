"""
Pick the cases of the test set.

PER_COLLECTION random cases from each MAMA-MIA collection (DUKE, ISPY1, ISPY2, NACT),
without the 25 cases of DATA/selected_cases.csv, which were used to choose the settings.
The random seed is fixed, so the same cases come out every time.

Output: DATA/test_cases.csv (never overwritten: the test set must not change after the results)

Usage:
    python pick_test_cases.py
"""
from pathlib import Path

import pandas as pd

PER_COLLECTION = 25
SEED = 42
DATA = Path(__file__).parent.parent / "DATA"


def main():
    out = DATA / "test_cases.csv"
    if out.exists():
        print(f"{out.name} already exists, nothing changed.")
        return
    info = pd.read_excel(DATA / "clinical_and_imaging_info.xlsx", sheet_name="dataset_info")
    used = pd.read_csv(DATA / "selected_cases.csv")["patient_id"]
    pool = info[~info.patient_id.isin(used)].sort_values("patient_id")
    collection = pool.patient_id.str.split("_").str[0]
    picked = pool.groupby(collection)["patient_id"].sample(PER_COLLECTION, random_state=SEED)
    picked.sort_values().to_csv(out, index=False)
    print(f"{len(picked)} test cases saved in {out.name}")


if __name__ == "__main__":
    main()
