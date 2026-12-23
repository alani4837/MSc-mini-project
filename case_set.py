"""
Which cases a script works on.

    python 04_segment.py          the 25 cases used to choose the settings (selected_cases.csv)
    python 04_segment.py test     the test cases (test_cases.csv)

The results of the test cases go to results/test/ and their tables in DATA end in _test,
so they never replace the results of the 25 cases.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE.parent / "DATA"
TEST = "test" in sys.argv[1:]
CASES_CSV = DATA / ("test_cases.csv" if TEST else "selected_cases.csv")
RESULTS = HERE / "results" / "test" if TEST else HERE / "results"
SUFFIX = "_test" if TEST else ""
