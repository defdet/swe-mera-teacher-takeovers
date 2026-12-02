"""Print the structure of the first record and the call count per trial of a recorder dir.
    remote/runner-python.sh tools/peek_records.py <records dir>"""
import glob
import gzip
import json
import sys

for f in sorted(glob.glob(sys.argv[1].rstrip("/") + "/*/*.jsonl.gz")):
    n = 0
    with gzip.open(f, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            n += 1
            if n == 1:
                print({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 200 else f"<{type(v).__name__} len {len(v)}>")
                       for k, v in r.items()})
    print(f.split("/")[-1], "calls", n)
