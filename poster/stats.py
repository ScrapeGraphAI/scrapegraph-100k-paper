# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow", "huggingface_hub"]
# ///
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

OUT = Path(__file__).parent / "data"
COLS = ["schema_depth", "schema_keys", "schema_complexity_score", "response_is_valid"]

# [Agent] Read only the four columns the poster plots, straight from the tagged parquet on the Hub. The file is ~800 MB because of the page content column, and parquet lets us skip it entirely. Background read-ahead threads are off because they outlive the Hub file handle and abort the process at exit.
fs = HfFileSystem()
with fs.open("datasets/scrapegraphai/scrapegraphai-100k@v1.0/data/train.parquet") as f:
    t = pq.read_table(f, columns=COLS, pre_buffer=False, use_threads=False)

valid = t["response_is_valid"].to_pylist()
print(f"rows={t.num_rows} valid_rate={sum(valid) / len(valid):.4f}")


def write(name, labels, column, edges=None):
    values = t[column].to_pylist()
    rows = []
    for i, label in enumerate(labels):
        if edges is None:
            hit = [v for x, v in zip(values, valid) if x == label]
        else:
            # [Agent] Same right-closed bins as pd.cut in scripts/graphs.py, so the poster matches the paper figure.
            lo, hi = edges[i], edges[i + 1]
            hit = [v for x, v in zip(values, valid) if lo < x <= hi]
        rows.append(f"{label} {sum(hit) / len(hit):.4f} {len(hit)}")
    (OUT / f"{name}.dat").write_text("bin rate n\n" + "\n".join(rows) + "\n")
    print(name, *rows, sep="\n  ")


OUT.mkdir(exist_ok=True)
write("validity_depth", list(range(2, 10)), "schema_depth")
inf = float("inf")
write("validity_keys", ["1-10", "11-20", "21-30", "31-50", "51-100", "101-200", "200+"],
      "schema_keys", [0, 10, 20, 30, 50, 100, 200, inf])
