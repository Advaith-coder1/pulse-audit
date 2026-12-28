"""Unpack the dataset (d.parquet, downloaded from Hugging Face) into img/ and gt.json."""

import io, json, os
import pyarrow.parquet as pq
from PIL import Image

os.makedirs("img", exist_ok=True)
gt = {}
for r in pq.read_table("d.parquet").to_pylist():
    Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(f"img/{r['sample_id']}.png")
    gt[r["sample_id"]] = json.loads(r["ground_truth"])
json.dump(gt, open("gt.json", "w"))
