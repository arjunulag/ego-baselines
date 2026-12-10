"""Download the EgoHome gold annotations (one 20 MB JSONL file, no video) into data/.

    python scripts/fetch_data.py
"""

import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/PerceptronAI/EgoHome/resolve/main/data/test/metadata.jsonl"
out = Path(__file__).resolve().parents[1] / "data" / "metadata.jsonl"
out.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve(URL, out)
print("saved", out, out.stat().st_size, "bytes")
