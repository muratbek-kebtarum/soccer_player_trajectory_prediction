"""Copy reviewed pooled metrics from a full run into the public dataset."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from public_metrics import FULL, METHODS, load_public_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    summary = json.loads(parser.parse_args().summary.read_text(encoding="utf-8"))
    path = Path(__file__).with_name("results.json")
    data = load_public_metrics(path)
    pooled = summary["pooled_2s"]
    data["full_runs"] = [
        {"method": method, **{
            metric: pooled[f"{method}/all"][metric]["mean"]
            for metric in FULL if metric != "method"
        }}
        for method in METHODS
    ]
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.flush()
        load_public_metrics(Path(file.name))
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
