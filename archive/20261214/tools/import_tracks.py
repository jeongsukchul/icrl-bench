"""Copy selected local centerline CSVs to ignored data/tracks; never download implicitly."""

import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/tracks"))
    parser.add_argument("--names", nargs="+", default=["Silverstone", "Spielberg", "Catalunya"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        paths = [args.source / f"{name}.csv", args.source / name / f"{name}_centerline.csv"]
        source = next((p for p in paths if p.is_file()), None)
        if source is None:
            raise FileNotFoundError(f"No centerline for {name} below {args.source}")
        with source.open("rb") as src, (args.output / f"{name}.csv").open("xb") as dest:
            shutil.copyfileobj(src, dest)
        print(args.output / f"{name}.csv")


if __name__ == "__main__":
    main()
