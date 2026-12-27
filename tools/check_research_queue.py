"""Compare completion receipts with the human decisions in both research documents."""
import argparse
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCS = ("SYNTHESIS.md", "RESEARCH_TREE.md")


def ids(text, label):
    """Read an explicit acknowledgement, ignoring plans and historical mentions."""
    prefix = f"**{label}** "
    lines = [s[len(prefix):].strip() for s in text.splitlines() if s.startswith(prefix)]
    if len(lines) != 1:
        raise ValueError(f"{label} requires exactly one line")
    result = set()
    if lines[0] != "none":
        for part in lines[0].split(","):
            match = re.fullmatch(r"E([0-9]{2,})(?:[–-]E([0-9]{2,}))?", part.strip())
            if not match:
                raise ValueError(f"{label} format error {part}")
            first, last = match.groups()
            if int(last or first) < int(first):
                raise ValueError(f"reversed range {part}")
            result.update(f"E{i:02d}" for i in range(int(first), int(last or first) + 1))
    return result


def inspect(root):
    base = root / "runs/track_a_1215"
    reports, issues = {}, []
    for ledger in sorted([*base.glob("*/ready.json"), *base.glob("*/*/ready.json")]):
        for key, entry in json.loads(ledger.read_text()).items():
            path = ledger.parent / entry["file"]
            if not (entry["verified"] == entry["target"] > 0 and path.is_file() and path.stat().st_size):
                issues.append(f"{key} verification count or report needs checking")
            elif key in reports and reports[key] != path:
                issues.append(f"{key} conflicting completion records")
            else:
                reports[key] = path
    # Alchemy predated the completion ledger.
    for key in ("E11", "E12"):
        report = base / "alchemy_e11_1217/reports" / f"{key}.md"
        if report.is_file() and report.stat().st_size:
            reports.setdefault(key, report)
    if not reports:
        issues.append("no local verification record")
    waiting = {}
    for name in DOCS:
        text = (root / "research" / name).read_text()
        acknowledged = ids(text, "Verdict reflected")
        waiting[name] = ids(text, "Awaiting verification")
        for key in sorted(reports.keys() - acknowledged):
            issues.append(f"{key} {name} judgment not reflected")
        for key in sorted(acknowledged - reports.keys()):
            issues.append(f"{key} {name} no completion record corresponding to the verdict")
        for key in sorted(waiting[name] & (reports.keys() | acknowledged)):
            issues.append(f"{key} {name} re-examine waiting state")
    if len(set(map(frozenset, waiting.values()))) != 1:
        issues.append("awaiting-verification lists of the two documents mismatch")
    return reports, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh the local review index")
    args = parser.parse_args()
    reports, issues = inspect(ROOT)
    status = issues or [f"{len(reports)} completion reports match the reflected lists of the two judgment documents"]
    print("\n".join(status))
    if args.write:
        dest = ROOT / "runs/track_a_1215/RESEARCH_REVIEW.md"
        lines = ["# Check of completion reports reflected", "", *[f"- {s}" for s in status], "",
                 "Only the existence of reports and the reflected markers are compared. Experiment interpretation is reviewed separately.", "",
                 "[Integrated judgment](../../research/SYNTHESIS.md) · [Next decisions](../../research/RESEARCH_TREE.md)", ""]
        lines.extend(f"- [{k}]({os.path.relpath(p, dest.parent)})" for k, p in sorted(reports.items()))
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(dest)
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
