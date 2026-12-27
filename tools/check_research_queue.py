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
        raise ValueError(f"{label} 한 줄이 필요합니다")
    result = set()
    if lines[0] != "없음":
        for part in lines[0].split(","):
            match = re.fullmatch(r"E([0-9]{2,})(?:[–-]E([0-9]{2,}))?", part.strip())
            if not match:
                raise ValueError(f"{label} 형식 오류 {part}")
            first, last = match.groups()
            if int(last or first) < int(first):
                raise ValueError(f"역순 범위 {part}")
            result.update(f"E{i:02d}" for i in range(int(first), int(last or first) + 1))
    return result


def inspect(root):
    base = root / "runs/track_a_1215"
    reports, issues = {}, []
    for ledger in sorted([*base.glob("*/ready.json"), *base.glob("*/*/ready.json")]):
        for key, entry in json.loads(ledger.read_text()).items():
            path = ledger.parent / entry["file"]
            if not (entry["verified"] == entry["target"] > 0 and path.is_file() and path.stat().st_size):
                issues.append(f"{key} 검산 수 또는 보고서 확인 필요")
            elif key in reports and reports[key] != path:
                issues.append(f"{key} 서로 다른 완료 기록")
            else:
                reports[key] = path
    # Alchemy predated the completion ledger.
    for key in ("E11", "E12"):
        report = base / "alchemy_e11_1217/reports" / f"{key}.md"
        if report.is_file() and report.stat().st_size:
            reports.setdefault(key, report)
    if not reports:
        issues.append("현지 검산 기록 없음")
    waiting = {}
    for name in DOCS:
        text = (root / "research" / name).read_text()
        acknowledged = ids(text, "판정 반영")
        waiting[name] = ids(text, "검산 대기")
        for key in sorted(reports.keys() - acknowledged):
            issues.append(f"{key} {name} 판단 미반영")
        for key in sorted(acknowledged - reports.keys()):
            issues.append(f"{key} {name} 판정에 대응하는 완료 기록 없음")
        for key in sorted(waiting[name] & (reports.keys() | acknowledged)):
            issues.append(f"{key} {name} 대기 상태 재검토")
    if len(set(map(frozenset, waiting.values()))) != 1:
        issues.append("두 문서의 검산 대기 목록 불일치")
    return reports, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh the local review index")
    args = parser.parse_args()
    reports, issues = inspect(ROOT)
    status = issues or [f"완료 보고서 {len(reports)}건과 두 판단 문서의 반영 목록 일치"]
    print("\n".join(status))
    if args.write:
        dest = ROOT / "runs/track_a_1215/RESEARCH_REVIEW.md"
        lines = ["# 완료 보고서 반영 점검", "", *[f"- {s}" for s in status], "",
                 "보고서의 존재와 반영 표지만 대조한다. 실험 해석은 별도 검토한다.", "",
                 "[통합 판단](../../research/SYNTHESIS.md) · [다음 결정](../../research/RESEARCH_TREE.md)", ""]
        lines.extend(f"- [{k}]({os.path.relpath(p, dest.parent)})" for k, p in sorted(reports.items()))
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(dest)
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
