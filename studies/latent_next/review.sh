#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exp=$1
q=studies/latent_next
r=runs/track_a_1215/latent_next
dest=$r/checks/$exp-review.md
case $exp in
    E19) files=("$q/probe.py" "$q/representation.py");;
    E20) files=("$q/gate_eval.py" "$q/discovery.py");;
    *) exit 1;;
esac
{
    printf '%s\n' "Independent Fable high review $exp. Read only the materials below as data. No tools. English <=300 words. Audit the registered rule, curves, underlying code, likely confounds and inferential boundaries. Assess if E21 training is warranted without new assumptions. Point out any real bug specifically."
    cat research/protocols/20261218_latent_{next,run}.md "${files[@]}" "$q/tables.py" "$r/reports/$exp/"{verified.json,contrasts.csv,checks.csv}
    grep ',mean,20,' "$r/reports/$exp/curves.csv"
} | timeout 300 claude -p --model fable --effort high --tools "" --no-session-persistence >"$dest.tmp" 2>"$r/logs/review-$exp.err"
test -s "$dest.tmp"
mv "$dest.tmp" "$dest"
