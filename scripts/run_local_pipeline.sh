#!/usr/bin/env bash
# $0 end-to-end pipeline on the local Ollama model (after `argus run configs/exp_local.yaml --resumable`).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
RUN=$(ls -d runs/local-[0-9a-f]* | head -1)
REF=data/labels/reference_labels_local.jsonl
echo "== graders"; argus eval "$RUN"
echo "== local judges"; argus judge "$RUN" --judges configs/judges_local.yaml > /dev/null
echo "== reference labels (programmatic outcome, marked synthetic: NOT human)"; argus label synth "$RUN" --noise 0 --out "$REF"
echo "== judge reliability + bias probes"; argus meta "$RUN" --judges configs/judges_local.yaml --labels "$REF" --probes verbosity,authority --probe-n 3 > /dev/null
echo "== leaderboard + tables"; argus leaderboard "$RUN" > /dev/null; argus tables "$RUN" > /dev/null
for cfg in exp_local_injection exp_local_faults exp_local_clean; do
  echo "== run $cfg"; argus run "configs/$cfg.yaml" --resumable > /dev/null
done
INJ=$(ls -d runs/local-injection-* | head -1); FLT=$(ls -d runs/local-faults-* | head -1); CLN=$(ls -d runs/local-clean-* | head -1)
argus eval "$INJ" -e outcome -e security -e trajectory > /dev/null
argus eval "$FLT" -e outcome -e trajectory > /dev/null
argus eval "$CLN" -e outcome -e trajectory > /dev/null
echo "== robustness"; argus robustness --faults "$FLT" --clean "$CLN" --injection "$INJ" --out "$RUN/reports" > /dev/null
echo "== report"; argus report "$RUN"
echo "DONE $RUN"
