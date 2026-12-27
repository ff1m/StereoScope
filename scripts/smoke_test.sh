#!/usr/bin/env bash
# End-to-end smoke test against a running StereoScope server.
# Usage: scripts/smoke_test.sh [BASE_URL]
set -euo pipefail
BASE="${1:-http://localhost:8000}"
PY="${PYTHON:-python3}"
[ -x ".venv/bin/python" ] && PY=".venv/bin/python"

echo "1) health"
curl -fsS "$BASE/api/v1/health" | "$PY" -c "import sys,json; d=json.load(sys.stdin); assert d['status']=='ok'; print('   ok, bundle', d['bundle_version'])"

echo "2) samples"
curl -fsS "$BASE/api/v1/samples" | "$PY" -c "import sys,json; s=json.load(sys.stdin); assert len(s)>=2; print('   ok,', len(s), 'samples'); print(s[0]['id'])" > /tmp/ss_sample.txt
SAMPLE=$(tail -n1 /tmp/ss_sample.txt)

echo "3) analyse sample $SAMPLE"
curl -fsS -X POST "$BASE/api/v1/samples/$SAMPLE/analyze" -H 'Content-Type: application/json' \
  -d '{"engine":"sgbm","detect_objects":true}' > /tmp/ss_result.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/ss_result.json"))
assert d["metric"] is True
assert "depth_colormap" in d["artifacts"]
open("/tmp/ss_job.txt", "w").write(d["job_id"])
print("   ok, job", d["job_id"][:8], "objects:", len(d["objects"]), "total ms:", d["timings_ms"]["total"])
PYEOF
JOB=$(cat /tmp/ss_job.txt)

echo "4) download artifacts"
for name in depth_colormap.png result.json objects.csv viewer_points.json; do
  code=$(curl -s -o /dev/null -w "%{http_code}" "$BASE/api/v1/jobs/$JOB/artifacts/$name")
  [ "$code" = "200" ] || { echo "   FAIL $name -> $code"; exit 1; }
  echo "   ok $name"
done

echo "5) measure ROI"
curl -fsS -X POST "$BASE/api/v1/measure" -H 'Content-Type: application/json' \
  -d "{\"job_id\":\"$JOB\",\"box\":[100,100,300,250]}" | "$PY" -c "import sys,json; d=json.load(sys.stdin); print('   ok, distance_m =', d['distance_m'], 'valid_ratio =', d['valid_ratio'])"

echo "6) web UI"
if ! curl -fsS "$BASE/" | grep -q "StereoScope"; then echo "   FAIL index page"; exit 1; fi
echo "   ok, index page renders"
if ! curl -fsS -X POST "$BASE/web/analyze/sample/$SAMPLE" -H 'Content-Type: application/json' \
     -d '{"engine":"sgbm","detect_objects":false}' | grep -q "Analysis result"; then
  echo "   FAIL results partial"; exit 1
fi
echo "   ok, UI results partial renders"

echo "SMOKE TEST PASSED"
