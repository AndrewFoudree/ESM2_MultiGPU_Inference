#!/bin/bash
# ==============================================================================
# ESM-2 Multi-GPU Inference Service - Fault Tolerance Tests
# ==============================================================================
# Tests API resilience against invalid inputs and edge cases.
# These are NOT unit tests - see tests/ directory for pytest unit tests.
#
# Each test checks the HTTP status code. The script exits with status 1 if any
# test returns a different code than expected (or the service is unreachable),
# and with status 0 if every test passes.
#
# Usage: ./scripts/fault_tolerance_test.sh [BASE_URL]
# Default: http://localhost:8000
# ==============================================================================

BASE_URL="${1:-http://localhost:8000}"
FAILED=0

# ------------------------------------------------------------------------------
# run_test NAME EXPECTED_STATUS ENDPOINT JSON_BODY
#   POSTs the body, prints the response and checks the HTTP status code.
# ------------------------------------------------------------------------------
run_test() {
  local name="$1" expected="$2" endpoint="$3" body="$4"
  local response_file status

  echo ""
  echo "🧪 $name"
  echo "Expected: HTTP $expected"
  echo "----------------------------------------------"

  response_file=$(mktemp)
  status=$(curl -s -o "$response_file" -w '%{http_code}' \
    -X POST "$BASE_URL$endpoint" \
    -H "Content-Type: application/json" \
    -d "$body")

  python3 -m json.tool < "$response_file" 2>/dev/null || cat "$response_file"
  rm -f "$response_file"

  if [ "$status" = "$expected" ]; then
    echo "✅ PASS (HTTP $status)"
  else
    echo "❌ FAIL (HTTP $status, expected $expected)"
    FAILED=$((FAILED + 1))
  fi
}

echo "=============================================="
echo "ESM-2 Stress Tests"
echo "Target: $BASE_URL"
echo "=============================================="

# ------------------------------------------------------------------------------
# Test 1: Exceed max batch size (should return 422)
# ------------------------------------------------------------------------------
BATCH_OF_65=$(python3 -c "import json; print(json.dumps({'sequences': ['MKTVRQERLK'] * 65}))")
run_test "Test 1: Exceed max batch size (65 sequences, limit is 64)" \
  422 /predict/batch "$BATCH_OF_65"

# ------------------------------------------------------------------------------
# Test 2: Invalid amino acid characters (should return 422)
# ------------------------------------------------------------------------------
run_test "Test 2: Invalid amino acid characters" \
  422 /predict '{"sequence": "INVALID123!@#$%"}'

# ------------------------------------------------------------------------------
# Test 3: Empty request (should return 422)
# ------------------------------------------------------------------------------
run_test "Test 3: Empty request body" \
  422 /predict '{}'

# ------------------------------------------------------------------------------
# Test 4: Empty batch (should return 422)
# ------------------------------------------------------------------------------
run_test "Test 4: Empty batch array" \
  422 /predict/batch '{"sequences": []}'

# ------------------------------------------------------------------------------
# Test 5: Sequence exceeding max length (should return 422)
# ------------------------------------------------------------------------------
LONG_SEQ=$(python3 -c "print('M' + 'A'*1999)")
run_test "Test 5: Sequence exceeding max length (2000 chars, limit is 1024)" \
  422 /predict "{\"sequence\": \"$LONG_SEQ\"}"

# ------------------------------------------------------------------------------
# Test 6: Whitespace-only sequence (should return 422)
# ------------------------------------------------------------------------------
run_test "Test 6: Whitespace-only sequence" \
  422 /predict '{"sequence": "   "}'

# ------------------------------------------------------------------------------
# Test 7: Large batch with embeddings and attention (memory stress)
# Needs a loaded model. May be slow or run out of memory on limited hardware.
# ------------------------------------------------------------------------------
STRESS_BATCH=$(python3 -c "
import json
seq = 'MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG'
print(json.dumps({
    'sequences': [seq] * 8,
    'include_embeddings': True,
    'include_attention': True,
}))
")
run_test "Test 7: Large batch with embeddings + attention (memory stress)" \
  200 /predict/batch "$STRESS_BATCH"

# ------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------
echo ""
echo "=============================================="
if [ "$FAILED" -eq 0 ]; then
  echo "✅ All fault tolerance tests passed"
else
  echo "❌ $FAILED test(s) failed"
fi
echo "=============================================="
echo ""
echo "Tests 1-6 should return validation errors (422)"
echo "Test 7 should succeed on GPU hardware"
echo ""

if [ "$FAILED" -ne 0 ]; then
  exit 1
fi
