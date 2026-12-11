#!/usr/bin/env bash
# Runs every test. The live LLM test runs only if ANTHROPIC_API_KEY is set (costs a few cents).
set -euo pipefail
cd "$(dirname "$0")"
for t in test_api test_targets test_snaptrade_formats test_limits test_cash_cap test_target_vol test_risk test_news test_ingest test_massive test_http_api test_http_chat test_checkup test_http_checkup test_chat test_llm; do
  echo "== $t"; python3 -m "tests.$t" | tail -1
done
echo "ALL TESTS DONE"
