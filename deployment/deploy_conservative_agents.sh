#!/bin/bash

# Deploys the working tree's heuristic agents to their existing Lambda functions in
# the account and region the AWS CLI is configured for. Each zip holds the agent's
# agent.py, shared/, and the engine's api/ai/aiagent.py as lambda_function.py.
# Settings come from deployment/.env only; see deployment/.env.example.
#
#   ./deployment/deploy_conservative_agents.sh [agent ...]

set -uo pipefail

AGENTS=(
  "conservative:conservative_ai"
  "conservative-crawling:conservative_crawling_ai"
  "conservative-bayesian:conservative_bayesian_ai"
  "conservative-deceptive:conservative_deceptive_ai"
)
ARCHITECTURE=arm64
RUNTIME=python3.12
MEMORY_SIZE=512
TIMEOUT=3

[ -d shared ] || { echo "Run this from the blef_ai project root."; exit 2; }
[ -f deployment/.env ] || { echo "deployment/.env is missing; see deployment/.env.example."; exit 2; }
unset ENGINE_REF ENGINE_REPO NUMPY_LAYER_ARN EXPECTED_ACCOUNT
. deployment/.env
for var in ENGINE_REF ENGINE_REPO NUMPY_LAYER_ARN EXPECTED_ACCOUNT; do
  [ -n "${!var:-}" ] || { echo "$var is not set in deployment/.env."; exit 2; }
done
for want in "$@"; do
  printf '%s\n' "${AGENTS[@]%%:*}" | grep -qx "$want" || { echo "Unknown agent: $want"; exit 2; }
done

account=$(aws sts get-caller-identity --query Account --output text) || exit 1
[ "$account" = "$EXPECTED_ACCOUNT" ] || { echo "The AWS CLI is on account $account, not EXPECTED_ACCOUNT."; exit 2; }
echo "account $account, region ${AWS_REGION:-${AWS_DEFAULT_REGION:-$(aws configure get region)}}, handler at $ENGINE_REF"

WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
git -C "$ENGINE_REPO" show "$ENGINE_REF:api/ai/aiagent.py" > "$WORK/lambda_function.py" || exit 1

deploy() {
  local fn=blef-aiagent-$1 dir=$WORK/$1 zip=$WORK/$1.zip
  mkdir "$dir" && cp "$2/agent.py" "$WORK/lambda_function.py" "$dir/" && cp -r shared "$dir/" || return 1
  ( cd "$dir" && zip -qr "$zip" . -x "*__pycache__*" "*.pyc" ) || return 1
  # Git Bash runs a native aws.exe, which needs the zip's path in Windows form.
  command -v cygpath >/dev/null && zip=$(cygpath -m "$zip")
  aws lambda update-function-code --function-name "$fn" --zip-file "fileb://$zip" \
    --architectures "$ARCHITECTURE" >/dev/null \
    && aws lambda wait function-updated --function-name "$fn" \
    && aws lambda update-function-configuration --function-name "$fn" --runtime "$RUNTIME" \
      --memory-size "$MEMORY_SIZE" --timeout "$TIMEOUT" --layers "$NUMPY_LAYER_ARN" >/dev/null \
    && echo "$fn updated"
}

failed=0
for entry in "${AGENTS[@]}"; do
  name=${entry%%:*}
  [ "$#" -eq 0 ] || printf '%s\n' "$@" | grep -qx "$name" || continue
  deploy "$name" "${entry#*:}" || { echo "FAILED: $name"; failed=1; }
done
exit $failed
