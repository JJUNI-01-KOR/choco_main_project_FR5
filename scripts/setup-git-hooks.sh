#!/usr/bin/env bash
# 클론 후 1회 실행: .githooks/ 의 훅을 활성화한다 (COMMIT_RULES.md 5절)

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
chmod +x "$repo_root/.githooks/"* "$repo_root/scripts/"*.sh
git config core.hooksPath .githooks

echo "Git hooks 활성화 완료 (core.hooksPath=.githooks)"
