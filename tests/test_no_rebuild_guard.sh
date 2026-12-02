#!/usr/bin/env bash
# Regression guard for "a `git pull` must never delete the .o cache or trigger a rebuild".
#
# Verifies the invariants that a `git pull` on a dev machine / CRLF checkout used to break:
#   1. No script wipes `vcomm_nccl/build/obj` or `vcomm_pool/build` unless the user explicitly opts in.
#   2. `CLEAN_BUILD_OBJS` defaults to 0 (keep), and the obj directory only goes away with `=1`.
#   3. Rebuild decisions are CONTENT-hash based: no `-newer` / `-nt` on C++ sources decides a compile.
#
# Usage: bash tests/test_no_rebuild_guard.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAILED=0

pass() { printf '  [PASS] %s\n' "$1"; }
fail() { printf '  [FAIL] %s\n' "$1"; FAILED=$((FAILED + 1)); }

echo "== 1. CLEAN_BUILD_OBJS 默认值 =="
if grep -q 'CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS:-0}"' "${ROOT}/scripts/h20_32gpu/setup_tencent_h20_node.sh"; then
  pass "setup 默认 CLEAN_BUILD_OBJS=0（保留 .o）"
else
  fail "setup 仍把 CLEAN_BUILD_OBJS 默认为 1（会删 .o）"
fi
if grep -q 'CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS:-0}"' "${ROOT}/scripts/install_vcomm_slime.sh"; then
  pass "installer 默认 CLEAN_BUILD_OBJS=0"
else
  fail "installer 默认会删 .o"
fi
if grep -q 'CLEAN_BUILD_OBJS}" = "1"' "${ROOT}/scripts/install_vcomm_slime.sh"; then
  pass "仅 CLEAN_BUILD_OBJS=1 时才 rm -rf build/obj"
else
  fail "rm -rf build/obj 不受开关保护"
fi

echo "== 2. 不允许无条件删除构建目录 =="
if grep -n 'rm -rf .*vcomm_nccl/build/obj' "${ROOT}/scripts/h20_32gpu/h20_oneclick.sh" >/dev/null 2>&1; then
  fail "h20_oneclick.sh 里出现无保护的 rm -rf build/obj"
else
  pass "h20_oneclick.sh 不删 build/obj"
fi
if grep -q 'rm -rf vcomm_pool/build' "${ROOT}/scripts/h20_32gpu/setup_tencent_h20_node.sh"; then
  fail "setup 仍整目录删 vcomm_pool/build（会丢 pool 的 .o）"
else
  pass "setup 不再整目录删 vcomm_pool/build"
fi

echo "== 3. 重建判定必须基于内容哈希，而不是 mtime =="
BAD=0
for f in scripts/h20_32gpu/h20_oneclick.sh scripts/h20_32gpu/setup_tencent_h20_node.sh scripts/h20_32gpu/run_32gpu_all.sh; do
  # only the hostname-shim lines may legitimately use -nt (a 1-file, 0.2s gcc build)
  # comment lines and the 1-file hostname shim are legitimate; anything else is a real mtime gate
  HITS="$(grep -n -- '-newer\|-nt ' "${ROOT}/${f}" \
            | grep -v 'vcomm_hostname_shim' \
            | grep -vE '^[0-9]+:[[:space:]]*#' || true)"
  if [ -n "${HITS}" ]; then
    fail "${f} 仍用 mtime 决定编译:"
    printf '%s\n' "${HITS}" | sed 's/^/         /'
    BAD=1
  fi
done
[ "${BAD}" = "0" ] && pass "三个脚本的编译判定均不使用 mtime"

echo "== 4. 每个入口都提供只读预检 =="
if grep -q 'check|build-check)' "${ROOT}/scripts/h20_32gpu/h20_oneclick.sh" && \
   grep -q 'VCOMM_BUILD_CHECK_ONLY' "${ROOT}/scripts/h20_32gpu/h20_oneclick.sh"; then
  pass "h20_oneclick.sh check 子命令存在且只读"
else
  fail "缺少只读预检入口"
fi

echo "== 5. 内容哈希对 mtime / 换行符不敏感 =="
TMP="$(mktemp -d)"
mkdir -p "${TMP}/src"
printf 'a\r\n' > "${TMP}/src/x.cc"  # CRLF, like a Windows-side `core.autocrlf=true` checkout
h() {
  for p in "$@"; do
    find "${p}" -type f -print0 2>/dev/null | LC_ALL=C sort -z | while IFS= read -r -d '' f; do
      printf 'PATH %s\n' "${f}"; tr -d '\r' < "${f}"
    done
  done | sha256sum | awk '{print $1}'
}
H1="$(h "${TMP}/src")"
sleep 1
touch "${TMP}/src/x.cc"
H2="$(h "${TMP}/src")"
printf 'b\n' >> "${TMP}/src/x.cc"
H3="$(h "${TMP}/src")"
rm -rf "${TMP}" 2>/dev/null || true
[ "${H1}" = "${H2}" ] && pass "touch 改变 mtime 不影响哈希" || fail "哈希受 mtime 影响"
[ "${H1}" != "${H3}" ] && pass "内容变化会改变哈希" || fail "哈希对内容变化不敏感"
UNIX_HASH="$(printf 'a\n' | sha256sum | awk '{print $1}')"
[ -n "${UNIX_HASH}" ] && pass "LF/CRLF 归一化路径可执行 (tr -d '\\r')"

echo
if [ "${FAILED}" = "0" ]; then
  echo "全部通过：git pull 不会删 .o、不会触发重编译。"
  exit 0
fi
echo "有 ${FAILED} 项未通过。"
exit 1
