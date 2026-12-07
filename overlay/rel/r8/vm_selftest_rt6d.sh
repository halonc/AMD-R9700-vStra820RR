#!/bin/bash
# R14 rt6d（rt6c + NVMe 原始字节流：写盘零拷贝/读回直达平板/不 pickle 张量）的 VM 生产镜像自测（只准备，不自动跑）。
#
# 两个 gpuwin 窗口之间由主线大脑执行（窗口期间禁止）：
#   ssh user@127.0.0.1 'bash /var/lib/vstra/r14/rt6d/vm_selftest_rt6d.sh'
#
# 安全：--network none；不加 --device（不占 GPU）；--rm；只读挂 /r8；有 gpuwin 时直接 SKIP。
# 检查：r8_selftest.py；R8_C3_BLK=real r8_c3_probe.py（rt6c 平板 + rt6d 原始字节流/零 pageable）；
#       realtype_test.py；有 vstra_budget 时再跑一遍 auto/node_plan 预算路径。
# 预期关键行：`PASS rt6d 写盘只写视图字节`、`PASS rt6d 读回直达平板`、
#             `PASS rt6d 12 轮落盘/读回：NVMe 临时 pageable 增量 0`、
#             `PASS rt6d 10 轮落盘/读回：RSS 增量 ... < 16 MiB`、`C3 RESULT PASS（0 项失败）`。
set -u
RT6D=${RT6D:-/var/lib/vstra/r14/rt6d}
RES=${RES:-/var/lib/vstra/r14/results/rt6d_selftest}
BASE_CMD=${BASE_CMD:-/var/lib/vstra/r14/base/v23np-dockercmd.txt}
BUDGET=${BUDGET:-/var/lib/vstra/r14/budget/vstra_budget.py}
mkdir -p "$RES"

if pgrep -f 'gpuwin.sh' >/dev/null 2>&1; then
  echo "!!! VMST6D SKIP：gpuwin.sh 正在跑（窗口期间不许起容器）"; exit 3
fi
[ -r "$BASE_CMD" ] || { echo "!!! 缺 $BASE_CMD"; exit 2; }
IMAGE=$(tr ' ' '\n' < "$BASE_CMD" | grep -m1 '^ghcr.io/eliovp/paiton-vllm-plugin:' || true)
[ -n "$IMAGE" ] || { echo "!!! 从 $BASE_CMD 取不到镜像名"; exit 2; }
for f in r8_park.py r8_selftest.py r8_c3_probe.py r8_b4_probe.py r8_nosnap_probe.py realtype_test.py zzzzzzz_paiton_r8.pth; do
  [ -r "$RT6D/$f" ] || { echo "!!! 缺 $RT6D/$f"; exit 2; }
done
echo "VMST6D image=$IMAGE"
echo "VMST6D rt6d r8_park md5=$(md5sum "$RT6D/r8_park.py" | cut -c1-32)"
echo "VMST6D rt6d r8_c3_probe md5=$(md5sum "$RT6D/r8_c3_probe.py" | cut -c1-32)"
echo "VMST6D rt6d r8_selftest md5=$(md5sum "$RT6D/r8_selftest.py" | cut -c1-32)"

MOUNTS=(-v "$RT6D:/r8:ro")
if [ -r "$BUDGET" ]; then
  MOUNTS+=(-v "$BUDGET:/usr/local/lib/python3.12/dist-packages/vstra_budget.py:ro")
  echo "VMST6D budget=$(md5sum "$BUDGET" | cut -c1-32)"
else
  echo "VMST6D budget=缺（按模块缺失路径测，应看到 !!! C3 主机热层：vstra_budget 不可用）"
fi

run() {   # run NAME -- CMD...
  local name=$1; shift
  echo "===== $name ====="
  docker run --rm --network none -e HOME=/tmp -e VLLM_CACHE_ROOT=/tmp/vc --tmpfs /cache:rw,mode=1777 \
    "${MOUNTS[@]}" -w /r8 --entrypoint "$1" "$IMAGE" "${@:2}" 2>&1 | tee "$RES/$name.out"
  local rc=${PIPESTATUS[0]}
  echo "VMST6D $name rc=$rc"
  return $rc
}

FAIL=0
run selftest   bash -lc 'python3 -I r8_selftest.py'                         || FAIL=1
run probe_real bash -lc 'PAITON_FN_R8_MULTI=1 PAITON_FN_R8_SNAP=0 PAITON_FN_R8_CASE_A=0 R8_C3_BLK=real python3 -I r8_c3_probe.py' || FAIL=1
run realtype   bash -lc 'python3 -I realtype_test.py'                       || FAIL=1
if [ -r "$BUDGET" ]; then
  run probe_budget bash -lc 'PAITON_FN_R8_MULTI=1 PAITON_FN_R8_SNAP=0 PAITON_FN_R8_CASE_A=0 R8_C3_BLK=real python3 -I r8_c3_probe.py' || FAIL=1
fi

echo "----- rt6d 关键行 -----"
grep -h 'PASS rt6d\|PASS 平板满\|PASS 单个会话 > 平板\|PASS _prewrite 平板满\|PASS rt6c\|PASS 早预留\|PASS rt6 关盘\|^FAIL 平板满' "$RES"/*.out 2>/dev/null | head -60 || true
echo "----- 失败行 -----"
grep -h '^FAIL' "$RES"/*.out 2>/dev/null | head -40 || true
if [ "$FAIL" = 0 ]; then echo "VMST6D SELFTEST PASS"; else echo "VMST6D SELFTEST FAIL"; fi
exit "$FAIL"
