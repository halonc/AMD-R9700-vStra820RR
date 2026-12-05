#!/bin/bash
# 窗 8 V 组：镜像内插件自测（不占 GPU；执行官按条件跑，本任务只交付不运行）。
#
# 按发布目录布局（deploy_rel.sh 合并后）：
#   $REL/vis/plugin/{vision.py,mm_ids.py,vit_host.py}
#   $REL/vis_ov2b/fnx_experts.py        # = R15 覆盖层 + R13 分段（ov2b）
# 镜像里导入插件三件 + ov2b，打印 md5 与 IMPORT OK。
#
# 红线：不加 --device /dev/kfd /dev/dri（无 GPU）、--network none、容器名 r15-selftest-vis、
#       --rm + trap rm、只读挂载；不碰 8080 / /opt/vstra/prod / HOLD_PROD。
# 用法：bash work/r15/vis/selftest_vis_in_image.sh
#   REL=/var/lib/vstra/r15/rel（默认）  V=/var/lib/vstra/r15/rel/vis  IMG=…（默认 R14 同镜像）
set -o pipefail
REL=${REL:-/var/lib/vstra/r15/rel}
V=${V:-$REL/vis}
OV=${OV:-$REL/vis_ov2b/fnx_experts.py}
IMG=${IMG:-ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261017-r1}
P=/usr/local/lib/python3.12/dist-packages/paiton_vllm_plugin/flashnext
NAME=r15-selftest-vis
TMP=$(mktemp -d /tmp/opencode/r15-selftest-vis.XXXXXX) || exit 1
cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1
  if command -v trash >/dev/null 2>&1; then trash "$TMP" >/dev/null 2>&1 || true
  else echo "（临时目录留给人工清理：$TMP）"; fi
}
trap cleanup EXIT INT TERM

[ -r "$OV" ] || { echo "!!! 缺 $OV（ov2b）"; exit 1; }
for f in vision.py mm_ids.py vit_host.py; do
  [ -r "$V/plugin/$f" ] || { echo "!!! 缺 $V/plugin/$f"; exit 1; }
done
echo "== md5（宿主，发布目录）"
md5sum "$OV" "$V/plugin/vision.py" "$V/plugin/mm_ids.py" "$V/plugin/vit_host.py"

cat > "$TMP/selftest_vis.py" <<'PY'
import hashlib
import sys

from paiton_vllm_plugin.flashnext import vision, mm_ids, vit_host
import paiton_vllm_plugin.flashnext.fnx_experts as fx


def md5(mod):
    p = getattr(mod, '__file__', '')
    try:
        with open(p, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest(), p
    except OSError:
        return '?', p


for name, mod in (('viz', vision), ('mm_ids', mm_ids), ('vit_host', vit_host),
                  ('ov2b/fnx_experts', fx)):
    h, p = md5(mod)
    print('IMPORT OK %-18s md5=%s file=%s' % (name, h, p))

# 开关默认关 / 函数存在（不装、不碰 GPU）
assert hasattr(mm_ids, 'install') and hasattr(vit_host, 'install') \
    and hasattr(vision, 'install_vit') and hasattr(vision, 'install_processor_cap')
print('IMPORT OK installs: mm_ids.install / vit_host.install / vision.install_vit / vision.install_processor_cap')
print('IMPORT OK ov2b 有 R15 辅助代码=%s' % ('R15_HELPERS_BEGIN' in open(fx.__file__, encoding='utf-8').read()))
print('IMPORT OK ALL')
PY

docker run --rm --name "$NAME" --network none \
  -e PYTHONPATH=/r4 \
  -v /opt/vstra/r4:/r4:ro \
  -v "$OV:$P/fnx_experts.py:ro" \
  -v "$V/plugin/vision.py:$P/vision.py:ro" \
  -v "$V/plugin/mm_ids.py:$P/mm_ids.py:ro" \
  -v "$V/plugin/vit_host.py:$P/vit_host.py:ro" \
  -v "$TMP/selftest_vis.py:/tmp/selftest_vis.py:ro" \
  --entrypoint python3 "$IMG" -I /tmp/selftest_vis.py
RC=$?
echo "== selftest_vis_in_image rc=$RC"
exit $RC
