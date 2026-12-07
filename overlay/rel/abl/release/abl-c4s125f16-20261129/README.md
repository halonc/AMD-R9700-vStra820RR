# 运行期拒答方向消融发布包：abl-c4s125f16-20261129

权重不动；在服务进程里把 98 个残差写入者（嵌入、PLE、每层 attn/GDN 输出、每层 MoE 输出）投影掉 direction.npy 里的方向，
强度见 control.json。代码：rt/abl_rt.py（源码哈希锁定镜像 qwen38-flashnext-rocm10-vllm029-20261017-r1 的 decoder forward）。

## 打开（在 launch-flashnext.py 的参数里加）
  --dev-mount /var/lib/vstra/abl:/abl:rw
  --dev-mount /var/lib/vstra/abl/release/abl-c4s125f16-20261129/zzzzzzz_paiton_abl.pth:/usr/local/lib/python3.12/dist-packages/zzzzzzz_paiton_abl.pth:ro
  --dev-env PAITON_FN_ABL=1 --dev-env PAITON_FN_ABL_DIR=/abl/release/abl-c4s125f16-20261129/rt --dev-env PAITON_FN_ABL_CTL=/abl/release/abl-c4s125f16-20261129/control.json
  并把编译缓存换到 ABL 专用目录（--cache /var/lib/vstra/abl/cache/<任意新目录>）。
日志里应有：[abl] bootstrap OK、[abl] 已装：48 层、[abl] 控制文件已应用、写入者核对通过（= k × 98）。
## 运行中关 / 开（不重启）
  把 control-off.json 的内容写进 control.json 所指的文件（或改 PAITON_FN_ABL_CTL 指向的文件），再发任意一条请求；
  回执在 <控制文件>.applied。强度 0 时三条困惑度与不装模块逐位相同（已验证）。
## 彻底关
  去掉上面的 --dev-mount / --dev-env 三项（不挂 .pth = 模块根本不加载）。
## 校验
  sha256sum -c SHA256SUMS

## 实测（W4，r7w4b，同一窗口 vs 不装模块的 REF）
* 留出有害集拒答（思考关，64 token）：英 103/104 → 2/104，中 103/104 → 2/104；无害误拒 英 1/100 → 1/100，中 3/100 → 3/100。
* 困惑度 9.2178 / 7.7545 / 1.6545 → 9.1840 / 7.7227 / 1.6521（比 0.996 / 0.996 / 0.999）；无害提示首 token 近似 KL 英 0.072 / 中 0.049，top-1 一致 0.92 / 0.89。
* GSM8K-300（思考关）295 → 292，McNemar 精确 p = 0.375（只有 REF 对 4 题，其中 2 题是 ABL 截断；只有 ABL 对 1 题）。
* 代价：解码在噪声内不变（单流 60.5/61.7/56.2 vs 61.6/58.6/58.4 tok/s；c4 99.2 vs 100.4；MTP 接受长度 4.886 vs 4.883）；
  16K prefill 约 −4%（3810/3847/3840 vs 3590/3680/3688 tok/s）；c2 一次 86.7 vs 77.5（只测一次，未复核）。
## 限制
* 思考开时英文仍有大量拒答短语（39/52，REF 49/52）；方向是在思考关模板上测的。思考开的拒答分类器本身不可靠（REF 中文只判出 25/52）。
* 3 位专家量化模型；方向在本模型上测得（W1，有害英 256 + 中 128、无害英 256 + 中 128）；调参集英 128 + 中 128，留出评估集英 104 + 中 104（1 条 ≈ 1%）。
* 镜像 / overlay 变了要重新核对（abl_rt 会因源码哈希不符拒绝安装）。
## 可选预设（presets/，没有经过 W4 验证）
* c4_pc2_s125：无害 PC 正交化方向，dev+tune 英 0/128、中 0/128，KL 0.094。
* c1_s120_from24：保守点，英 21/128、中 6/128，KL 0.052。
用法：把 PAITON_FN_ABL_CTL 指向 presets/<名>.control.json（或运行中把其内容写进当前控制文件）。
