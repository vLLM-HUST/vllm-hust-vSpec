# 在 r11 上复测 vSpec 0.15.3.post1

本目录提供 MMLU-Pro、FrontierScience 和 HLE-Verified 纯文本子集的复现方法。请在同一套 r11 环境、相同卡号和题单上分别运行原生固定深度与 vSpec 自适应配置。不同版本、配置及轮次的输出应分目录保存。

## 准备工作

使用 Linux aarch64、双 Ascend 910B2、Python 3.12、GNU patch 和获授权的 Qwen3.5-35B-A3B 权重。需准备兼容的驱动、CANN 和 `full-answer-b1-20261126-r11` 配套软件包。下列步骤复用系统依赖和模型权重，不包含模型和数据集的下载。

如需新建环境，将与本机匹配的 r11 引擎源码包和 triton-ascend wheel 放在专用目录，其他依赖 wheel 放在其中的 `deps/` 子目录。用 `BUNDLES` 指向专用目录。将 `VENV` 和 `R11_HOME` 分别设为全新的虚拟环境路径与 SDK 安装路径。已有对应 r11 环境可跳过此步。

```bash
: "${VENV:?}" "${BUNDLES:?}" "${R11_HOME:?}"
python3.12 -m venv --system-site-packages "$VENV"
"$VENV/bin/python" -m pip install --no-index --no-deps --no-build-isolation --ignore-installed \
  "$BUNDLES"/deps/*.whl "$BUNDLES/vllm_hust_engine-2026.11.26.11.tar.gz"
"$VENV/bin/python" -m pip install --no-index --no-deps --ignore-installed "$BUNDLES"/triton_ascend-3.6.0-*.whl
"$VENV/bin/vllm-hust-engine" install --out "$R11_HOME" --python "$VENV/bin/python"
```

先装通用 Triton，再装 Ascend 后端。配套版本包括 `vllm-hust-runtime==2026.11.26.11+r11.f4095342cc9f`、`vllm==0.28.1.post1.dev143+gf18cf803c.empty`、`vllm-ascend==0.25.1rc2.dev125+hust.20260903.4.g74f0c0a27`、`torch==2.13.0+cpu`、`torch-npu==2.13.0rc1`、`triton==3.6.0`、`triton-ascend==3.6.0` 和 `transformers==5.14.1`。仅使用来源可信且已核验的安装包。安装目录中不要混入其他版本的 wheel。

从本说明所在目录执行。两个终端使用相同的导出变量。请先将 `R11_HOME` 设置为含 `sdk/` 和 `tools/` 的安装目录，`MODEL` 设置为模型目录，`DATA` 设置为本地获授权的数据根目录，`RUN` 设置为新的私有工作目录。上述路径使用绝对路径。`CARDS` 按 `npu-smi info -m` 填写两个物理卡号，逗号分隔，以下命令假定它们映射到逻辑卡 0 和 1。

```bash
umask 077
unset PYTHONPATH
export R11_HOME MODEL DATA RUN CARDS
: "${R11_HOME:?}" "${MODEL:?}" "${DATA:?}" "${RUN:?}" "${CARDS:?}"
PY=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["python"])' "$R11_HOME/sdk/deployment.json")
mkdir -p "$RUN"
git clone https://github.com/vLLM-HUST/vllm-hust-vSpec.git "$RUN/src"
git -C "$RUN/src" checkout --detach 62563c751378be5bb41248fd85fd1c9f544c0e29
git -C "$RUN/src" rev-parse HEAD
"$PY" -m pip wheel --no-deps -w "$RUN/dist" "$RUN/src"
WHEEL="$RUN/dist/vllm_hust_vspec-0.15.3.post1-py3-none-any.whl"
sha256sum "$WHEEL"
"$PY" -m pip install --force-reinstall --no-index --no-deps "$WHEEL"
"$PY" -BI -c 'import vllm_hust_vspec as v; print(v.__version__, v.__file__)'
```

上面的 checkout 固定到包含 Qwen2 EAGLE 兼容修复的插件源码。若要复核本次 Qwen3.5 双卡短测，把 checkout 的提交号换成 [`c850fe86b1c28e3b0e764e5b6e7fe23d82387f41`](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/c850fe86b1c28e3b0e764e5b6e7fe23d82387f41)。两次提交的 Qwen3.5 MTP 实现相同。只需在安装时执行一次构建。第二个终端同样设置 `PY` 变量，使用 SDK 的解释器。保留 Git 提交、wheel SHA-256 和实际导入路径。

## 数据准备

按上游条款自行获取数据，来源版本与 SHA-256 可查 `tools/scripts/dataset_contract.py`。将 [FrontierScience](https://huggingface.co/datasets/openai/frontierscience/tree/25ed67db7da8f4591484e764008ff585544f5a30) 的两个 `test.jsonl` 分别放到 `$DATA/frontier/olympiad/` 和 `$DATA/frontier/research/`。将 [HLE-Verified](https://github.com/SKYLENAGE-AI/HLE-Verified/tree/b705e0fb541c025a1532ce0d60d70ae2f53b00e0/data) 的 Gold 和 Revision 原始 JSONL 分别存为 `$DATA/hle/gold/test.jsonl` 和 `$DATA/hle/revision/test.jsonl`。保留原始字节和顺序。MMLU-Pro 使用 r11 SDK 中受校验的固定 200 题输入和评分器，缺少对应输入时需补齐同版本 SDK。

```bash
"$PY" -Bs evaluate.py frontier prepare --assets "$DATA/frontier" --model "$MODEL" --plan "$RUN/fs-plan"
"$PY" -Bs evaluate.py hle prepare --assets "$DATA/hle" --model "$MODEL" --plan "$RUN/hle-plan"
"$PY" -Bs mmlu.py --check --out "$RUN/preflight"
```

预期分别为 160、177、200。HLE 按 SDK 从 1811 题中固定选取 200 题，再排除含图的 23 题。保留 64 道 Gold 和 113 道 Revision。

## 单组求解

终端一每次只启动一个服务，工作目录名每次唯一。可先附加 `--dry-run` 生成启动计划，正式启动时另选新目录。原生比较使用 r11 的固定深度实验适配。原生 4、6、8 步均维持 36 个服务并发位。私有适配目录由安装包与 `native-depth.patch` 构建，原生子进程不加载 vSpec。r11 原始 B1 默认深度为 2。

```bash
ARM=vspec-1
BASE=(--deployment "$R11_HOME/sdk" --model "$MODEL" --physical-devices "$CARDS" --devices 0,1 --runtime-storage output)
OPTS=("${BASE[@]}" --port 18313 --out "$RUN/serve-$ARM" --cache "$RUN/cache-$ARM")
"$PY" -Bs -m vllm_hust_vspec.r11.serve "${OPTS[@]}"
```

切换至原生时，结束上一服务并等卡释放，重新设置 `ARM` 和 `OPTS`，将最后一行换为 `"$PY" -Bs native.py --depth 4 "${OPTS[@]}"`。深度 6 和 8 分别独立运行。服务就绪后检查 `launch-command.json`、`runtime-environment.json`、`device-mapping.json`。vSpec 的候选深度为 2、4、6、8，检查双卡日志中 `score_pairs=49 parity=True` 及结束时的切换统计。

终端二令 `ARM` 与当前服务匹配。每条命令只发一组数据。FS 和 HLE 在同一服务上先后运行，MMLU-Pro 单独重启服务。短测加 `--short`，分别为 17、16、36 题，与长测分开存放。短测通过后另启服务做长测。若只验证 post1 安装和自适应切换，可在同一个服务上按 MMLU-Pro、FS、HLE 的顺序逐组执行以下短测。每组结束后再运行下一条。

```bash
"$PY" -Bs mmlu.py --short --out "$RUN/smoke-mmlu"
"$PY" -Bs evaluate.py frontier solver --short --plan "$RUN/fs-plan" --out "$RUN/smoke-fs"
"$PY" -Bs evaluate.py hle solver --short --plan "$RUN/hle-plan" --out "$RUN/smoke-hle"
```

以下为独立的 FS 和 HLE 长测。

```bash
ARM=vspec-1
curl -fsS http://127.0.0.1:18313/health
"$PY" -Bs evaluate.py frontier solver --plan "$RUN/fs-plan" --out "$RUN/fs-$ARM"
"$PY" -Bs evaluate.py hle solver --plan "$RUN/hle-plan" --out "$RUN/hle-$ARM"
```

MMLU-Pro 的单组命令为 `"$PY" -Bs mmlu.py --out "$RUN/mmlu-$ARM"`，本地同步提取答案并评分。200 个请求同时提交，温度 0，种子 0，上限 8192。FS 和 HLE 并发 16，温度 0，种子 17，上限 16384，关闭思考。

## 单组评分

先保存求解记录。HLE 在独立的原生 MTP4 配置上评分，使用 18313 端口。终端二的 `ARM` 始终指向要评分的求解记录。初判每题最多 1024 个词元，严格解析 JSON。

```bash
"$PY" -Bs evaluate.py hle judge --plan "$RUN/hle-plan" --responses "$RUN/hle-$ARM" --out "$RUN/hj-$ARM"
"$PY" -Bs evaluate.py hle summary --plan "$RUN/hle-plan" --responses "$RUN/hle-$ARM" --previous "$RUN/hj-$ARM" --out "$RUN/hs-$ARM"
```

若 `unresolved` 非零，再调用一次 `judge`，加 `--previous "$RUN/hj-$ARM"` 并指定新输出。仍有未解析项时再加 `--schema`。每次将所有已完成的评分目录按先后顺序传给 `--previous`，只补判无效项。重新汇总时也指定新输出。如更改评分长度上限或提示词，须将补判结果与主测分开记录。

FS 使用相同底模的 r11 原生 MTP2。释放上一个服务后，在终端一使用上文 `BASE` 数组启动一次单独的评分服务。

```bash
"$PY" -Bs "$R11_HOME/tools/scripts/serve_frozen.py" "${BASE[@]}" --port 18196 --served-model-name vspec-eval-judge --out "$RUN/serve-fs-judge" --cache "$RUN/cache-fs-judge"
```

评分服务就绪后，在终端二执行以下命令。保留第一次评分，未解析项按未成功计入分母。分别检查 Olympiad 正确数、Research 达到 7 分的题数及有效评分均值。

```bash
"$PY" -Bs evaluate.py frontier judge --plan "$RUN/fs-plan" --responses "$RUN/fs-$ARM" --out "$RUN/fj-$ARM"
"$PY" -Bs evaluate.py frontier summary --plan "$RUN/fs-plan" --responses "$RUN/fs-$ARM" --previous "$RUN/fj-$ARM" --out "$RUN/ft-$ARM"
```

## 核验

逐组核对 FS、HLE 的 `receipt.json` 和 MMLU-Pro 的 `run.json`，确认求解成功数与计划一致，失败数为零。统计多轮结果时保持题单、卡号、启动参数和评分规则一致。短测用于检查安装和执行路径，不能替代配对长测。

- 多轮输出吞吐按各轮输出词元数之和除以各轮客户端耗时之和计算，排除服务启动和离线评分。FS、HLE 统计完整客户端执行时间。MMLU-Pro 统计首个请求提交至最后一个完成的时间。
- 逐请求计算首词元时间（TTFT）与单词元时间（TPOT），分别报告第九十五百分位数。前者从请求提交计至首个内容词元到达，后者为此后至请求结束的用时除以剩余词元数。只有一个输出词元的请求不计算 TPOT。
- 逐轮报告各项得分及未解析数。原始工作目录含受限输入、回答和判分记录，仅在本地保存。
