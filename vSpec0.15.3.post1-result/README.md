# vSpec 0.15.3.post1 的 r11 测试结果

本目录汇总 MMLU-Pro、FrontierScience 和 HLE-Verified 的配对数据及安装验证。各项结果按实际运行的安装包区分。

## post1 安装短测

2026 年 12 月 31 日在双 Ascend 910B2 上使用 Qwen3.5-35B-A3B、TP2 和 BF16 运行。新建 Python 3.12 虚拟环境，从本地安装包重新安装 r11 和 [vSpec 0.15.3.post1](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/c850fe86b1c28e3b0e764e5b6e7fe23d82387f41)，复用系统包、CANN、驱动及模型权重。三个数据集按表中顺序共用一次服务启动，逐组执行。

| 数据集 | 成功 / 计划 | 输出 token/s | TTFT P95（ms） | TPOT P95（ms） | 触及输出上限 | 步数切换次数 | 评分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMLU-Pro | 36/36 | 1281.02 | 3773.38 | 19.22 | 3 | 13 | 26/36 |
| FrontierScience | 17/17 | 1007.66 | 997.97 | 11.64 | 5 | 26 | 未评分 |
| HLE-Verified | 16/16 | 1063.73 | 928.26 | 16.88 | 9 | 22 | 未评分 |

- 从启动命令到服务启动日志为 22 分 04 秒。使用新编译缓存目录，日志出现 4 次 AOT 编译缓存保存警告。未验证持久化缓存的复用效果。
- 69 个请求均已完成，服务停止前运行和等待请求均为零。退出时两个工作进程超出等待时间，执行器强制结束了它们，API 日志出现 `EngineDeadError`。启动器退出码为零，双卡均已释放。
- 双卡分别通过 49 组一致性检查，确认融合选词算子已加载，目标和草稿模型的专家权重布局均通过校验。控制器从 6 步开始，候选为 2、4、6、8 步。表内切换次数按各组结束时的累计值作差。
- 本次短测用于检查安装、生成及切换。未单独重跑原生基线，FS 和 HLE 未进行离线评分。与下方配对长测的题量、并发和服务状态不同，不能用来推算版本加速比。
- [短测收据摘要](post1-smoke.json)包含每组耗时、输出量、各档选择次数及收据哈希。[复现步骤和单组客户端](https://github.com/vLLM-HUST/vllm-hust-vSpec/tree/a75d6823e200f8a91d0e0093d01ce96b4d7966f4/examples/r11)中提供具体命令。
- 后续的 [Qwen2 EAGLE 兼容修复](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/62563c751378be5bb41248fd85fd1c9f544c0e29) 经另一个新环境安装和启动预检验证。该改动不涉及 Qwen3.5 MTP，本表使用修复前的固定提交。

## 配对长测

以下数据来自[原始测试提交](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/0d595aa8425cb4b1d31ebc2762fee3f1d574ad65)，安装包版本、SHA-256 和各轮收据摘要见 [results.json](results.json)。与 [post1 安装验证提交](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/c850fe86b1c28e3b0e764e5b6e7fe23d82387f41) 对照，插件目录下的 299 个文件仅版本号和扩展清单不同。长测没有在改版后的 wheel 上重跑。

两张 Ascend 910B2 运行 Qwen3.5-35B-A3B，TP2、BF16。vSpec 从 6 步起始，在 2、4、6、8 步间自适应选择。对照为同卡原生 MTP 固定深度实验。r11 冻结版 B1 默认 MTP2，此处按实验深度调整了计算图。

| 数据集 | 每轮题数 | vSpec | MTP4 | MTP6 | MTP8 | vSpec / 最快原生 |
|---|---:|---:|---:|---:|---:|---:|
| MMLU-Pro | 200 | 1835.61 | 1587.84 | 1542.56 | 1411.46 | 1.156× |
| FrontierScience | 160 | 1288.24 | 1136.27 | 1052.89 | 1080.04 | 1.134× |
| HLE-Verified 纯文本 | 177 | 1475.18 | 1222.62 | 1206.99 | 1221.47 | 1.207× |

吞吐单位为输出 token/s。各配置按总输出词元数除以各轮客户端耗时之和，排除启动和离线评分。MMLU-Pro 四组各测两轮，另外两套题的 vSpec 和 MTP4 各测两轮，MTP6、8 各测一轮。每轮复用相同题单，输出长度随自然停止或长度上限而变。倍率仅说明输出吞吐变化。

### 两轮平均 TTFT 和 TPOT

与原生 MTP4 相比，vSpec 在 FrontierScience 和 HLE-Verified 纯文本上的输出吞吐分别提高 13.4% 和 20.7%，但**平均首词元时间（TTFT）分别增加 7.98% 和 8.89%**。首个词元返回后，两套题的平均单词元生成时间（TPOT）分别缩短 10.62% 和 12.53%。

| 数据集 | 指标 | 原生 MTP4 | vSpec | 差值 | 相对变化 |
|---|---|---:|---:|---:|---:|
| FrontierScience | TTFT（ms） | 296.68 | 320.36 | +23.69 | +7.98% |
| FrontierScience | TPOT（ms/token） | 13.94 | 12.46 | -1.48 | -10.62% |
| HLE-Verified 纯文本 | TTFT（ms） | 276.21 | 300.77 | +24.56 | +8.89% |
| HLE-Verified 纯文本 | TPOT（ms/token） | 13.77 | 12.04 | -1.72 | -12.53% |
| MMLU-Pro | TTFT（ms） | 141,231.12 | 130,176.19 | -11,054.93 | -7.83% |
| MMLU-Pro | TPOT（ms/token） | 19.81 | 16.82 | -2.99 | -15.09% |

两项指标均为每轮请求均值的算术平均，每轮权重各占一半。差值为 vSpec 减去 MTP4，相对变化为差值除以 MTP4 的两轮均值。所有计算使用未舍入的数值，最后保留两位小数。正值表示耗时增加，负值表示耗时缩短。

MMLU-Pro 同时提交 200 个请求，TTFT 包含排队时间。FrontierScience 和 HLE-Verified 的客户端并发为 16。延迟仅在同一数据集内比较。

TTFT 从提交请求计至收到首个内容词元。TPOT 为此后至请求结束的用时除以剩余输出词元数。短测表列出的是 P95，下面的长测表列出的是逐轮均值。

<details>
<summary>查看两轮长测的逐轮均值</summary>

| 数据集 | 轮次 | MTP4 TTFT（ms） | vSpec TTFT（ms） | MTP4 TPOT（ms/token） | vSpec TPOT（ms/token） |
|---|---:|---:|---:|---:|---:|
| FrontierScience | 1 | 300.19 | 311.04 | 13.91 | 12.28 |
| FrontierScience | 2 | 293.17 | 329.69 | 13.97 | 12.64 |
| HLE-Verified 纯文本 | 1 | 274.09 | 299.97 | 13.83 | 12.15 |
| HLE-Verified 纯文本 | 2 | 278.34 | 301.57 | 13.71 | 11.93 |
| MMLU-Pro | 1 | 139,657.78 | 128,050.97 | 19.73 | 16.88 |
| MMLU-Pro | 2 | 142,804.46 | 132,301.41 | 19.89 | 16.77 |

数据取自 [results.json](results.json) 中 `stage=full` 的 `ttft_mean_ms` 和 `tpot_mean_ms`。这里仅比较三个数据集都完成两轮长测的 vSpec 和原生 MTP4。

</details>

### 评分与限制

| 评分项 | vSpec | MTP4 | MTP6 | MTP8 |
|---|---:|---:|---:|---:|
| MMLU-Pro 答对 /200 | 147、148 | 150、142 | 146、149 | 156、145 |
| FrontierScience 竞赛答对 /100 | 66、60 | 60、57 | 65 | 64 |
| FrontierScience 研究达标 /60 | 3、3 | 3、5 | 2 | 3 |
| HLE-Verified 纯文本答对 /177 | 44、52 | 54、41 | 53 | 51 |

- FrontierScience 由原生 MTP2 离线判分，研究题达到 7/10 计为达标。冻结规则将未解析评分保留在分母内，计为未成功。各轮未解析 3 至 9 条，分轨数量见 `score`。
- r11 禁用图像输入，HLE 从 200 题中排除 23 道含图题，保留 64 道 Gold 和 113 道 Revision。原生 MTP4 评分。vSpec 首轮有一道 Gold 题超过 1024 词元评分上限，主测确认 44 题正确，1 题未决。保留求解结果，用原始评分提示词、JSON Schema 及 8192 词元上限补判为错，单列于 `supplemental_check`。两轮中 vSpec 与 MTP4 的得分高低次序反转，无法据此认定质量无损。
- 相比同轮 MTP4，HLE 的 P95 首词元延迟增加 6.1% 和 17.4%，P95 单词元延迟下降 1.9% 和 3.5%。

## 核验

[results.json](results.json) 包含运行版本、测试参数、20 组长测和 13 组短测的吞吐、延迟、评分及收据哈希。短测不计入长测汇总，FrontierScience 与 HLE 短测未评分。MMLU-Pro 于 2026-12-24 运行，另外两项于 2026-12-29 重新安装相同 wheel 后运行。复用系统包、驱动及模型权重，后续服务复用本轮 Triton 缓存，未验证从空白容器联网安装和完全冷启动。

在本目录执行 `sha256sum -c SHA256SUMS` 可核对文件。执行 `python3 verify_summary.py` 可离线校验 JSON 文件摘要、题数、评分分母并复算吞吐、倍率以及 TTFT 和 TPOT 的两轮均值与相对变化。该命令无需 NPU。原始收据哈希用于持有原件时比对，文件中不含题干、图像、请求或回答正文。
