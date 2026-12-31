# vSpec 0.15.3.post1 的 r11 测试结果

本目录汇总 MMLU-Pro、FrontierScience 和 HLE-Verified 的配对数据及安装验证。各项结果按实际运行的安装包区分。

## 配对长测

以下数据来自[原始测试提交](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/0d595aa8425cb4b1d31ebc2762fee3f1d574ad65)，安装包版本、SHA-256 和各轮收据摘要见 [results.json](results.json)。与 [post1 安装验证提交](https://github.com/vLLM-HUST/vllm-hust-vSpec/commit/c850fe86b1c28e3b0e764e5b6e7fe23d82387f41) 对照，插件目录下的 299 个文件仅版本号和扩展清单不同。长测没有在改版后的 wheel 上重跑。

两张 Ascend 910B2 运行 Qwen3.5-35B-A3B，TP2、BF16。vSpec 从 6 步起始，在 2、4、6、8 步间自适应选择。对照为同卡原生 MTP 固定深度实验。r11 冻结版 B1 默认 MTP2，此处按实验深度调整了计算图。

| 数据集 | 每轮题数 | vSpec | MTP4 | MTP6 | MTP8 | vSpec / 最快原生 |
|---|---:|---:|---:|---:|---:|---:|
| MMLU-Pro | 200 | 1835.61 | 1587.84 | 1542.56 | 1411.46 | 1.156× |
| FrontierScience | 160 | 1288.24 | 1136.27 | 1052.89 | 1080.04 | 1.134× |
| HLE-Verified 纯文本 | 177 | 1475.18 | 1222.62 | 1206.99 | 1221.47 | 1.207× |

吞吐单位为输出 token/s。各配置按总输出词元数除以各轮客户端耗时之和，排除启动和离线评分。MMLU-Pro 四组各测两轮，另外两套题的 vSpec 和 MTP4 各测两轮，MTP6、8 各测一轮。每轮复用相同题单，输出长度随自然停止或长度上限而变。倍率仅说明输出吞吐变化。

| 评分项 | vSpec | MTP4 | MTP6 | MTP8 |
|---|---:|---:|---:|---:|
| MMLU-Pro 答对 /200 | 147、148 | 150、142 | 146、149 | 156、145 |
| FrontierScience 竞赛答对 /100 | 66、60 | 60、57 | 65 | 64 |
| FrontierScience 研究达标 /60 | 3、3 | 3、5 | 2 | 3 |
| HLE-Verified 纯文本答对 /177 | 44、52 | 54、41 | 53 | 51 |

- FrontierScience 由原生 MTP2 离线判分，研究题达到 7/10 计为达标。冻结规则将未解析评分保留在分母内，计为未成功。各轮未解析 3 至 9 条，分轨数量见 `score`。
- r11 禁用图像输入，HLE 从 200 题中排除 23 道含图题，保留 64 道 Gold 和 113 道 Revision。原生 MTP4 评分。vSpec 首轮有一道 Gold 题超过 1024 词元评分上限，主测确认 44 题正确，1 题未决。保留求解结果，用原始评分提示词、JSON Schema 及 8192 词元上限补判为错，单列于 `supplemental_check`。两轮中 vSpec 与 MTP4 的得分高低次序反转，无法据此认定质量无损。
- 相比同轮 MTP4，HLE 的 P95 首词元延迟增加 6.1% 和 17.4%，P95 单词元延迟下降 1.9% 和 3.5%。MMLU-Pro 的首词元时间包含客户端排队，延迟只作同数据集对照。

## 核验

[results.json](results.json) 包含运行版本、测试参数、20 组长测和 13 组短测的吞吐、延迟、评分及收据哈希。短测不计入长测汇总，FrontierScience 与 HLE 短测未评分。MMLU-Pro 于 2026-12-24 运行，另外两项于 2026-12-29 重新安装相同 wheel 后运行。复用系统包、驱动及模型权重，后续服务复用本轮 Triton 缓存，未验证从空白容器联网安装和完全冷启动。

在本目录执行 `python3 verify_summary.py` 可离线校验 JSON 文件摘要、题数、评分分母并复算吞吐及倍率。该命令无需 NPU。原始收据哈希用于持有原件时比对，文件中不含题干、图像、请求或回答正文。
