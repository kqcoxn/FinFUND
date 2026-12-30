# 同题原始输出与评分示例

本页提供 FinQA 与 TAT-QA 测试集上若干同题原始模型输出与评分对照（包含成功例与小模型边界失败例）。全部记录均直接取自统一实验配置（启用推理模式、`max_output_tokens=2048`、`temperature=0`、`seed=42`，不执行基于答案质量的重试，截断与异常均计入完整分母）下的真实运行日志，评分程序见 [evaluation/metrics.py](../evaluation/metrics.py)，受限程序执行器见 [method/finfund/executor.py](../method/finfund/executor.py)。

## 示例 1：FinQA / Qwen3-1.7B — `UAA/2016/page_42.pdf-2`

- **问题**：`what is the debt-to-asset ratio?`
- **参考答案**：`0.22429`

| 方法 | 模型原始输出 `content` | 溯源引用 | 解析值 | EM / Tol. | 评分说明 |
| --- | --- | :---: | :---: | :---: | --- |
| 全文直答 | `{ "answer": "0.2243" }` | — | `0.2243` | `0` / `1` | 心算仅留 4 位小数，五位规约 EM 判错、Tol. 判对 |
| PoT | `The debt-to-asset ratio is calculated by dividing total debt by total assets. From the tables, total debt for 2016 is $817,388 thousand, and total assets are $3,644,331 thousand. \n\n```python\nanswer = 817388 / 3644331\n```` | — | `0.22429027` | `1` / `1` | 外部 Python 解释器精确计算 |
| FinFUND | `{ "program": "answer = 817388 / 3644331" }` | `S5, S6` | `0.22429027` | `1` / `1` | 来源成员校验通过并由 Decimal 执行器精确求值 |

## 示例 2：FinQA / Qwen3-1.7B — `DISCA/2014/page_64.pdf-1`

- **问题**：`what was the percentage cumulative total shareholder return on disca common stock for the five year period ended december 31 , 2014?`
- **参考答案**：`1.2465`

| 方法 | 模型原始输出 `content` | 溯源引用 | 解析值 | EM / Tol. | 评分说明 |
| --- | --- | :---: | :---: | :---: | --- |
| 全文直答 | `""`（`finish_reason="length"`） | — | `None` | `0` / `0` | 推理链耗尽 2048 token 预算截断，原样计入分母 |
| PoT | ```` ```python\nanswer = (224.65 - 100) / 100 * 100\n``` ```` | — | `124.65` | `0` / `0` | 自由脚本额外乘以 100，与比例小数口径不符 |
| FinFUND | `{ "program": "answer = pct(224.65 / 100 - 1)" }` | `S12` | `1.2465` | `1` / `1` | 受限 `pct` 算子按比例小数规约输出 |

## 示例 3：FinQA / Qwen3-1.7B — `MKTX/2004/page_99.pdf-3`

- **问题**：`in 2004 and 2003 , what were the total shares of common stock that were issued to employees?`
- **参考答案**：`3876875`

| 方法 | 模型原始输出 `content` | 溯源引用 | 解析值 | EM / Tol. | 评分说明 |
| --- | --- | :---: | :---: | :---: | --- |
| 全文直答 | `{ "answer": "unknown" }` | — | `unknown` | `0` / `0` | 未整合两年股数，直接弃答 |
| PoT | `The total shares of common stock issued to employees in 2004 were 1939734 shares, and in 2003, they were 1937141 shares.  \n\n```python\nanswer = (1939734, 1937141)\n```` | — | `None` | `0` / `0` | 自由脚本返回二元组而非单值，解析失败 |
| FinFUND | `{ "program": "answer = 1939734 + 1937141" }` | `S13` | `3876875` | `1` / `1` | 来源校验通过并求得单值总和 |

## 示例 4：TAT-QA / DeepSeek-V4.1-Flash — `4de9657dd64c1dc1537eae71320fd4b8`

- **问题**：`What is the difference between the Restructuring costs and other reserves in fiscal year 2019 and 2018?`
- **参考答案**：`643`（`scale=""`）

| 方法 | 模型原始输出 `content` | 溯源引用 | 解析值 / Scale | EM / F1 / Scale | 评分说明 |
| --- | --- | :---: | :---: | :---: | --- |
| 全文直答 | `{"answer":"643","scale":"thousand"}` | — | `643` / `thousand` | `0` / `0` / `0` | 数值正确但多附了 `thousand` 尺度 |
| PoT | ```` ```python\nrestructuring_2019 = 17845\nrestructuring_2018 = 17202\n\ndifference = restructuring_2019 - restructuring_2018\n\nanswer = difference\nscale = "thousand"\n``` ```` | — | `643` / `thousand` | `0` / `0` / `0` | 自由脚本同样误设 `scale="thousand"` |
| FinFUND | `{"program":"a = src(\"S7\",\"17,845\")\nb = src(\"S7\",\"17,202\")\nanswer = a - b","scale":""}` | `S7` | `643` / `""` | `1` / `1` / `1` | 绑定 `S7` 原值求差并保持空尺度，三项均正确 |

## 示例 5（边界失败例）：TAT-QA / Qwen3-1.7B — `414b4ef29d5fb8114a86f0d8a33ddace`

- **问题**：`What was the research and development expense in 2019?`
- **参考答案**：`["6,577"]`（`scale="million"`）

| 方法 | 模型原始输出 `content` | 溯源引用 | 解析值 / Scale | EM / F1 / Scale | 评分说明 |
| --- | --- | :---: | :---: | :---: | --- |
| 全文直答 | `{ "answer": "6577", "scale": "million" }` | — | `6577` / `million` | `1` / `1` / `1` | 直接抽取答案与 `million` 尺度 |
| PoT | ```` ```python\nanswer = 6577\nscale = "thousand"\n``` ```` | — | `6577` / `thousand` | `0` / `0` / `0` | 尺度误判为 `thousand` |
| FinFUND | `{ "program": "answer = src(\"S2\",\"6,577\")", "scale": "" }` | `S2` | `6577` / `""` | `0` / `0` / `0` | 1.7B 小模型正确绑定了 `S2` 中的原值，但未同步填写顶层 `scale="million"`，反映小模型在单片段抽取中兼顾程序与尺度双字段的边界 |
