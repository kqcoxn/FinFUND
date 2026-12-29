# FinFUND

**多源证据驱动的财务问答检索增强生成方法**

FinFUND（Financial Question Answering via Fusion of Unstructured and Numerical Data）围绕问题需求组织文本与数值证据，通过显式事实绑定衔接证据使用与任务求解，支持财报数值问答、表文混合问答、高校制度问答及长文档问答。本仓库提供 FinFUND 方法代码、九类对比方法复现代码、离线评测脚本与自建高校财务问答数据集，通过 OpenAI 兼容 API 调用模型。

## 使用入口

- [FinFUND 安装与运行](method/README.md)：环境安装、API 配置、数据路径和运行命令。
- [九类对比方法](baselines/README.md)：九类比较方法的统一配置与运行入口。
- [离线评测](evaluation/README.md)：结果评分与配对检验脚本。
- [输出与状态](docs/interfaces.md)：逐题结果、处理状态和请求回执。
- [同题输出示例](docs/examples.md)：代表性题目的原始输出与评分示例。

## 数据

| 数据集 | 获取方式 |
| --- | --- |
| [FinQA](https://github.com/czyssrs/FinQA) | 从官方仓库自行获取，通过 `data_path` 指定 JSON 文件 |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA) | 从官方仓库自行获取，通过 `data_path` 指定 JSON 文件 |
| [高校财务问答](university-dataset/README.md) | 随仓库提供，包含 86 篇材料、349 道问答及证据标注 |
| [MultiFieldQA-zh](https://github.com/THUDM/LongBench) | 从官方仓库自行获取，通过 `data_path` 指定 JSONL/JSON 文件 |

FinQA、TAT-QA 与 MultiFieldQA-zh 不随仓库分发，也不自动下载。原论文、具体数据文件和所需格式见[数据获取与格式](docs/data.md)。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| [method](method/README.md) | 方法代码、配置、运行入口与离线测试 |
| [baselines](baselines/README.md) | 九类对比方法代码、配置、运行入口与离线测试 |
| [evaluation](evaluation/README.md) | 离线评测与统计检验脚本 |
| [university-dataset](university-dataset/README.md) | 高校财务材料、问答与数据说明 |
| [docs](docs/README.md) | 数据获取、文件格式与输出说明 |
