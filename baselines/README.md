# 运行对比方法

本目录提供九类比较方法的统一运行入口，沿用 `method` 目录的 Python 环境依赖，通过 OpenAI 兼容 API 调用生成模型与嵌入服务。

## 方法列表

| 方法标识 | 方法名称 |
| --- | --- |
| `closed` | 闭卷问答 |
| `fullcontext` | 全文直答 |
| `bm25` | BM25 |
| `dense` | Dense |
| `dos` | DOS-RAG |
| `pot` | PoT |
| `fincards` | FinCARDS |
| `finlongdocagent` | FinLongDocAgent |
| `lightrag` | LightRAG |

## 安装与运行

在仓库根目录执行：

```powershell
uv sync --project method
Copy-Item baselines/config.example.json baselines/config.local.json
```

先按[数据获取说明](../docs/data.md)准备公开数据集并在配置中填写 `dataset`、`method` 与 `data_path`，在 `api.base_url` 与 `api.model` 中填写生成服务地址与模型标识。密钥从 `api_key_env` 指定的环境变量读取，不写入配置文件。

```powershell
$env:FINFUND_API_KEY = "你的API密钥"
uv run --project method python baselines/run.py --config baselines/config.local.json --method bm25 --dataset finqa --dry-run
uv run --project method python baselines/run.py --config baselines/config.local.json --method bm25 --dataset finqa --limit 1
```

需要向量嵌入的方法（`dense`、`dos`、`finlongdocagent`、`lightrag`）通过配置中的 `embedding` 字段调用 OpenAI 兼容 `/embeddings` 服务。

## 配置

| 配置 | 用途 |
| --- | --- |
| `dataset` | `finqa`、`tatqa`、`university` 或 `multifieldqa_zh` |
| `method` | 上表所列的比较方法标识 |
| `data_path`、`corpus_path` | 数据与材料库路径；高校问答省略或留空时使用仓库内文件 |
| `limit`、`offset`、`output_dir` | 问题范围与结果目录 |
| `api.*` | 生成模型服务地址、模型标识、密钥环境变量与生成参数 |
| `embedding.*` | 嵌入模型服务地址、模型标识与密钥环境变量 |
| `runtime.*` | 分词器、证据预算等通用运行参数 |

## 输出

每次运行在 `output_dir` 下创建独立目录，包含 `run.json`、逐题 `00000/answer.json`、各阶段请求回执与 `summary.json`，字段与状态定义见[输出与状态](../docs/interfaces.md)。格式异常、截断与弃答均原样保留，不执行基于答案质量的重试。

## 离线检查

```powershell
uv run --project method python -m unittest discover -s baselines/tests -v
```
