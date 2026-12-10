# 离线评测

本目录提供针对 `method/` 与 `baselines/` 运行输出目录的离线评分与配对检验脚本。

## 指标评分

```powershell
uv run --project method python evaluation/score.py `
  --dataset finqa `
  --run-dir method/outputs/run-id `
  --data-path D:/datasets/FinQA/dataset/test.json `
  --out-dir evaluation/outputs/finqa
```

输出目录包含汇总指标 `summary.json` 与逐题得分 `scored.json`。

## 配对检验

通过 JSON 配置指定对照文件列表后执行：

```powershell
uv run --project method python evaluation/paired_stats.py `
  --config paired_config.json `
  --out evaluation/outputs/paired_stats.json
```
