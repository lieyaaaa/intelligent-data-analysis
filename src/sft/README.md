# Tool-use SFT 预留说明

本目录为后续「本地 Qwen2.5 工具调用微调」预留，**本轮不安装训练依赖、不执行训练**。

## 当前已有内容

- `tool_use_sft.py`
  - `conversation_to_example`：把一轮 Agent 轨迹（问题 → 工具调用 → 工具返回 → 结论）转成 SFT 样本；
  - `write_jsonl / load_jsonl`：JSONL 读写；
  - `TrainConfig`：训练超参结构（模型、epochs、LR、LoRA r/alpha、量化方式）；
  - `train`：训练入口占位，调用会抛 `NotImplementedError`。

## 后续落地步骤（需要时再做，属于重资源方案，先评估显存/时间）

1. 采集轨迹：把评测/线上对话的 `outcomes`（工具名、入参、返回摘要、最终结论）导出为 JSONL。
2. 数据清洗：剔除失败轮次、超长返回、越权 SQL；统一 system 提示词与工具 schema。
3. 安装训练依赖（独立环境，不进运行时 `requirements.txt`）：
   `transformers peft trl datasets accelerate bitsandbytes`。
4. 在 `train()` 中接入 TRL `SFTTrainer`，LoRA 微调，4GB 显存建议 4bit 量化 + 小 batch + 梯度累积。
5. 评测：固定 OCG-120 子集对比微调前后执行率/等价率，避免过拟合样本。

## 风险提示

- 全参微调在 4GB 笔记本显存上不可行；仅 LoRA/QLoRA 可行，且训练耗时与内存占用需单独评估。
- SFT 样本必须来自受控、脱敏的对话，避免把客户数据写进训练集。
