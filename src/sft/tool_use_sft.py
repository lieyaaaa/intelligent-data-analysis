"""Tool-use SFT 脚本骨架（预留，本轮不训练）。

目的：为后续把本地 Qwen2.5 做工具调用微调预留数据格式、转换流程与训练入口占位。
**当前不引入 torch / transformers / peft 等训练依赖**；``train`` 入口只给出 TODO 与
所需超参结构，避免拖慢本地运行、挤占显存。

数据约定（JSONL，每行一条样本）::

    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "问题"},
        {"role": "assistant", "tool_calls": [{"name": "profile_table", "arguments": {"table": "..."}}]},
        {"role": "tool", "tool_name": "profile_table", "content": "工具返回摘要"},
        {"role": "assistant", "content": "结论"}
      ],
      "tools": [ {"name": "...", "description": "...", "inputSchema": {...}} ],
      "meta": {"tenant": "default", "engine": "duckdb", "source": "ocg120"}
    }

后续落地步骤见 ``src/sft/README.md``。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


@dataclass
class SFTExample:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_jsonl(self) -> dict[str, Any]:
        return {"messages": self.messages, "tools": self.tools, "meta": self.meta}


def conversation_to_example(
    question: str,
    tool_traces: list[dict[str, Any]],
    final_answer: str,
    tools: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> SFTExample:
    """把一轮 Agent 对话轨迹转成 SFT 样本。

    :param question: 用户问题
    :param tool_traces: 每步工具调用：``{name, arguments, summary, content}``
    :param final_answer: 助手最终结论
    :param tools: 该样本可见的工具清单（来自注册表 schema）
    """
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    for trace in tool_traces:
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {"name": trace["name"], "arguments": trace.get("arguments", {})}
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_name": trace["name"],
                "content": str(trace.get("content", trace.get("summary", "")))[:2000],
            }
        )
    messages.append({"role": "assistant", "content": final_answer})
    return SFTExample(messages=messages, tools=tools or [], meta=meta or {})


def write_jsonl(examples: Iterable[SFTExample], output_path: str | Path) -> int:
    """把样本落为 JSONL；返回写入条数。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_jsonl(), ensure_ascii=False) + "\n")
            count += 1
    logger.info("SFT 样本写入 %s，共 %d 条", path, count)
    return count


def load_jsonl(input_path: str | Path) -> list[dict[str, Any]]:
    path = Path(input_path)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


# ----------------------------------------------------------------------
# 训练入口占位：后续接 transformers / peft / TRL 时在此实现。
# ----------------------------------------------------------------------
@dataclass
class TrainConfig:
    model_name: str = "Qwen2.5-7B-Instruct"
    output_dir: str = "./sft_output"
    epochs: int = 3
    batch_size: int = 2
    learning_rate: float = 1e-4
    max_seq_len: int = 2048
    lora_r: int = 8
    lora_alpha: int = 16
    quantization: str = "bnb-4bit"  # 4GB 显存建议 4bit + LoRA


def train(config: TrainConfig, train_jsonl: str | Path, eval_jsonl: str | Path | None = None) -> None:
    """训练占位。TODO: 接入 SFT 微调（见 README 落地步骤）。"""
    raise NotImplementedError(
        "Tool-use SFT 训练为预留扩展：当前不安装训练依赖。"
        "请按 src/sft/README.md 接入 transformers/peft/trl 后实现本函数。"
    )
