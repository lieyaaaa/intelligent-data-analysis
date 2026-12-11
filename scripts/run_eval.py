"""OCG-120 评测跑批 CLI。

用法：
    python scripts/run_eval.py                       # 金标基线（离线）
    python scripts/run_eval.py --mode agent          # Agent 模式（需本地 Qwen 端点）
    python scripts/run_eval.py --limit 20 --output Acceptance/eval_raw.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 保证从仓库根目录运行时可导入 src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.runner import run_ocg  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart Data Agent 评测跑批")
    parser.add_argument("--mode", choices=["ground_truth", "agent"], default="ground_truth")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题（调试用）")
    parser.add_argument("--base-dir", default=".", help="仓库根目录")
    parser.add_argument("--output", default="Acceptance/eval_raw.json", help="原始结果 JSON 路径")
    parser.add_argument("--no-repair", action="store_true", help="关闭失败 SQL 自动修复")
    args = parser.parse_args()

    result = run_ocg(
        args.base_dir,
        mode=args.mode,
        limit=args.limit,
        repair=not args.no_repair,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("=== 评测汇总 ===")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"原始结果已写入：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
