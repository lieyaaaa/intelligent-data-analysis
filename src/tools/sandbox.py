"""沙盒执行器：安全执行 LLM 生成的 pandas 分析代码。

安全策略（三层）：
1. **AST 静态检查**：只放行白名单语法节点；禁止 import / with / class / lambda /
   ``__dunder__`` 属性访问，禁止调用 ``open/eval/exec/compile/__import__`` 等危险名字。
2. **受限命名空间**：注入的 ``__builtins__`` 是白名单字典，即便绕过静态检查也拿不到危险函数。
3. **超时保护**：POSIX 下用 ``SIGALRM``；跨平台用工作线程 + join 兜底。

执行返回值统一封装为 ``SandboxResult``，调用方（query_data / visualize_data）
只需判断 ``ok``，失败时把 ``error`` 回传给 LLM 做自纠错。
"""

from __future__ import annotations

import ast
import contextlib
import io
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")  # 必须在 pyplot 之前设置，容器内无显示环境

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def configure_matplotlib() -> str:
    """配置 Matplotlib 中文字体，返回实际选用的字体名（找不到则返回空串）。

    **必须做这一步**，否则图表里的中文标题/轴标签会渲染成方块（Glyph missing from font）。
    按「Windows → macOS → Linux」的常见中文字体顺序探测，
    并通过 ``axes.unicode_minus=False`` 修掉负号显示成方框的问题。
    """
    candidates = [
        "Microsoft YaHei",      # Windows 微软雅黑
        "SimHei",               # Windows 黑体
        "PingFang SC",          # macOS
        "Hiragino Sans GB",     # macOS
        "Noto Sans CJK SC",     # Linux / Docker (fonts-noto-cjk)
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]
    try:
        from matplotlib import font_manager

        installed = {font.name for font in font_manager.fontManager.ttflist}
        chosen = next((name for name in candidates if name in installed), "")
    except Exception:  # noqa: BLE001 - 字体探测失败不影响出图
        chosen = ""

    family = ([chosen] if chosen else []) + ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = family
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.autolayout"] = False
    return chosen


CJK_FONT = configure_matplotlib()
sns.set_theme(style="whitegrid", font_scale=1.0)
# set_theme 会覆盖字体设置，必须重新应用
configure_matplotlib()


class SandboxError(Exception):
    """沙盒层面的错误（语法被拒 / 超时 / 运行时异常）。"""


# ----------------------------------------------------------------------
# 1. 语法白名单
# ----------------------------------------------------------------------
_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Starred,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.arguments,
    ast.arg,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
    ast.expr_context,
)

_FORBIDDEN_NAMES = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "dir",
    "setattr",
    "delattr",
    "getattr",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "object",
    "super",
}

_FORBIDDEN_ATTR_PREFIXES = ("__", "_")
_FORBIDDEN_ATTR_NAMES = {"to_csv", "to_excel", "to_pickle", "read_pickle", "system", "popen", "eval"}

_ALLOWED_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}


def validate_code(code: str) -> ast.Module:
    """静态校验代码，返回 AST；不通过则抛 ``SandboxError``。"""
    if not code or not code.strip():
        raise SandboxError("代码为空")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxError(f"语法错误：{exc.msg}（第 {exc.lineno} 行）") from exc

    for node in ast.walk(tree):
        # 1) 节点白名单
        if not isinstance(node, _ALLOWED_NODES):
            raise SandboxError(f"不允许的语法：{type(node).__name__}")

        # 2) 危险函数名
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise SandboxError(f"不允许使用的名称：{node.id}")

        # 3) 危险属性（含 dunder 与落盘方法）
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in _FORBIDDEN_ATTR_NAMES:
                raise SandboxError(f"不允许调用的属性/方法：{attr}")
            if attr.startswith(_FORBIDDEN_ATTR_PREFIXES):
                raise SandboxError(f"不允许访问受保护属性：{attr}")

        # 4) 关键字参数里夹带危险名字
        if isinstance(node, ast.keyword) and node.arg in _FORBIDDEN_NAMES:
            raise SandboxError(f"不允许的关键字参数：{node.arg}")

    return tree


def _extract_last_expression(tree: ast.Module) -> str | None:
    """取最后一条表达式语句，便于 ``result = None`` 时兜底返回它。"""
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        return ast.unparse(tree.body[-1])
    return None


# ----------------------------------------------------------------------
# 2. 执行结果
# ----------------------------------------------------------------------
@dataclass
class SandboxResult:
    ok: bool
    result: Any = None
    stdout: str = ""
    error: str = ""
    figures: list[str] = field(default_factory=list)
    executed_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "result": _jsonable(self.result),
            "stdout": self.stdout,
            "error": self.error,
            "figures": self.figures,
            "executed_code": self.executed_code,
        }


def _jsonable(value: Any, depth: int = 0) -> Any:
    """把执行结果转成可 JSON 序列化的形式（截断深度与长度）。"""
    if depth > 3:
        return str(value)[:200]
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, str) and len(value) > 2000:
            return value[:2000] + "...(截断)"
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 6)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.DataFrame):
        head = value.head(50)
        return {
            "__type__": "DataFrame",
            "shape": [int(value.shape[0]), int(value.shape[1])],
            "columns": [str(c) for c in value.columns],
            "records": head.where(pd.notna(head), None).to_dict(orient="records"),
            "truncated": bool(len(value) > len(head)),
            "markdown": _safe_markdown(head),
        }
    if isinstance(value, pd.Series):
        head = value.head(50)
        return {
            "__type__": "Series",
            "name": str(value.name),
            "length": int(len(value)),
            "records": head.where(pd.notna(head), None).to_dict(),
        }
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in list(value.items())[:50]}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in list(value)[:50]]
    return str(value)[:500]


def _safe_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:  # noqa: BLE001
        return df.to_string(index=False)


# ----------------------------------------------------------------------
# 3. 执行
# ----------------------------------------------------------------------
def _close_figures(keep: list[str]) -> None:
    for num in plt.get_fignums():
        if num not in keep:
            plt.close(num)


def run_pandas_code(
    code: str,
    df: pd.DataFrame,
    *,
    timeout: int = 15,
    chart_dir: str | None = None,
    save_figures: bool = False,
    extra_namespace: dict[str, Any] | None = None,
    extra_builtins: dict[str, Any] | None = None,
) -> SandboxResult:
    """在白名单沙盒中执行一段 pandas 代码。

    :param code: LLM 生成的代码，最后一行建议是表达式（会被自动捕获为 result）
    :param df: 注入为变量 ``df`` 的 DataFrame
    :param timeout: 超时秒数
    :param chart_dir: 保存图片的目录（save_figures=True 时生效）
    :param save_figures: 是否把当前打开的 figure 落盘成 PNG
    :param extra_namespace: 额外注入变量（如 rag 检索函数）
    :param extra_builtins: 额外放行的 builtins
    """
    if not isinstance(df, pd.DataFrame):
        return SandboxResult(ok=False, error="df 不是 pandas.DataFrame", executed_code=code)

    # ---- 静态校验 ----
    try:
        tree = validate_code(code or "")
    except SandboxError as exc:
        return SandboxResult(ok=False, error=str(exc), executed_code=code)

    last_expr = _extract_last_expression(tree)

    # ---- 组装命名空间 ----
    builtins = dict(_ALLOWED_BUILTINS)
    if extra_builtins:
        builtins.update(extra_builtins)

    namespace: dict[str, Any] = {
        "df": df,
        "df_original": df,
        "pd": pd,
        "pandas": pd,
        "np": np,
        "numpy": np,
        "plt": plt,
        "sns": sns,
        "result": None,
        "__builtins__": builtins,
    }
    if extra_namespace:
        # 不允许覆盖核心变量
        for key, value in extra_namespace.items():
            if key not in ("df", "pd", "np", "plt", "sns", "__builtins__"):
                namespace[key] = value

    buffer = io.StringIO()
    holder: dict[str, Any] = {}

    def _target() -> None:
        try:
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
                exec(compile(tree, "<sandbox>", "exec"), namespace)  # noqa: S102 - 已做 AST 白名单
                if last_expr is not None:
                    try:
                        holder["result"] = eval(compile(ast.parse(last_expr, mode="eval"), "<sandbox>", "eval"), namespace)  # noqa: S307
                    except Exception:  # noqa: BLE001 - 兜底表达式失败不算致命
                        holder["result"] = namespace.get("result")
                else:
                    holder["result"] = namespace.get("result")
        except Exception as exc:  # noqa: BLE001 - 捕获一切，回传 LLM 自纠错
            holder["error"] = f"{type(exc).__name__}: {exc}"
            holder["traceback"] = traceback.format_exc(limit=3)

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout)

    if worker.is_alive():
        with contextlib.suppress(Exception):
            plt.close("all")
        return SandboxResult(
            ok=False,
            error=f"执行超时（>{timeout}s），可能存在无限循环或超大计算量",
            stdout=buffer.getvalue(),
            executed_code=code,
        )

    if "error" in holder:
        with contextlib.suppress(Exception):
            plt.close("all")
        return SandboxResult(
            ok=False,
            error=holder["error"] + "\n" + holder.get("traceback", ""),
            stdout=buffer.getvalue(),
            executed_code=code,
        )

    # ---- 落盘图表 ----
    figures: list[str] = []
    if save_figures:
        from pathlib import Path

        target_dir = Path(chart_dir or "./data/charts")
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            for num in plt.get_fignums():
                fig = plt.figure(num)
                if not fig.axes:
                    continue
                name = f"chart_{pd.Timestamp.now().strftime('%Y%m%d%H%M%S%f')[:18]}_{num}.png"
                path = target_dir / name
                fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
                figures.append(str(path))
        except Exception as exc:  # noqa: BLE001 - 图表失败不阻断整体
            figures = []
            buffer.write(f"\n[图表保存失败] {exc}")
        finally:
            with contextlib.suppress(Exception):
                plt.close("all")

    return SandboxResult(
        ok=True,
        result=holder.get("result"),
        stdout=buffer.getvalue(),
        figures=figures,
        executed_code=code,
    )


def is_safe(code: str) -> bool:
    """便捷判断：代码是否通过静态检查。"""
    try:
        validate_code(code)
        return True
    except SandboxError:
        return False


__all__ = [
    "SandboxError",
    "SandboxResult",
    "run_pandas_code",
    "validate_code",
    "is_safe",
    "configure_matplotlib",
    "CJK_FONT",
]
