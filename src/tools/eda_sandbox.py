"""子进程隔离的 pandas EDA 沙盒（可选旁路，主链路为只读 SQL）。

修复旧版阻断缺陷：
- D-01 越权读写：AST 白名单 + 受限 builtins，并把 ``to_csv/to_excel/read_csv/
  savetxt/savefig/loadtxt`` 等 IO 方法列入禁用名单；DataFrame 以只读副本传入；
- D-02 超时不可终止：代码在独立子进程执行，超时由父进程 ``terminate()`` 强杀，
  不再留下失控线程。

取舍：Windows 没有 POSIX rlimit/cgroup，内存上限只能软约束（见 KNOWN_ISSUES）；
CPU/内存硬隔离需部署到 Linux 子进程容器。
"""

from __future__ import annotations

import ast
import io
import multiprocessing as mp
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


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


_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.Name, ast.Load, ast.Store, ast.Del, ast.Constant,
    ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.comprehension,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Call, ast.keyword, ast.Attribute, ast.Subscript, ast.Slice, ast.Starred,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass,
    ast.arguments, ast.arg, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context,
)

_FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input", "globals", "locals",
    "vars", "dir", "setattr", "delattr", "getattr", "breakpoint", "exit", "quit",
    "help", "memoryview", "object", "super", "print",
}

_FORBIDDEN_ATTR_NAMES = {
    "to_csv", "to_excel", "to_pickle", "read_csv", "read_excel", "read_pickle",
    "savetxt", "loadtxt", "savefig", "system", "popen", "eval", "exec", "remove",
    "unlink", "rmdir", "mkdir", "rename",
}

_ALLOWED_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float, "format": format,
    "frozenset": frozenset, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "pow": pow, "range": range,
    "repr": repr, "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
    "True": True, "False": False, "None": None,
}


class SandboxError(Exception):
    pass


def validate_code(code: str) -> ast.Module:
    if not code or not code.strip():
        raise SandboxError("代码为空")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxError(f"语法错误：{exc.msg}（第 {exc.lineno} 行）") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise SandboxError(f"不允许的语法：{type(node).__name__}")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise SandboxError(f"不允许使用的名称：{node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTR_NAMES:
                raise SandboxError(f"不允许调用的方法：{node.attr}")
            if node.attr.startswith("__"):
                raise SandboxError(f"不允许访问受保护属性：{node.attr}")
    return tree


def _jsonable(value: Any, depth: int = 0) -> Any:
    if depth > 3:
        return str(value)[:200]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value[:2000] if isinstance(value, str) and len(value) > 2000 else value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round(float(value), 6)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.DataFrame):
        head = value.head(50)
        return {"__type__": "DataFrame", "shape": list(value.shape), "columns": [str(c) for c in value.columns],
                "records": head.where(pd.notna(head), None).to_dict(orient="records")}
    if isinstance(value, pd.Series):
        return {"__type__": "Series", "name": str(value.name), "records": value.head(50).to_dict()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in list(value.items())[:50]}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in list(value)[:50]]
    return str(value)[:500]


def _worker(queue: "mp.Queue", code: str, df_payload: dict[str, Any]) -> None:
    """子进程入口（必须顶层可 pickle）。"""
    buffer = io.StringIO()
    holder: dict[str, Any] = {}
    try:
        df = pd.DataFrame(df_payload["records"], columns=df_payload["columns"])
        namespace: dict[str, Any] = {
            "df": df.copy(),
            "pd": pd, "np": np, "result": None,
            "__builtins__": dict(_ALLOWED_BUILTINS),
        }
        import contextlib

        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            exec(compile(ast.parse(code, mode="exec"), "<sandbox>", "exec"), namespace)  # noqa: S102
            holder["result"] = namespace.get("result")
        queue.put({"ok": True, "result": _jsonable(holder.get("result")), "stdout": buffer.getvalue()})
    except Exception as exc:  # noqa: BLE001
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=3), "stdout": buffer.getvalue()})


def run_pandas_code(
    code: str,
    df: pd.DataFrame,
    *,
    timeout: int = 15,
    chart_dir: str | None = None,
) -> SandboxResult:
    """在子进程中执行受限 pandas 代码，超时强杀。"""
    if not isinstance(df, pd.DataFrame):
        return SandboxResult(ok=False, error="df 不是 pandas.DataFrame", executed_code=code)
    try:
        validate_code(code or "")
    except SandboxError as exc:
        return SandboxResult(ok=False, error=str(exc), executed_code=code)

    records = df.head(500).where(pd.notna(df.head(500)), None).to_dict(orient="records")
    payload = {"columns": [str(c) for c in df.columns], "records": records}

    ctx = mp.get_context("spawn")
    queue: "mp.Queue" = ctx.Queue()
    process = ctx.Process(target=_worker, args=(queue, code, payload), daemon=True)
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join(2)
        if process.is_alive():
            process.kill()
        return SandboxResult(ok=False, error=f"执行超时（>{timeout}s），已强制终止子进程", executed_code=code)

    outcome = queue.get_nowait() if not queue.empty() else {"ok": False, "error": "子进程无返回"}
    if not outcome.get("ok"):
        return SandboxResult(
            ok=False,
            error=outcome.get("error", "未知错误") + "\n" + outcome.get("traceback", ""),
            stdout=outcome.get("stdout", ""),
            executed_code=code,
        )
    return SandboxResult(ok=True, result=outcome.get("result"), stdout=outcome.get("stdout", ""), executed_code=code)


def is_safe(code: str) -> bool:
    try:
        validate_code(code)
        return True
    except SandboxError:
        return False
