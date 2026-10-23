"""工具集：query_data / visualize_data / detect_anomaly / query_knowledge。

每个模块同时导出：
- ``*_impl``          ：纯函数实现（脱离 LangChain，方便单元测试）
- ``make_*_tool``     ：工厂函数，把工具绑定到某个 Dataset / KnowledgeBase
- ``*``               ：``make_*_tool`` 的别名，语义化调用
- 统一返回类型 ``ToolOutcome``（见 ``base.py``）
"""

from src.tools.base import SimpleTool, ToolOutcome, make_tool, tool_output_to_text
from src.tools.detect_anomaly import (
    detect_anomaly,
    detect_anomaly_impl,
    detect_iqr,
    detect_jump,
    detect_zscore,
    make_detect_anomaly_tool,
)
from src.tools.query_data import (
    build_degraded_table,
    make_query_data_tool,
    query_data,
    query_data_impl,
    render_result,
)
from src.tools.query_knowledge import (
    make_query_knowledge_tool,
    query_knowledge,
    query_knowledge_impl,
)
from src.tools.sandbox import SandboxError, SandboxResult, is_safe, run_pandas_code, validate_code
from src.tools.visualize_data import (
    build_fallback_charts,
    make_visualize_data_tool,
    visualize_data,
    visualize_data_impl,
)

__all__ = [
    # 基类
    "ToolOutcome",
    "SimpleTool",
    "make_tool",
    "tool_output_to_text",
    # query_data
    "query_data",
    "query_data_impl",
    "make_query_data_tool",
    "build_degraded_table",
    "render_result",
    # visualize_data
    "visualize_data",
    "visualize_data_impl",
    "make_visualize_data_tool",
    "build_fallback_charts",
    # detect_anomaly
    "detect_anomaly",
    "detect_anomaly_impl",
    "make_detect_anomaly_tool",
    "detect_iqr",
    "detect_zscore",
    "detect_jump",
    # query_knowledge
    "query_knowledge",
    "query_knowledge_impl",
    "make_query_knowledge_tool",
    # sandbox
    "run_pandas_code",
    "SandboxResult",
    "SandboxError",
    "validate_code",
    "is_safe",
]
