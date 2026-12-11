"""数据层：文件加载、Schema 推断、多租户会话存储。"""

from src.data.loader import (
    DataLoadError,
    Dataset,
    DatasetRegistry,
    classify_series,
    get_registry,
    infer_schema,
    is_text_series,
    load_dataframe,
    normalize_dataframe,
    schema_to_prompt,
)
from src.data.session_store import (
    ChatMessage,
    SessionRecord,
    SessionStore,
    SessionSummary,
    get_session_store,
)

__all__ = [
    "DataLoadError",
    "Dataset",
    "DatasetRegistry",
    "classify_series",
    "get_registry",
    "infer_schema",
    "is_text_series",
    "load_dataframe",
    "normalize_dataframe",
    "schema_to_prompt",
    "ChatMessage",
    "SessionRecord",
    "SessionStore",
    "SessionSummary",
    "get_session_store",
]
