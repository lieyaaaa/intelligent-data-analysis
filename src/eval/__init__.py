"""评测层：数据集适配器、指标、跑批。"""

from src.eval.metrics import aggregate, compare_results
from src.eval.ocg_dataset import DatasetAdapter, EvalQuestion, OCGDataset
from src.eval.runner import run_ocg

__all__ = ["aggregate", "compare_results", "DatasetAdapter", "EvalQuestion", "OCGDataset", "run_ocg"]
