"""BinEval: binary questions for interpretable LLM evaluation and self-improvement.

Implementation of "Ask, Don't Judge: Binary Questions for Interpretable LLM
Evaluation and Self-Improvement" (arXiv:2606.27226).
"""

from bineval.core import (
    BinaryQuestion,
    EvalReport,
    QuestionSet,
    Verdict,
    evaluate,
    generate_questions,
)
from bineval.llm import LLMClient
from bineval.optimize import cross_update, self_update

__all__ = [
    "BinaryQuestion",
    "EvalReport",
    "LLMClient",
    "QuestionSet",
    "Verdict",
    "cross_update",
    "evaluate",
    "generate_questions",
    "self_update",
]

__version__ = "0.1.0"
