"""Core BinEval pipeline: binary question generation, evaluation, and scoring.

Implements Sections 3.1 (question generation) and 3.2 (binary evaluation and
scoring) of arXiv:2606.27226.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from bineval.llm import LLMClient
from bineval.prompts import build_eval_prompt, build_meta_prompt


@dataclass
class BinaryQuestion:
    id: str
    dimension: str
    question: str
    violation_example: str = ""


@dataclass
class QuestionSet:
    task: str
    requirements: list[str]
    questions: list[BinaryQuestion]

    @property
    def dimensions(self) -> list[str]:
        seen: dict[str, None] = {}
        for q in self.questions:
            seen.setdefault(q.dimension, None)
        return list(seen)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> QuestionSet:
        data = json.loads(text)
        return cls(
            task=data["task"],
            requirements=data.get("requirements", []),
            questions=[BinaryQuestion(**q) for q in data["questions"]],
        )


@dataclass
class Verdict:
    question: BinaryQuestion
    answer: bool
    explanation: str


@dataclass
class EvalReport:
    task: str
    verdicts: list[Verdict] = field(default_factory=list)

    @property
    def dimension_scores(self) -> dict[str, float]:
        """Per-dimension score S_d(x, y) = mean of verdicts in dimension d."""
        by_dim: dict[str, list[bool]] = {}
        for v in self.verdicts:
            by_dim.setdefault(v.question.dimension, []).append(v.answer)
        return {d: sum(a) / len(a) for d, a in by_dim.items()}

    @property
    def overall_score(self) -> float:
        """Overall score S(x, y) = mean over all N questions, in [0, 1]."""
        if not self.verdicts:
            return 0.0
        return sum(v.answer for v in self.verdicts) / len(self.verdicts)

    @staticmethod
    def scale(score: float, lo: float, hi: float) -> float:
        """Affine mapping S'(x, y) = S(x, y) * (b - a) + a."""
        return score * (hi - lo) + lo

    def failures(self) -> list[Verdict]:
        return [v for v in self.verdicts if not v.answer]

    def to_dict(self, scale_min: float | None = None, scale_max: float | None = None) -> dict:
        result: dict = {
            "overall_score": self.overall_score,
            "dimension_scores": self.dimension_scores,
            "verdicts": [
                {
                    "id": v.question.id,
                    "dimension": v.question.dimension,
                    "question": v.question.question,
                    "answer": "yes" if v.answer else "no",
                    "explanation": v.explanation,
                }
                for v in self.verdicts
            ],
        }
        if scale_min is not None and scale_max is not None:
            result["scaled_overall_score"] = self.scale(
                self.overall_score, scale_min, scale_max
            )
            result["scaled_dimension_scores"] = {
                d: self.scale(s, scale_min, scale_max)
                for d, s in self.dimension_scores.items()
            }
        return result


def generate_questions(
    client: LLMClient, task: str, dimensions: list[str] | None = None
) -> QuestionSet:
    """Decompose a task prompt into atomic binary questions (Section 3.1).

    The meta-prompt performs a two-step decomposition: summarize the task into
    requirements, then decompose each requirement into binary questions where
    "yes" indicates satisfaction, each paired with a violation example.
    """
    data = client.chat_json(build_meta_prompt(task, dimensions))
    questions = []
    for i, q in enumerate(data.get("questions", []), start=1):
        questions.append(
            BinaryQuestion(
                id=str(q.get("id") or f"q{i}"),
                dimension=str(q.get("dimension", "general")).strip().lower(),
                question=str(q["question"]),
                violation_example=str(q.get("violation_example", "")),
            )
        )
    if not questions:
        raise ValueError("Meta-prompt returned no binary questions")
    return QuestionSet(
        task=task,
        requirements=[str(r) for r in data.get("requirements", [])],
        questions=questions,
    )


def evaluate(
    client: LLMClient,
    question_set: QuestionSet,
    output: str,
    input: str | None = None,
    workers: int = 4,
    task: str | None = None,
) -> EvalReport:
    """Answer each binary question independently and aggregate (Section 3.2).

    f_E(x, y, q_i) in {0, 1}, with a natural-language explanation per verdict.
    `task` overrides the question set's task prompt as the evaluator rubric
    (used by the cross-model update, where the target's prompt evolves while
    the questions stay fixed).
    """
    rubric = task if task is not None else question_set.task

    def answer(question: BinaryQuestion) -> Verdict:
        data = client.chat_json(
            build_eval_prompt(
                rubric,
                output,
                question.question,
                input,
                violation_example=question.violation_example,
            )
        )
        raw = str(data.get("answer", "")).strip().lower()
        return Verdict(
            question=question,
            answer=raw.startswith("y"),
            explanation=str(data.get("explanation", "")),
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        verdicts = list(pool.map(answer, question_set.questions))
    return EvalReport(task=question_set.task, verdicts=verdicts)
