"""Iterative prompt update (Sections 3.3 and 3.4 of arXiv:2606.27226).

Self prompt update (Section 3.4) iteratively improves a generation prompt by
using evaluator-identified failures as feedback: generate outputs, evaluate
them with binary questions, extract generalized lessons from failures with a
note-taker LLM, semantically deduplicate the lessons, and rewrite the prompt
in a single LLM call. Binary questions are regenerated from the updated prompt
at every iteration, which the paper identifies as critical for the largest
gains.

Cross-model prompt update (Section 3.3, Algorithm 1) aligns a target
evaluator with a source (reference) evaluator: both answer the same fixed
binary questions, question-level disagreements are turned into lessons by a
note-taker, deduplicated, and applied to the target's prompt via
substring-level edits, until per-dimension scores match within a tolerance.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from bineval.core import EvalReport, QuestionSet, evaluate, generate_questions
from bineval.llm import LLMClient
from bineval.prompts import (
    build_cross_note_taker_prompt,
    build_dedup_prompt,
    build_note_taker_prompt,
    build_rewrite_prompt,
    build_update_substring_prompt,
)


@dataclass
class Iteration:
    index: int
    prompt: str
    num_questions: int
    num_failures: int
    failure_rate: float
    lessons: list[str] = field(default_factory=list)


@dataclass
class SelfUpdateResult:
    best_prompt: str
    best_failure_rate: float
    iterations: list[Iteration] = field(default_factory=list)


def self_update(
    client: LLMClient,
    task: str,
    inputs: list[str],
    iterations: int = 5,
    max_lessons: int = 10,
    workers: int = 4,
    log: Callable[[str], None] = lambda msg: None,
) -> SelfUpdateResult:
    prompt = task
    result = SelfUpdateResult(best_prompt=task, best_failure_rate=float("inf"))

    for t in range(1, iterations + 1):
        log(f"[iteration {t}] regenerating binary questions from current prompt")
        question_set = generate_questions(client, prompt)

        log(f"[iteration {t}] generating outputs for {len(inputs)} input(s)")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            outputs = list(
                pool.map(lambda x: client.chat(x, system=prompt), inputs)
            )

        log(f"[iteration {t}] evaluating outputs against {len(question_set.questions)} question(s)")
        all_lessons: list[str] = []
        num_failures = 0
        total_verdicts = 0
        for x, y in zip(inputs, outputs):
            report = evaluate(client, question_set, y, input=x, workers=workers)
            failures = report.failures()
            num_failures += len(failures)
            total_verdicts += len(report.verdicts)
            if failures:
                data = client.chat_json(
                    build_note_taker_prompt(
                        prompt,
                        y,
                        [(v.question.question, v.explanation) for v in failures],
                        input=x,
                    )
                )
                all_lessons.extend(str(lesson) for lesson in data.get("lessons", []))

        failure_rate = num_failures / total_verdicts if total_verdicts else 0.0
        record = Iteration(
            index=t,
            prompt=prompt,
            num_questions=len(question_set.questions),
            num_failures=num_failures,
            failure_rate=failure_rate,
        )
        result.iterations.append(record)
        log(f"[iteration {t}] {num_failures}/{total_verdicts} failed verdicts "
            f"(failure rate {failure_rate:.3f})")

        if failure_rate < result.best_failure_rate:
            result.best_prompt = prompt
            result.best_failure_rate = failure_rate

        if num_failures == 0:
            log(f"[iteration {t}] no evaluation errors remain; stopping")
            break
        if t == iterations:
            break

        if len(all_lessons) > 1:
            data = client.chat_json(build_dedup_prompt(all_lessons, max_lessons))
            lessons = [str(lesson) for lesson in data.get("lessons", [])][:max_lessons]
        else:
            lessons = all_lessons
        record.lessons = lessons
        log(f"[iteration {t}] retained {len(lessons)} unique lesson(s)")

        prompt = client.chat(build_rewrite_prompt(prompt, lessons)).strip()
        log(f"[iteration {t}] rewrote prompt ({len(prompt)} chars)")

    return result


@dataclass
class CrossIteration:
    index: int
    prompt: str
    src_dimension_scores: dict[str, float]
    tgt_dimension_scores: dict[str, float]
    max_gap: float
    num_disagreements: int
    lessons: list[str] = field(default_factory=list)


@dataclass
class CrossUpdateResult:
    best_prompt: str
    best_max_gap: float
    converged: bool = False
    iterations: list[CrossIteration] = field(default_factory=list)


def _dimension_scores(reports: list[EvalReport]) -> dict[str, float]:
    """S_d = (1/|Q_d|) * sum over q in Q_d of mean over test cases (Alg. 1)."""
    by_dim: dict[str, list[bool]] = {}
    for report in reports:
        for v in report.verdicts:
            by_dim.setdefault(v.question.dimension, []).append(v.answer)
    return {d: sum(a) / len(a) for d, a in by_dim.items()}


def cross_update(
    src_client: LLMClient,
    tgt_client: LLMClient,
    task: str,
    question_set: QuestionSet,
    cases: list[tuple[str | None, str]],
    iterations: int = 5,
    epsilon: float = 0.1,
    max_lessons: int = 10,
    workers: int = 4,
    log: Callable[[str], None] = lambda msg: None,
) -> CrossUpdateResult:
    """Align a target evaluator's prompt with a source evaluator (Algorithm 1).

    `cases` are (input, output) test pairs. The source evaluator judges with
    the fixed `task` rubric; the target's rubric starts at `task` and is
    updated from question-level disagreements until per-dimension scores match
    within `epsilon` on all dimensions.
    """
    prompt = task
    result = CrossUpdateResult(best_prompt=task, best_max_gap=float("inf"))

    src_reports: list[EvalReport] | None = None
    for t in range(1, iterations + 1):
        # Step 1: evaluate with both models (source verdicts never change).
        if src_reports is None:
            log(f"[iteration {t}] evaluating {len(cases)} case(s) with source evaluator")
            src_reports = [
                evaluate(src_client, question_set, y, input=x, workers=workers, task=task)
                for x, y in cases
            ]
        log(f"[iteration {t}] evaluating {len(cases)} case(s) with target evaluator")
        tgt_reports = [
            evaluate(tgt_client, question_set, y, input=x, workers=workers, task=prompt)
            for x, y in cases
        ]

        # Step 2: identify disagreements per case.
        disagreement_count = 0
        per_case_disagreements = []
        for src_report, tgt_report in zip(src_reports, tgt_reports):
            deltas = [
                (s, g)
                for s, g in zip(src_report.verdicts, tgt_report.verdicts)
                if s.answer != g.answer
            ]
            per_case_disagreements.append(deltas)
            disagreement_count += len(deltas)

        src_scores = _dimension_scores(src_reports)
        tgt_scores = _dimension_scores(tgt_reports)
        max_gap = max(abs(src_scores[d] - tgt_scores[d]) for d in src_scores)
        record = CrossIteration(
            index=t,
            prompt=prompt,
            src_dimension_scores=src_scores,
            tgt_dimension_scores=tgt_scores,
            max_gap=max_gap,
            num_disagreements=disagreement_count,
        )
        result.iterations.append(record)
        log(f"[iteration {t}] {disagreement_count} question-level disagreement(s), "
            f"max dimension gap {max_gap:.3f}")

        if max_gap < result.best_max_gap:
            result.best_prompt = prompt
            result.best_max_gap = max_gap

        # Convergence: target matches source within epsilon on all dimensions.
        if max_gap < epsilon:
            result.converged = True
            log(f"[iteration {t}] converged (all dimension gaps < {epsilon})")
            break
        if t == iterations:
            break

        # Step 3: extract lessons from disagreements.
        all_lessons: list[str] = []
        for (x, y), deltas in zip(cases, per_case_disagreements):
            if not deltas:
                continue
            data = src_client.chat_json(
                build_cross_note_taker_prompt(
                    prompt,
                    y,
                    [
                        (s.question.question, s.answer, s.explanation, g.answer, g.explanation)
                        for s, g in deltas
                    ],
                    input=x,
                )
            )
            all_lessons.extend(str(lesson) for lesson in data.get("lessons", []))

        # Step 4: semantic deduplication.
        if len(all_lessons) > 1:
            data = src_client.chat_json(build_dedup_prompt(all_lessons, max_lessons))
            lessons = [str(lesson) for lesson in data.get("lessons", [])][:max_lessons]
        else:
            lessons = all_lessons
        record.lessons = lessons
        log(f"[iteration {t}] retained {len(lessons)} unique lesson(s)")

        # Step 5: update the target prompt via substring replacement.
        for lesson in lessons:
            try:
                data = src_client.chat_json(build_update_substring_prompt(prompt, lesson))
                old = str(data.get("old_substring", ""))
                new = str(data.get("new_substring", ""))
            except ValueError:
                old, new = "", ""
            if old and old in prompt and new:
                prompt = prompt.replace(old, new)
            else:
                # Updater failed to quote a verbatim substring; append the
                # lesson as an explicit instruction instead of dropping it.
                prompt = prompt.rstrip() + f"\n- {new or lesson}"
        log(f"[iteration {t}] updated prompt ({len(prompt)} chars)")

    return result
