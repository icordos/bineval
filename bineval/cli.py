"""Command-line interface for BinEval."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from bineval.core import EvalReport, QuestionSet, evaluate, generate_questions
from bineval.llm import LLMClient
from bineval.optimize import cross_update, self_update


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bineval",
        description=(
            "BinEval: decompose evaluation criteria into atomic binary questions, "
            "answer them with an LLM, and aggregate the verdicts into "
            "interpretable multi-dimensional scores (arXiv:2606.27226)."
        ),
    )

    backend = argparse.ArgumentParser(add_help=False)
    group = backend.add_argument_group("LLM backend")
    group.add_argument(
        "--backend",
        choices=["openai", "bedrock", "ollama"],
        default=None,
        help="LLM backend (default: openai if OPENAI_API_KEY is set, else "
        "bedrock if BEDROCK_API_KEY is set, else ollama)",
    )
    group.add_argument(
        "--model",
        required=True,
        help="model name, e.g. gpt-4o-mini (openai), "
        "anthropic.claude-sonnet-4-5-20250929-v1:0 (bedrock), or llama3 (ollama)",
    )
    group.add_argument(
        "--openai-api-key",
        default=None,
        help="OpenAI API key (default: OPENAI_API_KEY environment variable)",
    )
    group.add_argument(
        "--openai-base-url",
        default=None,
        help="override the OpenAI API base URL (for OpenAI-compatible providers)",
    )
    group.add_argument(
        "--bedrock-api-key",
        default=None,
        help="Amazon Bedrock API key (default: BEDROCK_API_KEY environment variable)",
    )
    group.add_argument(
        "--bedrock-region",
        default=None,
        help="Amazon Bedrock region (default: AWS_REGION environment "
        "variable, else us-east-1)",
    )
    group.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: %(default)s)",
    )
    group.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature (default: %(default)s, as in the paper)",
    )
    group.add_argument(
        "--workers",
        type=int,
        default=4,
        help="parallel LLM calls when answering questions (default: %(default)s)",
    )
    group.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="per-request timeout in seconds; raise this for large local "
        "models (default: %(default)s, 0 disables the timeout)",
    )
    group.add_argument(
        "--think",
        action="store_true",
        help="enable thinking/reasoning for Ollama thinking models "
        "(default: disabled, since unbounded reasoning on judging calls "
        "can run into server timeouts)",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser(
        "generate",
        parents=[backend],
        help="decompose a task prompt into binary evaluation questions",
    )
    add_task_args(p_gen)
    p_gen.add_argument(
        "--dimensions",
        default=None,
        help="comma-separated evaluation dimensions to organize questions under "
        "(default: let the model choose)",
    )
    p_gen.add_argument(
        "-o", "--out", default=None, help="write questions JSON to this file"
    )

    p_eval = sub.add_parser(
        "evaluate",
        parents=[backend],
        help="evaluate an output against previously generated questions",
    )
    p_eval.add_argument(
        "--questions", required=True, help="questions JSON file from 'generate'"
    )
    add_eval_args(p_eval)

    p_run = sub.add_parser(
        "run",
        parents=[backend],
        help="generate questions and evaluate an output in one step",
    )
    add_task_args(p_run)
    p_run.add_argument(
        "--dimensions",
        default=None,
        help="comma-separated evaluation dimensions (default: let the model choose)",
    )
    p_run.add_argument(
        "--save-questions", default=None, help="also write questions JSON to this file"
    )
    add_eval_args(p_run)

    p_improve = sub.add_parser(
        "improve",
        parents=[backend],
        help="iteratively improve a generation prompt via self prompt update",
    )
    add_task_args(p_improve)
    p_improve.add_argument(
        "--inputs",
        required=True,
        help="file of development inputs: JSONL with {\"input\": ...} objects, "
        "or plain text with one input per line",
    )
    p_improve.add_argument(
        "--iterations", type=int, default=5, help="max iterations (default: %(default)s)"
    )
    p_improve.add_argument(
        "--max-lessons",
        type=int,
        default=10,
        help="max unique lessons retained per iteration (default: %(default)s)",
    )
    p_improve.add_argument(
        "-o", "--out", default=None, help="write the best prompt to this file"
    )
    p_improve.add_argument(
        "--history",
        default=None,
        help="write per-iteration history (prompts, lessons, failure rates) to this JSON file",
    )

    p_cross = sub.add_parser(
        "cross-improve",
        parents=[backend],
        help="align a target evaluator's prompt with a source (reference) "
        "evaluator via question-level disagreements; the main backend flags "
        "configure the source model",
    )
    add_task_args(p_cross)
    p_cross.add_argument(
        "--cases",
        required=True,
        help="JSONL file of test cases: {\"output\": ..., \"input\": ...} "
        "(input optional)",
    )
    p_cross.add_argument(
        "--questions",
        default=None,
        help="questions JSON file from 'generate' (default: generate them "
        "from the task prompt with the source model)",
    )
    tgroup = p_cross.add_argument_group(
        "target evaluator backend (defaults to the source backend settings)"
    )
    tgroup.add_argument(
        "--target-backend", choices=["openai", "bedrock", "ollama"], default=None
    )
    tgroup.add_argument("--target-model", required=True, help="target evaluator model name")
    tgroup.add_argument("--target-openai-api-key", default=None)
    tgroup.add_argument("--target-openai-base-url", default=None)
    tgroup.add_argument("--target-bedrock-api-key", default=None)
    tgroup.add_argument("--target-bedrock-region", default=None)
    tgroup.add_argument("--target-ollama-url", default=None)
    p_cross.add_argument(
        "--iterations", type=int, default=5, help="max iterations (default: %(default)s)"
    )
    p_cross.add_argument(
        "--epsilon",
        type=float,
        default=0.1,
        help="convergence tolerance on per-dimension score gaps (default: %(default)s)",
    )
    p_cross.add_argument(
        "--max-lessons",
        type=int,
        default=10,
        help="max unique lessons retained per iteration (default: %(default)s)",
    )
    p_cross.add_argument(
        "-o", "--out", default=None, help="write the best target prompt to this file"
    )
    p_cross.add_argument(
        "--history",
        default=None,
        help="write per-iteration history (prompts, scores, lessons) to this JSON file",
    )

    return parser


def add_task_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", help="task prompt text")
    group.add_argument("--task-file", help="file containing the task prompt")


def add_eval_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--candidate", help="output text to evaluate")
    group.add_argument("--candidate-file", help="file containing the output to evaluate")
    igroup = parser.add_mutually_exclusive_group()
    igroup.add_argument("--input", help="input text (e.g. source document), if any")
    igroup.add_argument("--input-file", help="file containing the input text")
    parser.add_argument(
        "--scale-min",
        type=float,
        default=1.0,
        help="lower bound for affine score scaling (default: %(default)s)",
    )
    parser.add_argument(
        "--scale-max",
        type=float,
        default=5.0,
        help="upper bound for affine score scaling (default: %(default)s)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the report as JSON instead of text"
    )


def resolve_backend(
    backend: str | None, openai_key: str | None, bedrock_key: str | None
) -> tuple[str, str | None]:
    """Resolve the backend and the API key it should use."""
    if backend is None:
        backend = "openai" if openai_key else "bedrock" if bedrock_key else "ollama"
    key = {"openai": openai_key, "bedrock": bedrock_key}.get(backend)
    return backend, key


def make_client(args: argparse.Namespace) -> LLMClient:
    openai_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    bedrock_key = args.bedrock_api_key or os.environ.get("BEDROCK_API_KEY")
    backend, api_key = resolve_backend(args.backend, openai_key, bedrock_key)
    return LLMClient(
        backend=backend,
        model=args.model,
        api_key=api_key,
        base_url=args.openai_base_url if backend == "openai" else None,
        ollama_url=args.ollama_url,
        bedrock_region=args.bedrock_region
        or os.environ.get("AWS_REGION", "us-east-1"),
        temperature=args.temperature,
        timeout=args.timeout or None,
        think=args.think,
    )


def read_arg_or_file(text: str | None, path: str | None) -> str | None:
    if text is not None:
        return text
    if path is not None:
        return Path(path).read_text()
    return None


def read_inputs(path: str) -> list[str]:
    inputs = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            inputs.append(str(obj["input"]) if isinstance(obj, dict) else line)
        except (json.JSONDecodeError, KeyError):
            inputs.append(line)
    if not inputs:
        raise SystemExit(f"No inputs found in {path}")
    return inputs


def print_report(report: EvalReport, scale_min: float, scale_max: float) -> None:
    by_dim: dict[str, list] = {}
    for v in report.verdicts:
        by_dim.setdefault(v.question.dimension, []).append(v)
    dim_scores = report.dimension_scores
    for dim, verdicts in by_dim.items():
        scaled = EvalReport.scale(dim_scores[dim], scale_min, scale_max)
        print(f"\n{dim}: {dim_scores[dim]:.3f}  "
              f"(scaled to [{scale_min:g}, {scale_max:g}]: {scaled:.2f})")
        for v in verdicts:
            mark = "Y" if v.answer else "N"
            print(f"  [{mark}] {v.question.id}: {v.question.question}")
            print(f"      {v.explanation}")
    overall = report.overall_score
    scaled = EvalReport.scale(overall, scale_min, scale_max)
    print(f"\noverall: {overall:.3f}  "
          f"(scaled to [{scale_min:g}, {scale_max:g}]: {scaled:.2f})")


def cmd_generate(args: argparse.Namespace) -> None:
    client = make_client(args)
    task = read_arg_or_file(args.task, args.task_file)
    dimensions = (
        [d.strip() for d in args.dimensions.split(",") if d.strip()]
        if args.dimensions
        else None
    )
    question_set = generate_questions(client, task, dimensions)
    text = question_set.to_json()
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"Wrote {len(question_set.questions)} questions "
              f"({len(question_set.dimensions)} dimensions) to {args.out}")
    else:
        print(text)


def run_evaluation(args: argparse.Namespace, client: LLMClient, question_set: QuestionSet) -> None:
    candidate = read_arg_or_file(args.candidate, args.candidate_file)
    input_text = read_arg_or_file(args.input, args.input_file)
    report = evaluate(client, question_set, candidate, input=input_text, workers=args.workers)
    if args.json:
        print(json.dumps(report.to_dict(args.scale_min, args.scale_max),
                         indent=2, ensure_ascii=False))
    else:
        print_report(report, args.scale_min, args.scale_max)


def cmd_evaluate(args: argparse.Namespace) -> None:
    client = make_client(args)
    question_set = QuestionSet.from_json(Path(args.questions).read_text())
    run_evaluation(args, client, question_set)


def cmd_run(args: argparse.Namespace) -> None:
    client = make_client(args)
    task = read_arg_or_file(args.task, args.task_file)
    dimensions = (
        [d.strip() for d in args.dimensions.split(",") if d.strip()]
        if args.dimensions
        else None
    )
    question_set = generate_questions(client, task, dimensions)
    if args.save_questions:
        Path(args.save_questions).write_text(question_set.to_json() + "\n")
    if not args.json:
        print(f"Generated {len(question_set.questions)} binary questions across "
              f"{len(question_set.dimensions)} dimensions")
    run_evaluation(args, client, question_set)


def make_target_client(args: argparse.Namespace) -> LLMClient:
    openai_key = (
        args.target_openai_api_key
        or args.openai_api_key
        or os.environ.get("OPENAI_API_KEY")
    )
    bedrock_key = (
        args.target_bedrock_api_key
        or args.bedrock_api_key
        or os.environ.get("BEDROCK_API_KEY")
    )
    backend, api_key = resolve_backend(
        args.target_backend or args.backend, openai_key, bedrock_key
    )
    return LLMClient(
        backend=backend,
        model=args.target_model,
        api_key=api_key,
        base_url=(
            args.target_openai_base_url or args.openai_base_url
            if backend == "openai"
            else None
        ),
        ollama_url=args.target_ollama_url or args.ollama_url,
        bedrock_region=args.target_bedrock_region
        or args.bedrock_region
        or os.environ.get("AWS_REGION", "us-east-1"),
        temperature=args.temperature,
        timeout=args.timeout or None,
        think=args.think,
    )


def read_cases(path: str) -> list[tuple[str | None, str]]:
    cases = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}")
        if not isinstance(obj, dict) or "output" not in obj:
            raise SystemExit(f'{path}:{line_number}: expected {{"output": ...}}')
        input_text = obj.get("input")
        cases.append((str(input_text) if input_text is not None else None, str(obj["output"])))
    if not cases:
        raise SystemExit(f"No cases found in {path}")
    return cases


def cmd_cross_improve(args: argparse.Namespace) -> None:
    src_client = make_client(args)
    tgt_client = make_target_client(args)
    task = read_arg_or_file(args.task, args.task_file)
    cases = read_cases(args.cases)
    if args.questions:
        question_set = QuestionSet.from_json(Path(args.questions).read_text())
    else:
        print("Generating binary questions with the source model", file=sys.stderr)
        question_set = generate_questions(src_client, task)
    result = cross_update(
        src_client,
        tgt_client,
        task,
        question_set,
        cases,
        iterations=args.iterations,
        epsilon=args.epsilon,
        max_lessons=args.max_lessons,
        workers=args.workers,
        log=lambda msg: print(msg, file=sys.stderr),
    )
    if args.history:
        history = [
            {
                "iteration": it.index,
                "prompt": it.prompt,
                "src_dimension_scores": it.src_dimension_scores,
                "tgt_dimension_scores": it.tgt_dimension_scores,
                "max_gap": it.max_gap,
                "num_disagreements": it.num_disagreements,
                "lessons": it.lessons,
            }
            for it in result.iterations
        ]
        Path(args.history).write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    status = "converged" if result.converged else "did not converge"
    if args.out:
        Path(args.out).write_text(result.best_prompt + "\n")
        print(f"Best target prompt (max dimension gap {result.best_max_gap:.3f}, "
              f"{status}) written to {args.out}", file=sys.stderr)
    else:
        print(f"({status}, max dimension gap {result.best_max_gap:.3f})", file=sys.stderr)
        print(result.best_prompt)


def cmd_improve(args: argparse.Namespace) -> None:
    client = make_client(args)
    task = read_arg_or_file(args.task, args.task_file)
    inputs = read_inputs(args.inputs)
    result = self_update(
        client,
        task,
        inputs,
        iterations=args.iterations,
        max_lessons=args.max_lessons,
        workers=args.workers,
        log=lambda msg: print(msg, file=sys.stderr),
    )
    if args.history:
        history = [
            {
                "iteration": it.index,
                "prompt": it.prompt,
                "num_questions": it.num_questions,
                "num_failures": it.num_failures,
                "failure_rate": it.failure_rate,
                "lessons": it.lessons,
            }
            for it in result.iterations
        ]
        Path(args.history).write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    if args.out:
        Path(args.out).write_text(result.best_prompt + "\n")
        print(f"Best prompt (failure rate {result.best_failure_rate:.3f}) "
              f"written to {args.out}", file=sys.stderr)
    else:
        print(result.best_prompt)


def main() -> None:
    args = build_parser().parse_args()
    commands = {
        "generate": cmd_generate,
        "evaluate": cmd_evaluate,
        "run": cmd_run,
        "improve": cmd_improve,
        "cross-improve": cmd_cross_improve,
    }
    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
