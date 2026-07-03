"""Prompt templates for BinEval (arXiv:2606.27226).

The meta-prompt is task-agnostic (Section 3.1): the same template generates
binary questions for summarization, dialogue, instruction following, or any
other task, with only the task prompt changing.
"""

# Section 3.1 - two-step decomposition: Summarize, then Decompose.
META_PROMPT = """\
You are an expert evaluation designer. Your job is to decompose the evaluation \
criteria of a task into atomic binary (yes/no) questions.

Proceed in two steps:

Step 1 - Summarize. Read the task prompt below and summarize it into an \
explicit list of requirements. Each requirement must capture a distinct \
evaluation criterion, such as whether the output includes a key piece of \
information or obeys a formatting constraint.

Step 2 - Decompose. For each requirement, generate one or more binary \
questions such that answering "yes" indicates the output satisfies the \
requirement and answering "no" indicates a violation. Every question MUST be \
phrased so that "yes" means the requirement is satisfied: write "Is the output \
free of spelling errors?" rather than "Does the output contain spelling \
errors?". Requirements that implicitly contain multiple sub-tasks must be \
decomposed into separate questions. Pair each question with a concise violation example that clarifies \
the negative case. Assign each question to an evaluation dimension{dimension_clause}.

Task prompt:
---
{task}
---

Respond with ONLY a JSON object in exactly this format:
{{
  "requirements": ["<requirement 1>", "<requirement 2>", ...],
  "questions": [
    {{
      "id": "q1",
      "dimension": "<dimension name>",
      "question": "<binary question answerable with yes or no>",
      "violation_example": "<concise example of an output that would violate this criterion>"
    }},
    ...
  ]
}}
"""

DIMENSION_CLAUSE_FREE = (
    " (e.g., coherence, consistency, fluency, relevance, or other dimensions "
    "appropriate to the task)"
)
DIMENSION_CLAUSE_FIXED = ", using ONLY these dimensions: {dimensions}"

# Section 3.2 - binary evaluation function f_E(x, y, q) in {0, 1}, answered
# independently per question, with a natural-language explanation.
EVAL_PROMPT = """\
You are an impartial evaluator. Answer a single binary question about an output.

Task prompt:
---
{task}
---
{input_block}\
Output under evaluation:
---
{output}
---

Question: {question}
{violation_block}\
Answer "yes" only if the output satisfies this criterion, and "no" if it \
violates it. Judge only this criterion; ignore all other aspects of quality. \
Provide a brief explanation for your verdict.

Respond with ONLY a JSON object in exactly this format:
{{"answer": "yes" or "no", "explanation": "<brief explanation>"}}
"""

EVAL_INPUT_BLOCK = """\
Input:
---
{input}
---
"""

EVAL_VIOLATION_BLOCK = """\
Example of a violation of this criterion: {violation_example}
"""

# Section 3.4 - self prompt update: note-taker extracting lessons from failures.
NOTE_TAKER_PROMPT = """\
You are a note-taker analyzing evaluation failures of a language model.

The model was given the following prompt:
---
{task}
---
{input_block}\
The model produced this output:
---
{output}
---

The output FAILED the following binary evaluation questions:
{failures}

Analyze each failure in context and extract generalized lessons: short, \
actionable instructions that, if added to the model's prompt, would prevent \
this class of failure on future inputs. Lessons must generalize beyond this \
specific example.

Respond with ONLY a JSON object in exactly this format:
{{"lessons": ["<lesson 1>", "<lesson 2>", ...]}}
"""

# Section 3.3 - cross-model update: note-taker analyzing question-level
# disagreements between a source (reference) and a target evaluator.
CROSS_NOTE_TAKER_PROMPT = """\
You are a note-taker analyzing disagreements between two evaluators.

A reference evaluator and a target evaluator both answered binary (yes/no) \
evaluation questions about the same output. The target evaluator follows this \
prompt:
---
{prompt}
---
{input_block}\
Output under evaluation:
---
{output}
---

The evaluators disagreed on the following questions:
{disagreements}

Treat the reference evaluator's verdicts as correct. Analyze each \
disagreement in context and extract generalized lessons: short, actionable \
instructions that, if incorporated into the target evaluator's prompt, would \
make its future judgments match the reference evaluator on this class of \
question. Lessons must generalize beyond this specific example.

Respond with ONLY a JSON object in exactly this format:
{{"lessons": ["<lesson 1>", "<lesson 2>", ...]}}
"""

# Algorithm 1, lines 24-27 - updater LLM identifies the relevant substring
# s_k in the current prompt and produces a revised substring s'_k.
UPDATE_SUBSTRING_PROMPT = """\
You are a prompt engineer improving an evaluator prompt. Incorporate a single \
lesson by editing the most relevant part of the prompt.

Current prompt:
---
{prompt}
---

Lesson to incorporate: {lesson}

Identify the substring of the current prompt that is most relevant to this \
lesson, and rewrite that substring so it incorporates the lesson while \
preserving the prompt's original intent. The value of "old_substring" MUST be \
copied verbatim from the current prompt.

Respond with ONLY a JSON object in exactly this format:
{{"old_substring": "<verbatim substring of the current prompt>", "new_substring": "<revised substring>"}}
"""

# Section 3.3 / Algorithm 1 - semantic deduplication of lessons.
DEDUP_PROMPT = """\
You are given a list of lessons extracted from evaluation failures of a \
language model. Semantically deduplicate them: merge lessons that express the \
same underlying guidance into a single, well-phrased lesson, and keep distinct \
lessons separate. Retain at most {max_lessons} lessons, preferring the most \
general and impactful ones.

Lessons:
{lessons}

Respond with ONLY a JSON object in exactly this format:
{{"lessons": ["<lesson 1>", "<lesson 2>", ...]}}
"""

# Section 3.4 / Appendix B - rewrite the prompt in a single LLM call
# incorporating all retained lessons.
REWRITE_PROMPT = """\
You are a prompt engineer. Rewrite the prompt below to incorporate the \
lessons, so that a language model following the rewritten prompt avoids the \
failures the lessons describe.

Preserve the original intent and all existing requirements of the prompt. \
Integrate each lesson where it is most relevant; keep the prompt concise and \
avoid redundant instructions.

Current prompt:
---
{task}
---

Lessons to incorporate:
{lessons}

Respond with ONLY the full text of the rewritten prompt, with no preamble, \
commentary, or delimiters.
"""


def build_meta_prompt(task: str, dimensions: list[str] | None = None) -> str:
    if dimensions:
        clause = DIMENSION_CLAUSE_FIXED.format(dimensions=", ".join(dimensions))
    else:
        clause = DIMENSION_CLAUSE_FREE
    return META_PROMPT.format(task=task, dimension_clause=clause)


def build_eval_prompt(
    task: str,
    output: str,
    question: str,
    input: str | None,
    violation_example: str = "",
) -> str:
    input_block = EVAL_INPUT_BLOCK.format(input=input) if input else ""
    violation_block = (
        EVAL_VIOLATION_BLOCK.format(violation_example=violation_example)
        if violation_example
        else ""
    )
    return EVAL_PROMPT.format(
        task=task,
        input_block=input_block,
        output=output,
        question=question,
        violation_block=violation_block,
    )


def build_note_taker_prompt(
    task: str, output: str, failures: list[tuple[str, str]], input: str | None
) -> str:
    input_block = EVAL_INPUT_BLOCK.format(input=input) if input else ""
    failure_lines = "\n".join(
        f"- Question: {q}\n  Explanation of failure: {e}" for q, e in failures
    )
    return NOTE_TAKER_PROMPT.format(
        task=task, input_block=input_block, output=output, failures=failure_lines
    )


def build_cross_note_taker_prompt(
    prompt: str,
    output: str,
    disagreements: list[tuple[str, bool, str, bool, str]],
    input: str | None,
) -> str:
    input_block = EVAL_INPUT_BLOCK.format(input=input) if input else ""
    lines = []
    for question, src_answer, src_expl, tgt_answer, tgt_expl in disagreements:
        lines.append(
            f"- Question: {question}\n"
            f"  Reference answer: {'yes' if src_answer else 'no'} ({src_expl})\n"
            f"  Target answer: {'yes' if tgt_answer else 'no'} ({tgt_expl})"
        )
    return CROSS_NOTE_TAKER_PROMPT.format(
        prompt=prompt,
        input_block=input_block,
        output=output,
        disagreements="\n".join(lines),
    )


def build_update_substring_prompt(prompt: str, lesson: str) -> str:
    return UPDATE_SUBSTRING_PROMPT.format(prompt=prompt, lesson=lesson)


def build_dedup_prompt(lessons: list[str], max_lessons: int) -> str:
    lesson_lines = "\n".join(f"- {lesson}" for lesson in lessons)
    return DEDUP_PROMPT.format(lessons=lesson_lines, max_lessons=max_lessons)


def build_rewrite_prompt(task: str, lessons: list[str]) -> str:
    lesson_lines = "\n".join(f"- {lesson}" for lesson in lessons)
    return REWRITE_PROMPT.format(task=task, lessons=lesson_lines)
