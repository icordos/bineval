# bineval

Fable-powered Python implementation of **BinEval** from *"Ask, Don't Judge: Binary Questions
for Interpretable LLM Evaluation and Self-Improvement"*
([arXiv:2606.27226](https://arxiv.org/abs/2606.27226)).

Instead of asking an LLM judge for one holistic score, BinEval decomposes
evaluation criteria into atomic yes/no questions, answers each one
independently with an explanation, and aggregates the verdicts into
interpretable per-dimension and overall scores. The same question-level
feedback drives two prompt-optimization loops: self prompt update and
cross-model evaluator alignment.

## Installation

```bash
git clone <this repo> && cd bineval
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python 3.10+. The only dependency is the `openai` package (also used
to talk to Ollama).

## Backends

Every subcommand accepts the same backend options:

| Option | Description |
|---|---|
| `--backend {openai,bedrock,ollama}` | Defaults to `openai` if `OPENAI_API_KEY` is set, else `bedrock` if `BEDROCK_API_KEY` is set, else `ollama` |
| `--model NAME` | Model name, e.g. `gpt-4o-mini`, `anthropic.claude-sonnet-4-5-20250929-v1:0`, or `llama3` (required) |
| `--openai-api-key KEY` | OpenAI API key (default: `OPENAI_API_KEY` env var) |
| `--openai-base-url URL` | Override for OpenAI-compatible providers |
| `--bedrock-api-key KEY` | Amazon Bedrock API key (default: `BEDROCK_API_KEY` env var) |
| `--bedrock-region REGION` | Bedrock region (default: `AWS_REGION` env var, else `us-east-1`) |
| `--ollama-url URL` | Ollama server (default: `http://localhost:11434`) |
| `--temperature T` | Sampling temperature (default: 0, as in the paper) |
| `--timeout SECONDS` | Per-request timeout (default: 600; 0 disables) |
| `--workers N` | Parallel LLM calls (default: 4) |
| `--think` | Enable thinking for Ollama reasoning models (off by default) |

## Usage

### 1. Generate binary questions (Section 3.1)

Decompose a task prompt into requirements and yes/no questions, organized by
evaluation dimension:

```bash
bineval generate --backend ollama --model llama3 \
    --task "Summarize the given news article in 2-3 sentences. The summary \
must be factually consistent, cover the main points, and be fluent." \
    --dimensions "coherence,consistency,fluency,relevance" \
    -o questions.json
```

### 2. Evaluate an output (Section 3.2)

Answer every question independently and aggregate into scores. Scores are in
[0, 1] and affine-scaled to `[--scale-min, --scale-max]` (default 1-5):

```bash
bineval evaluate --backend ollama --model llama3 \
    --questions questions.json \
    --input-file article.txt \
    --candidate-file summary.txt
```

Add `--json` for a machine-readable report. Or do both steps at once:

```bash
bineval run --model gpt-4o-mini \
    --task "Write a one-sentence tagline that mentions coffee." \
    --candidate "Wake up to great coffee, brewed fresh daily."
```

The same works against Amazon Bedrock (uses Bedrock's OpenAI-compatible
endpoint with a [Bedrock API key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html)):

```bash
export BEDROCK_API_KEY=...
bineval run --backend bedrock --bedrock-region us-east-1 \
    --model anthropic.claude-sonnet-4-5-20250929-v1:0 \
    --task "..." --candidate "..."
```

### 3. Self prompt update (Section 3.4)

Iteratively improve a generation prompt: generate outputs for development
inputs, evaluate them with binary questions, extract lessons from failures,
deduplicate, and rewrite the prompt. Questions are regenerated from the
updated prompt every iteration:

```bash
bineval improve --backend ollama --model llama3 \
    --task "Write a product description mentioning the key feature." \
    --inputs inputs.jsonl \
    --iterations 5 \
    -o improved_prompt.txt --history history.json
```

`inputs.jsonl` contains one `{"input": "..."}` object per line (plain text
lines also work).

### 4. Cross-model prompt update (Section 3.3, Algorithm 1)

Align a (typically weaker) target evaluator with a source reference evaluator.
Both answer the same fixed questions on test cases; question-level
disagreements become lessons that are applied to the target's rubric via
substring edits, until per-dimension scores match within `--epsilon`:

```bash
bineval cross-improve \
    --backend ollama --ollama-url http://10.205.0.124:11434 \
    --model qwen3.5:9b \
    --target-model gemma4:e4b \
    --task "Evaluate the quality of a 2-3 sentence news summary..." \
    --questions questions.json \
    --cases cases.jsonl \
    --iterations 3 --epsilon 0.1 \
    -o aligned_prompt.txt --history cross_history.json
```

The main backend flags configure the source model; `--target-*` flags
configure the target (defaulting to the source's settings), so source and
target can live on different backends or servers. `cases.jsonl` contains one
`{"input": "...", "output": "..."}` object per line (`input` is optional).

A complete runnable walkthrough of all subcommands is in
[`examples/usage.sh`](examples/usage.sh).

## Python API

```python
from bineval import LLMClient, generate_questions, evaluate

client = LLMClient(backend="ollama", model="llama3")
questions = generate_questions(client, task="Summarize the article in 2-3 sentences...")
report = evaluate(client, questions, output=summary, input=article)

print(report.dimension_scores)   # {"coherence": 1.0, "consistency": 0.86, ...}
print(report.overall_score)      # 0.92  (mean over all questions, in [0, 1])
print(report.scale(report.overall_score, 1, 5))
for v in report.failures():
    print(v.question.question, "->", v.explanation)
```

`self_update` and `cross_update` (from `bineval.optimize`) expose the two
prompt-optimization loops with the same parameters as the CLI.

## Practical notes

- **Thinking models**: the Ollama backend uses the native `/api/chat` API with
  thinking disabled by default; reasoning models like qwen3.5 can otherwise
  spend unbounded time thinking on judging calls and hit server timeouts.
  Pass `--think` to re-enable.
- **Cost**: BinEval trades efficiency for diagnostic value — each evaluation
  makes one LLM call per question. Use `--workers` to parallelize and reuse
  `questions.json` across evaluations.
- **Malformed model JSON** is retried once through a repair prompt before
  failing.

## License

See [LICENSE](LICENSE).
