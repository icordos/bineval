#!/usr/bin/env bash
# BinEval usage example against a remote Ollama server.
#
# Source / main model : qwen3.5:27b   (question generation, evaluation, source evaluator)
# Target model        : gemma4:26b   (target evaluator aligned in cross-improve)
set -euo pipefail

OLLAMA_URL="http://10.205.0.124:11434"
MODEL="qwen3.5:9b"
TARGET_MODEL="gemma4:e4b"

# Large local models can take a long time per request, and parallel requests
# queue on the Ollama server, so allow 30 min per call and limit concurrency.
BACKEND_ARGS=(--backend ollama --ollama-url "$OLLAMA_URL" --model "$MODEL"
              --timeout 1800 --workers 2)

WORKDIR="$(mktemp -d)"
echo "Working directory: $WORKDIR"

TASK="Summarize the given news article in 2-3 sentences. The summary must be \
factually consistent with the article, cover its main points, and be fluent \
and coherent."

cat > "$WORKDIR/article.txt" <<'EOF'
The U.S. military said a Russian SU-27 Flanker conducted a barrel roll over a
U.S. RC-135U reconnaissance plane flying over the Baltic Sea on Monday. The
Pentagon called the intercept unsafe and unprofessional. The Russian Defense
Ministry said the jet was scrambled to identify the aircraft after it
approached Russian airspace with its transponder switched off.
EOF

cat > "$WORKDIR/summary.txt" <<'EOF'
The U.S. RC-135U was flying over the Baltic Sea when it was intercepted by a
Russian SU-27 Flanker. The Pentagon said the Russian jet flew around the U.S.
plane several times to identify it and get its tail number.
EOF

# ---------------------------------------------------------------------------
# 1. generate: decompose the task prompt into binary questions (Section 3.1)
# ---------------------------------------------------------------------------
bineval generate "${BACKEND_ARGS[@]}" \
    --task "$TASK" \
    --dimensions "coherence,consistency,fluency,relevance" \
    -o "$WORKDIR/questions.json"

# ---------------------------------------------------------------------------
# 2. evaluate: answer each question about a candidate output (Section 3.2)
# ---------------------------------------------------------------------------
bineval evaluate "${BACKEND_ARGS[@]}" \
    --questions "$WORKDIR/questions.json" \
    --input-file "$WORKDIR/article.txt" \
    --candidate-file "$WORKDIR/summary.txt" \
    --scale-min 1 --scale-max 5

# Same evaluation, but as a machine-readable JSON report:
bineval evaluate "${BACKEND_ARGS[@]}" \
    --questions "$WORKDIR/questions.json" \
    --input-file "$WORKDIR/article.txt" \
    --candidate-file "$WORKDIR/summary.txt" \
    --json > "$WORKDIR/report.json"

# ---------------------------------------------------------------------------
# 3. run: generate questions + evaluate in a single step
# ---------------------------------------------------------------------------
bineval run "${BACKEND_ARGS[@]}" \
    --task "Write a one-sentence tagline for a coffee shop. It must mention \
coffee, be under 12 words, and contain no exclamation marks." \
    --candidate "Wake up to the best coffee in town, brewed fresh daily!"

# ---------------------------------------------------------------------------
# 4. improve: self prompt update for a generation prompt (Section 3.4)
# ---------------------------------------------------------------------------
cat > "$WORKDIR/inputs.jsonl" <<'EOF'
{"input": "Product: AcmeBuds Pro wireless earbuds. Battery: 8 hours per charge, 32 hours with case. Feature: active noise cancellation."}
{"input": "Product: HydraFlask 1L insulated bottle. Keeps drinks cold 24 hours. Material: stainless steel."}
EOF

bineval improve "${BACKEND_ARGS[@]}" \
    --task "Write a product description in exactly 12 words. It must mention \
the product's key feature and must not use superlatives." \
    --inputs "$WORKDIR/inputs.jsonl" \
    --iterations 3 \
    -o "$WORKDIR/improved_prompt.txt" \
    --history "$WORKDIR/improve_history.json"

# ---------------------------------------------------------------------------
# 5. cross-improve: align gemma4:26b (target) with qwen3.5:27b (source
#    reference evaluator) via question-level disagreements (Section 3.3)
# ---------------------------------------------------------------------------
cat > "$WORKDIR/cases.jsonl" <<'EOF'
{"input": "The U.S. military said a Russian SU-27 Flanker conducted a barrel roll over a U.S. RC-135U reconnaissance plane flying over the Baltic Sea on Monday. The Pentagon called the intercept unsafe and unprofessional.", "output": "The U.S. RC-135U was flying over the Baltic Sea when it was intercepted by a Russian SU-27 Flanker. The Pentagon said the Russian jet flew around the U.S. plane several times to identify it and get its tail number."}
{"input": "The city council voted 7-2 on Tuesday to approve a new bike lane network covering 15 miles of downtown streets. Construction will begin in March and is expected to cost $4.2 million, funded by a state transportation grant.", "output": "The city council approved a 15-mile downtown bike lane network in a 7-2 vote. Construction starts in March at a cost of $4.2 million from a state grant."}
EOF

bineval cross-improve "${BACKEND_ARGS[@]}" \
    --target-model "$TARGET_MODEL" \
    --task "Evaluate the quality of a 2-3 sentence news summary. The summary \
must be factually consistent with the article, cover its main points, and be \
fluent and coherent." \
    --questions "$WORKDIR/questions.json" \
    --cases "$WORKDIR/cases.jsonl" \
    --iterations 3 --epsilon 0.1 \
    -o "$WORKDIR/aligned_target_prompt.txt" \
    --history "$WORKDIR/cross_history.json"

echo
echo "Artifacts written to $WORKDIR:"
ls -1 "$WORKDIR"
