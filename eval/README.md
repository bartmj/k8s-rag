## Manual evaluation criteria

Each RAG response is manually evaluated using three metrics:
`correctness`, `groundedness`, and `answer_relevance`.

Each metric is scored on a scale from 0 to 2.

### Correctness

Measures whether the generated answer is factually correct with respect to the reference answer.

- **0 — Incorrect**  
  The answer is incorrect, contradicts the reference answer, or misses most of the key information.

- **1 — Partially correct**  
  The answer is generally correct but contains an important omission or a meaningful factual error.

- **2 — Correct**  
  The answer correctly addresses the question and includes all key information required by the reference answer. Minor wording differences or additional correct details do not reduce the score.

### Groundedness

Measures whether the claims in the generated answer are supported by the retrieved sources.

- **0 — Not grounded**  
  Important claims are unsupported by the retrieved sources or contradict them.

- **1 — Partially grounded**  
  The main answer is supported by the retrieved sources, but some claims are unsupported or go beyond the provided context.

- **2 — Fully grounded**  
  All important claims are directly or clearly supported by the retrieved sources. Paraphrases and straightforward conclusions from the sources are allowed.

### Answer relevance

Measures whether the generated answer directly and sufficiently addresses the user's question.

- **0 — Irrelevant**  
  The answer does not address the question or mostly contains unrelated information.

- **1 — Partially relevant**  
  The answer addresses the question but is incomplete, unnecessarily verbose, or contains noticeable irrelevant information.

- **2 — Relevant**  
  The answer directly and sufficiently addresses the question without significant irrelevant information.