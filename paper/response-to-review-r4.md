# Response to review: revision 4

All five points are addressed.

## 1. Larger evaluation set
- 124 → 435 requests: 195 new ones over all eleven intents and 116 out-of-scope requests from MASSIVE.
- The 195 were written and labelled by an AI assistant, and nobody confirmed the labels. The paper says so
  and reports no agreement between annotators. A second AI's labels change the level by 3–5 points, not the ranking.
- Exact accuracy with the grammar: base 82.8% (was 88.7% on 124), adapter 89.0% (was 96.8%), Ollama 87.8%.
- **Changed conclusions.** The old set overstated both R2 results. Ollama is significantly more accurate than R2's
  base model (p = 0.0021) and level with the adapter (p = 0.58); revision 3 said that R2 and Ollama were equal
  and that the adapter was better. The adapter also misses more refusals (25 against 13).

## 2. Other hardware
Measured on an NVIDIA Tesla T4 (Google Colab), all 435 requests included. The prefix cache makes the first token
20.9× faster (19.8× on the M4), and a saved cache makes it 9.8× faster after a restart (1.18 s against 11.62 s).
413 (base) and 429 (adapter) of 435 decisions are identical to the M4's. R2 is much slower in absolute terms on the T4;
SGLang is much faster on the same card, so the software matters, but it also used half-precision weights and we did not separate the causes. No other Apple silicon was measured: GitHub had no free Mac runner.

## 3. Prompt Cache and SGLang
With one user and one fixed prefix, all three designs skip the same prefill, so warm cost is equal in the model.
They differ after a restart. For 50 requests and 5 restarts a day, waiting for first tokens adds up to 3.5 s with a
persistent cache and 10.6 s with an in-memory one. This is a calculation from R2's measured times.
SGLang was also measured on the T4: 48 ms warm and 320 ms for the first request after a restart. Its prefill is so fast that a
saved cache could save at most about 0.27 s per restart, so R2's persistence is an advantage where prefill is slow, not in
general. Prompt Cache was analysed, not run. In a separate
experiment, reusing the adapter's cache for the base model changed 23 of 124 decisions without an error, though not the accuracy.

## 4. Useful Accuracy
As defined in revision 3 it equals intent accuracy in every case, so it added no information. The paper now
gives the formula of every metric with a worked example, and a strict version that counts a different
parameter only if its effect is the same: 83.7% base, 89.7% adapter.

## 5. 82 ms and 154 ms
Both numbers were wrong as described. 82 ms was the whole warm-up: about 8 ms of loading plus one generated token.
154 ms was 82 + 72, which counts a token twice, and it was never measured. With 20 new processes per condition,
the first token takes 104 ms with a saved cache (153 ms from a cold disk) and 1,519 ms without, model loading
excluded. From process start it takes 2.65 s and 4.09 s.
