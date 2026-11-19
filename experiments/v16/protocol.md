# V16 protocol: fixed follow-up after receiving V14 weights

On 2026-11-18 the user supplied the previously missing V14 checkpoint (SHA-256 b505d48d62fe23b4412be80044e39fce303768026e19db360a79c41c0f290dd7). This follow-up is declared before scoring its outputs. V15 has already scored 0.69066578; the validation set and its confirmation subset are reused, not fresh independent evidence.

1. Reproduce V14 inference using its saved beam width 12 and saved ranker/consensus weights (0.15, 0.60). Translate only the encoder attention key names between Transformers versions; assert exact encoder tensor identity with V6 and exact vocabulary identity.
2. Fixed new candidate A: 50:50 next-token probability mixture of V6 GRU and V14's V13-SFT Transformer. The GRU receives the raw 65 tokens; Transformer receives V12-adapted 65 tokens. Share the frozen encoder. Beam width 3.
3. Fixed new candidate B: generate beams 3 and 12 with that same mixture, then use V14's existing ranker and weights, without fitting or grid search. The ranker receives adapted visual features.
4. Compare these two candidates, reproduced V14 and existing V15 on the existing 1,500-image selection partition. Lock the best output and checkpoint before scoring the remaining 1,000. Report paired comparisons against both V14 and V15, with the explicit reused-validation limitation.
5. No new gradient training, no MiniLM used during generation, no Test-based selection, no oracle selection. Only after locking the winner, generate all 2,625 Test rows. Require full serialized model under 200,000,000 bytes.
