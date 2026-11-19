# V17 evaluation protocol

Source: the team's DINOv3 relational V16, 16×16 spatial grid, 257 tokens, original checkpoint 195,656,376 bytes (SHA-256 `6335310a91612612f8bd90f03ff66a62e7af6ff8f18865d046da15064d5a6e36`). Use the 257-token ZIP's grid extraction. Freeze the existing encoder, relational decoder, and ranker.

Use the unmodified V16 beam search with widths 3 and 12 and saved ranker/consensus weights as the reference. Check a cached implementation on the same widths. Compare two quality candidates: (a) merge widths 3, 12 and 24, apply the existing V16 ranker; (b) add fixed 0.15 times per-image content-word evidence to (a). Train only the small ridge regression head on the 12,000 Training descriptions and frozen image summaries. Min document frequency 12, ridge 0.1 times training size, evidence clipped to ±2. No language pretraining or MiniLM in generation or fitting.

On the existing 1,500-image development partition, choose among original V16 and the two quality candidates; freeze file hashes before scoring the remaining 1,000. Retain the candidate only if the confirmation mean difference against V16 is positive; report its paired interval even when it crosses zero. The historical partition was already used for checkpoint selection. All comparisons are development results. Evaluate Test only after selecting the deployed configuration.

Measure end-to-end decoding time (excluding feature extraction) for matching beams and the selected recipe; use the same device/batches and report any changed captions caused by floating-point order. Keep the full serialized model below 200,000,000 bytes.
