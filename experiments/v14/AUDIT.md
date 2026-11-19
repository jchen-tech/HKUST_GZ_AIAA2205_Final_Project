# Local audit, 2026-11-18

The source was extracted from the teammate's `AIAA2205-v14-GitHub.zip` at Git commit `59b0094`.
Archive SHA-256: `fbc744d32f17b9cab5b43bb5b466990269b7e79c9ec0219f5bc88a6af708280d`.
The original README and results/scores.json are retained. The package contains no V13/V14 trained weights or per-image validation predictions; the V14 numbers have not been independently reproduced locally.

Findings:

- The reported V14 validation mean is 0.685742 versus V13 0.680969. The 1,000-image confirmation delta is +0.003621 with paired 95% interval [-0.000732, 0.008040]. The interval includes zero.
- The same validation partition has been used since V6 and appeared in subsequent experiments. It is not a fresh independent holdout; it cannot eliminate cumulative selection bias.
- The oracle mean 0.817799 selects candidates using reference descriptions. It is a diagnostic ceiling, never a deployable result or a submission.
- The V14 path fits its ranker on Training only; MiniLM is used for evaluation/validation selection, and Test uses saved selection weights. No prohibited pretrained text decoder or Test-label fitting was found in this path.
- V13 SFT updates only the Transformer decoder. DINO and the V12 visual adapter are frozen, so the result is not end-to-end visual encoder fine-tuning.
- `code/train_and_predict.py` unconditionally imported `fcntl`, preventing Windows startup. This extracted copy uses the root implementation's Windows/POSIX conditional lock instead. The archive remains unchanged.
- V14 training separates ground-truth captions from mismatched/synthetically edited captions, but deployment separates similar generated candidates. That distribution difference is a possible limitation, not a demonstrated bug.

The user subsequently supplied `v14.pt`, 188,959,646 bytes, SHA-256 `b505d48d62fe23b4412be80044e39fce303768026e19db360a79c41c0f290dd7`. Its vocabulary and frozen encoder tensors match V6 exactly after attention-key renaming. Transformers 5.x stores `q_proj/k_proj/v_proj/o_proj`; the local 4.57.6 loader expects `query/key/value/output.dense`. `code/dino_captioner.py` now converts those names against the actual model keys before strict loading, without changing tensor values. The local reproduction and subsequent fixed candidates are recorded under [V16](../v16/protocol.md).

Rebuilding all predecessors from V6 requires V9 Transformer, V11 feedback, V12 fine adapter, V13 SFT, then V14 ranker training. The supplied trained checkpoint avoids repeating this chain.
