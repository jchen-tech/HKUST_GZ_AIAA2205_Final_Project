# V15 fixed experiment, declared before scoring

- Starting point: locally reproducible V6 DINOv2-Base, 336px, 65 tokens, GRU. The V14 archive contains code and aggregate scores, but no model or per-image predictions; its reported 0.685742 is not a locally verified comparison.
- Train one fresh two-layer Transformer for 16 epochs on all 12,000 **Training** captions, exactly the V9 decoder recipe (seed 2026). Freeze the image encoder. No pretrained text weights, external labels, or MiniLM in training/inference.
- Compare the saved V6 GRU, the new Transformer, and one fixed **50:50 probability ensemble**. Reuse the same image encoder and vocabulary. Beam width 3. No ensemble-weight or epoch search.
- Selection: existing SHA256(`aiaa-v5-20261116/` + image_id) order; first 1,500 validation images choose between the two new candidates and baseline. Lock selection before examining the remaining 1,000. Report all candidates and paired bootstrap intervals.
- This validation split has already been used in V6–V14. It is **not an independent holdout** and cannot remove cumulative validation overfitting. Bootstrap reflects image sampling conditional on these weights, not variability across training seeds.
- Read Test images only after selection is locked; no test labels or test-based model selection. Check 2,625 unique IDs, nonempty captions, and serialized complete checkpoint below 200,000,000 bytes.
- Preserve the previous model if measured improvements do not justify replacing it. Never treat oracle candidate selection as a deployable score.
