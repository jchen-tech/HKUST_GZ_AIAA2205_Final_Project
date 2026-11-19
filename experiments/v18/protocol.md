# V18 evaluation plan, fixed before scoring

Start from the released DINOv3-based V17 (Git `1a532bd`, full checkpoint SHA-256 `2ba9c1ec3c2d77e7512e06edf66a2c965d187e78177223aae48d090095723e58`). Use identical weights throughout. No parameter fitting, external labels, or language models for generation. The additional view is a true horizontal flip of the resized pixels before encoding by the frozen DINOv3.

1. **v17**: reproduce the original V17 candidates and ranking, then check the full CSV hash.
2. **lean**: keep only width 24, with the original V17 learned ranker, agreement, and keyword evidence. Test whether the two smaller searches justify their cost.
3. **view**: keep the V17 candidate pool, add half of (flipped-view log probability minus original-view log probability) to each beam score. Use identical teacher-forcing prefixes and the original length penalty; keep original scores for captions containing the words `left` or `right`.
4. **grounded**: same cross-view sentence score as `view`, also average the two image-specific V17 keyword scores; preserve original keyword evidence for a direction-sensitive sentence.
5. **fused**: horizontally reverse the columns of the flipped 16×16 feature grid to align its spatial layout, average the two CLS and aligned region vectors, then use regular V17 generation and reranking on this single combined view. No directional words are rewritten.

Rank all five systems by mean MiniLM on the historical 1,500-image selection partition, with V17 first on a tie. Record file hashes and winner before scoring the other 1,000 images. Accept a challenger only if its confirmation mean exceeds V17; otherwise retain V17. Report all candidates, paired bootstrap intervals, keyword micro F1, and timing with feature preparation distinguished from decoding. The validation data have been reused since earlier versions; this is a development comparison. Use Test only with the locked recipe. Full checkpoint must be below 200,000,000 bytes.
