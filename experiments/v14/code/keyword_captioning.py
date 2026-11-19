"""Training-only keyword labels and asymmetric multi-label loss."""
from collections import Counter
import re

import torch
from torch.nn import functional as F

STOPWORDS = frozenset("""
    a an the this that these those some any each one it its they their he she
    his her we you i our my there who which what is are was were be been being
    have has had do does did can could will would may might must should
    in on at to of for from by with and or but as if than then
    about after before during while also very
    image images photo photos photograph photographs picture pictures
    shown showing shows seen appears
""".split())
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")


def content_words(caption):
    """Return distinct lowercase content word forms without stemming."""
    return set(WORD.findall(caption.lower())) - STOPWORDS


def training_keywords(vocab, captions, *, min_images=8):
    """Select words that occur in enough distinct training captions."""
    counts = Counter(word for caption in captions for word in content_words(caption))
    return [index for index, word in enumerate(vocab) if index >= 4 and counts[word] >= min_images]


def keyword_targets(encoded, keyword_ids, vocab_size):
    present = torch.zeros((len(encoded), vocab_size), dtype=torch.bool)
    present.scatter_(1, encoded, True)
    return present[:, keyword_ids]


def asymmetric_keyword_loss(logits, labels):
    """Downweight easy negatives in sparse image-level keyword targets."""
    positive = F.softplus(-logits)
    negative_prob = (logits.sigmoid() - 0.05).clamp(0.0, 1.0 - 1e-6)
    negative = -negative_prob.detach().pow(4) * torch.log1p(-negative_prob)
    loss = torch.where(labels, positive, negative)
    return loss.sum() / labels.sum().clamp_min(1)
