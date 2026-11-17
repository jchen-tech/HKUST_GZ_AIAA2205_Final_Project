"""Check whether frozen image features distinguish caption-mentioned facts."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from keyword_captioning import STOPWORDS, WORD
from train_and_predict import atomic_write


# Explicit forms keep unrelated words with the same suffix out of the probe.
ACTION_FORMS = """
    stand stands standing stood
    sit sits sitting sat
    lie lies lying lay lays laying
    walk walks walking walked
    run runs running ran
    ride rides riding rode
    drive drives driving drove
    jump jumps jumping jumped
    play plays playing played
    hold holds holding held
    carry carries carrying carried
    wear wears wearing wore
    take takes taking took
    eat eats eating ate
    drink drinks drinking drank
    catch catches catching caught
    throw throws throwing threw
    chase chases chasing chased
    feed feeds feeding fed
    pull pulls pulling pulled
    push pushes pushing pushed
    hit hits hitting
    kick kicks kicking kicked
    read reads reading
    cut cuts cutting
    park parks parking parked
    fly flies flying flew
    land lands landing landed
    swim swims swimming swam
    surf surfs surfing surfed
    ski skis skiing skied
    pose poses posing posed
    look looks looking looked
    watch watches watching watched
    work works working worked
    climb climbs climbing climbed
    talk talks talking talked
    sleep sleeps sleeping slept
    sail sails sailing sailed
    float floats floating floated
    travel travels traveling travelling
    cross crosses crossing crossed
    wait waits waiting waited
    gather gathers gathering gathered
    move moves moving moved
    pass passes passing passed
"""
ACTIONS = {form: forms[0] for line in ACTION_FORMS.strip().splitlines()
           for forms in (line.split(),) for form in forms}
TRANSITIVE = frozenset("ride drive play hold carry wear take eat drink catch throw chase feed "
                       "pull push hit kick read cut watch cross pass".split())
AUXILIARIES = frozenset("is are was were be been being".split())
PREPOSITIONS = frozenset("above across around at behind below beneath beside by down for from "
                         "in inside into near of on onto out outside over through to toward "
                         "under underneath up upon with within".split())
COLORS = frozenset("black blue brown gray green grey orange pink purple red white yellow".split())
MODIFIERS = frozenset("large little small tall young old big tiny several multiple many few "
                      "some other smiling happy short long empty full left right".split()) | COLORS
COUNT_WORDS = {word: str(i) for i, word in enumerate(
    "zero one two three four five six seven eight nine ten".split()) if i}
IRREGULAR_HEADS = {"men": "man", "women": "woman", "children": "child", "persons": "person",
                  "people": "person", "mice": "mouse", "geese": "goose", "buses": "bus",
                  "glasses": "glasses", "skis": "ski", "horses": "horse"}
COLLECTIVES = frozenset("group herd pair crowd flock bunch team pack photo picture image view".split())
FRAMES = (("a", "close", "up", "of"), ("a", "closeup", "of"), ("a", "photo", "of"),
          ("a", "picture", "of"), ("an", "image", "of"), ("a", "view", "of"))
RELATIONS = (
    (("to", "the", "left", "of"), "left_of"), (("to", "the", "right", "of"), "right_of"),
    (("in", "front", "of"), "in_front_of"), (("on", "top", "of"), "on_top_of"),
    (("next", "to"), "next_to"), (("behind",), "behind"), (("under",), "under"),
    (("underneath",), "under"), (("beneath",), "under"), (("below",), "under"),
    (("above",), "above"), (("over",), "above"), (("beside",), "next_to"),
    (("near",), "near"), (("inside",), "inside"), (("outside",), "outside"),
    (("through",), "through"), (("on",), "on"), (("in",), "in"),
)


def _singular(word):
    if word in IRREGULAR_HEADS:
        return IRREGULAR_HEADS[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zzes")):
        return word[:-2]
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word


def _entity(words):
    """Extract a conservative head from the first noun-phrase-like span."""
    head = None
    for pos, word in enumerate(words):
        if head is not None and (word in {"and", "or"} or word in ACTIONS):
            break
        if word in PREPOSITIONS or word in AUXILIARIES:
            if word == "of" and head in COLLECTIVES and pos == 2:
                head = None
                continue
            break
        if ((word not in STOPWORDS or word in {"photo", "picture", "photograph"})
                and word not in MODIFIERS and word not in COUNT_WORDS
                and word not in ACTIONS and word.isalpha() and not word.endswith("ly")):
            head = _singular(word)
    return head


def caption_facts(caption):
    """Return canonical, weakly labeled caption phrases with explicit families."""
    words = tuple(WORD.findall(caption.lower().split(".", 1)[0]))
    for prefix in FRAMES:
        if words[:len(prefix)] == prefix:
            words = words[len(prefix):]
            break
    if not words:
        return frozenset()
    # Prefer a verb introduced by an auxiliary over a participle modifying
    # the subject (e.g. "a man wearing a hat is riding a horse").
    explicit = [i for i, word in enumerate(words) if i > 1 and word in ACTIONS
                and words[i - 1] in AUXILIARIES]
    ordinary = [i for i, word in enumerate(words) if i > 1 and word in ACTIONS
                and words[i - 1] not in {"a", "an", "the"}]
    action_pos = next(iter(explicit or ordinary), len(words))
    subject = _entity(words[:action_pos])
    if not subject:
        return frozenset()
    facts = {("subject", subject)}
    leading = words[1] if words[0] in {"a", "an", "the"} and len(words) > 1 else words[0]
    count = COUNT_WORDS.get(leading, leading if leading in COUNT_WORDS.values() else None)
    if count:
        facts.add(("count", count))
        facts.add(("subject_count", subject, count))
    if action_pos < len(words):
        action = ACTIONS[words[action_pos]]
        facts.update({("action", action), ("subject_action", subject, action)})
        # Direct objects only. "driving under a bridge" labels a relation,
        # whereas "driving a bus" labels the action-object phrase.
        if action in TRANSITIVE:
            obj = _entity(words[action_pos + 1:])
            if obj and obj != subject:
                facts.add(("action_object", action, obj))
        relation_start = action_pos + 1
    else:
        relation_start = next((i for i, word in enumerate(words)
                               if word in PREPOSITIONS and word != "of"), len(words))
    pos = relation_start
    while pos < len(words):
        for pattern, relation in RELATIONS:
            if words[pos:pos + len(pattern)] != pattern:
                continue
            obj = _entity(words[pos + len(pattern):])
            if obj and obj != subject:
                facts.update({("relation", relation), ("subject_relation", subject, relation),
                              ("relation_object", relation, obj)})
            pos += len(pattern)
            break
        else:
            pos += 1
    return frozenset(facts)


class GroundingProbe(nn.Module):
    """Combine the whole-image token with mean and peak regional evidence."""

    def __init__(self, feature_dim, labels):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 128), nn.GELU())
        self.predict = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, labels))

    def forward(self, features):
        tokens = self.embed(features)
        regions = tokens[:, 1:]
        summary = torch.cat((tokens[:, 0], regions.mean(1), regions.amax(1)), dim=-1)
        return self.predict(summary)


def _check(features, captions):
    if features.ndim != 3 or features.shape[1] < 2 or len(features) != len(captions) or len(features) < 2:
        raise ValueError("Supply at least two aligned captions and feature rows with global and regional tokens")


def fit_grounding_probe(train_features, captions, *, epochs=8, min_support=8, device=None):
    """Fit only on the provided training captions and corresponding image features."""
    _check(train_features, captions)
    if epochs < 1 or min_support < 1:
        raise ValueError("Use positive values for epochs and minimum training support")
    facts = [caption_facts(caption) for caption in captions]
    counts = Counter(fact for row in facts for fact in row)
    labels = sorted(fact for fact, count in counts.items() if count >= min_support)
    if not labels:
        raise ValueError("No phrases reached the minimum training support")
    lookup = {fact: i for i, fact in enumerate(labels)}
    targets = torch.zeros((len(facts), len(labels)), dtype=torch.bool)
    for i, row in enumerate(facts):
        targets[i, [lookup[fact] for fact in row if fact in lookup]] = True
    # Rows with no supported fact are unavailable supervision rather than
    # all-negative examples.
    observed = torch.where(targets.any(1))[0]
    n = len(observed)
    positive_counts = targets.sum(0).float()
    positive_weight = ((n - positive_counts).clamp_min(1) / positive_counts).sqrt().clamp(1, 16)
    device = torch.device(device or "cpu")
    generator = torch.Generator().manual_seed(2026)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        model = GroundingProbe(train_features.shape[-1], len(labels)).to(device)
    weight = positive_weight.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    for epoch in range(1, epochs + 1):
        total = torch.zeros((), device=device)
        for indices in observed[torch.randperm(n, generator=generator)].split(96):
            image = train_features[indices.to(train_features.device)].to(device=device, dtype=torch.float32)
            target = targets[indices].to(device=device, dtype=torch.float32)
            logits = model(image)
            row_loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            row_loss.backward()
            optimizer.step()
            total += row_loss.detach() * len(indices)
        loss = total.item() / n
        if not math.isfinite(loss):
            raise ValueError("Nonfinite grounding probe training loss")
        history.append(loss)
        print(f"Grounding probe epoch {epoch}/{epochs}: loss {loss:.5f}", flush=True)
    schema = dict(labels=labels, training_counts=[int(counts[label]) for label in labels],
                  positive_weight=positive_weight.tolist(), training_images=len(captions),
                  training_images_with_supported_fact=n, feature_dim=train_features.shape[-1],
                  min_support=min_support)
    return model.eval(), schema, history


@torch.inference_mode()
def evaluate_grounding_probe(model, schema, valid_features, captions, *, device=None):
    """Rank mentioned facts above confusable alternatives; no validation fitting."""
    _check(valid_features, captions)
    device = torch.device(device or "cpu")
    adjust = torch.tensor(schema["positive_weight"]).log()
    # Invert the shift due to weighted BCE so classes can compete in the same
    # ranking. Prior-only and shuffled-image controls use the same candidates.
    model.eval()
    logits = torch.cat([model(batch.to(device=device, dtype=torch.float32)).cpu() - adjust
                        for batch in valid_features.split(96)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite grounding probe validation score")
    labels = [tuple(label) for label in schema["labels"]]
    lookup = {fact: i for i, fact in enumerate(labels)}
    counts = schema["training_counts"]
    groups = defaultdict(list)
    for j, label in enumerate(labels):
        groups[label[:-1]].append(j)
    n = len(captions)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(2027))
    other = torch.empty_like(perm)
    other[perm] = perm.roll(1)

    mentions, supported, images, supported_images = Counter(), Counter(), Counter(), Counter()
    pairs = defaultdict(list)
    for i, caption in enumerate(captions):
        facts = caption_facts(caption)
        for family in {fact[0] for fact in facts}:
            images[family] += 1
        known = {lookup[fact] for fact in facts if fact in lookup}
        for family in {labels[j][0] for j in known}:
            supported_images[family] += 1
        for fact in sorted(facts):
            family = fact[0]
            mentions[family] += 1
            if fact not in lookup:
                continue
            supported[family] += 1
            positive = lookup[fact]
            # For pairs, negative phrases share the subject, action, or
            # relation prefix. Frequency matching limits popularity bias.
            rivals = [j for j in groups[fact[:-1]] if j not in known]
            rivals.sort(key=lambda j: (abs(math.log(counts[j] / counts[positive])), j))
            pairs[family].extend((i, positive, j) for j in rivals[:4])

    def accuracy(first, second):
        return float(((first > second).float() + 0.5 * (first == second).float()).mean())

    frequencies = torch.tensor(counts)
    families = {}
    for family in sorted(mentions):
        examples = pairs[family]
        metrics = dict(mention_count=mentions[family], supported_mentions=supported[family],
                       images_with_mentions=images[family], images_with_supported_mentions=supported_images[family],
                       comparisons=len(examples), images_in_comparison=len({i for i, _, _ in examples}))
        if examples:
            i, positive, negative = torch.tensor(examples).T
            aligned = accuracy(logits[i, positive], logits[i, negative])
            shuffled = accuracy(logits[other[i], positive], logits[other[i], negative])
            metrics.update(pair_accuracy=aligned, shuffled_image_pair_accuracy=shuffled,
                           aligned_minus_shuffled=aligned - shuffled,
                           frequency_pair_accuracy=accuracy(frequencies[positive], frequencies[negative]))
        families[family] = metrics
    return dict(validation_images=n, labels=len(labels), families=families,
                controls="Frequency-matched training alternatives; shuffled images and training-frequency ranking.",
                limitation="Phrases come from one reference per image. An unmentioned alternative can still be true; "
                           "these scores measure recoverable caption evidence, not exhaustive ground truth.")


def run_probe(train_visual, train_captions, valid_visual, valid_captions, device, run,
              *, epochs=8, min_support=8):
    """Fit a probe, evaluate it, and write reports and reusable learned weights."""
    model, schema, history = fit_grounding_probe(train_visual, train_captions, epochs=epochs,
                                                 min_support=min_support, device=device)
    report = evaluate_grounding_probe(model, schema, valid_visual, valid_captions, device=device)
    report.update(training_images=schema["training_images"],
                  training_images_with_supported_fact=schema["training_images_with_supported_fact"],
                  epochs=epochs, min_training_support=min_support, training_loss=history)
    run = Path(run)
    checkpoint = dict(schema=schema,
                      model={name: value.detach().cpu() for name, value in model.state_dict().items()})
    atomic_write(run / "probe.pt", lambda path: torch.save(checkpoint, path))
    atomic_write(run / "probe_scores.json", lambda path: path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"))
    return report
