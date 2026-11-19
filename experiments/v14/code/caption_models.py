"""Image encoders, restoration, and word decoders for AIAA 2205."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from image_hierarchy import CHANNELS, DEFAULT_THRESHOLDS, ImageHierarchy


PAD, BOS, EOS, UNK = range(4)
MAX_WORDS = 30
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
ARCHITECTURES = ("baseline", "spatial", "restoration", "hierarchical")


@torch.no_grad()
def beam_search(batch, vocab_size, device, step, reorder=None, rewards=None, width=8):
    """Search with length-normalized scores, optionally reordering recurrent state.

    The step callback takes the latest words [batch*width, 1] and generated
    sequences [batch, width, time] and returns logits [batch*width, vocab].
    The caller prepares any expanded state using the effective beam width.
    """
    if width < 1 or width > vocab_size - 4:
        raise ValueError("Beam width must be positive and no larger than the content vocabulary")
    words = torch.full((batch * width, 1), BOS, device=device)
    sequences = torch.empty((batch, width, 0), dtype=torch.long, device=device)
    scores = torch.full((batch, width), float("-inf"), device=device)
    scores[:, 0] = 0
    lengths = torch.zeros_like(scores, dtype=torch.long)
    finished = torch.zeros_like(scores, dtype=torch.bool)
    offsets = torch.arange(batch, device=device).unsqueeze(1) * width

    for position in range(MAX_WORDS):
        logits = step(words, sequences)
        log_probs = logits.log_softmax(dim=-1).view(batch, width, vocab_size)
        log_probs[..., [PAD, BOS, UNK]] = float("-inf")
        if position == 0:
            log_probs[..., EOS] = float("-inf")
        log_probs.masked_fill_(finished.unsqueeze(-1), float("-inf"))
        log_probs[..., EOS] = log_probs[..., EOS].masked_fill(finished, 0)

        candidate_lengths = lengths + (~finished).long()
        penalty = ((5 + candidate_lengths) / 6).pow(0.7).unsqueeze(-1)
        candidates = scores.unsqueeze(-1) + log_probs
        if rewards is not None:
            unused = rewards.unsqueeze(1).expand(-1, width, -1).clone()
            unused.scatter_(2, sequences, 0.0)
            candidates = candidates + unused
        choices = (candidates / penalty).flatten(1).topk(width, dim=1).indices
        parents, next_words = choices // vocab_size, choices % vocab_size
        scores = candidates.flatten(1).gather(1, choices)
        lengths = candidate_lengths.gather(1, parents)
        history = parents.unsqueeze(-1).expand(-1, -1, position)
        sequences = torch.cat((sequences.gather(1, history), next_words.unsqueeze(-1)), dim=-1)
        finished = finished.gather(1, parents) | next_words.eq(EOS)
        if reorder is not None:
            reorder((parents + offsets).flatten())
        words = next_words.reshape(-1, 1)
        if finished.all():
            break

    normalized = scores / ((5 + lengths) / 6).pow(0.7)
    return sequences, normalized


class Captioner(nn.Module):
    """Original global-feature baseline, including its checkpoint format."""

    restorer = None

    def __init__(self, size, pretrained=False):
        super().__init__()
        self.encoder = resnet18(weights=WEIGHTS if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.encoder.requires_grad_(False)
        self.initial = nn.Linear(512, 256)
        self.embedding = nn.Embedding(size, 256, padding_idx=PAD)
        self.decoder = nn.GRU(256, 256, batch_first=True)
        self.output = nn.Linear(256, size)

    def encode_images(self, images):
        return self.encoder(images)

    def forward(self, features, words):
        hidden = self.initial(features).tanh().unsqueeze(0)
        states, _ = self.decoder(self.embedding(words), hidden)
        return self.output(states)

    @torch.no_grad()
    def generate(self, features):
        hidden = self.initial(features).tanh().unsqueeze(0)
        words = torch.full((len(features), 1), BOS, device=features.device)
        generated = []
        for index in range(MAX_WORDS):
            states, hidden = self.decoder(self.embedding(words), hidden)
            scores = self.output(states)
            scores[..., [PAD, BOS, UNK]] = float("-inf")
            if index == 0:
                scores[..., EOS] = float("-inf")
            words = scores.argmax(dim=-1)
            generated.append(words)
        return torch.cat(generated, dim=1).cpu().tolist()


class ResidualRestorer(nn.Module):
    """Apply the same small CNN twice to predict bounded RGB corrections."""

    def __init__(self):
        super().__init__()
        self.correction = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )
        # Begin as an identity map so the module learns corrections from zero.
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, images):
        for _ in range(2):
            correction = 0.075 * self.correction(images).tanh()
            images = (images + correction).clamp(0, 1)
        return images


class SpatialCaptioner(nn.Module):
    """Condition each word prediction on an attended set of CNN regions."""

    def __init__(self, size, pretrained=False, restore=False):
        super().__init__()
        backbone = resnet18(weights=WEIGHTS if pretrained else None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.encoder.requires_grad_(False)
        normalization = WEIGHTS.transforms()
        self.register_buffer("image_mean", torch.tensor(normalization.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(normalization.std).view(1, 3, 1, 1), persistent=False)
        self.regions = nn.Linear(512, 256)
        self.initial = nn.Linear(256, 256)
        self.embedding = nn.Embedding(size, 256, padding_idx=PAD)
        self.decoder = nn.GRU(256, 256, batch_first=True)
        self.query = nn.Linear(256, 256, bias=False)
        self.output = nn.Linear(512, size)
        self.restorer = ResidualRestorer() if restore else None

    def encode_images(self, images):
        if self.restorer is not None:
            images = self.restorer(images)
        feature_map = self.encoder((images - self.image_mean) / self.image_std)
        pooled = F.avg_pool2d(feature_map, kernel_size=3, stride=2, padding=1, count_include_pad=False)
        return pooled.flatten(2).transpose(1, 2)

    def word_bias(self, features):
        return None

    def generation_rewards(self, features):
        return None

    def decode(self, words, hidden, regions, keys, bias=None):
        states, hidden = self.decoder(self.embedding(words), hidden)
        scores = torch.bmm(self.query(states), keys) / 16  # sqrt of the region dimension
        context = torch.bmm(scores.softmax(dim=-1), regions)
        logits = self.output(torch.cat((states, context), dim=-1))
        if bias is not None:
            logits = logits + bias.unsqueeze(1)
        return logits, hidden

    def forward(self, features, words):
        regions = self.regions(features).relu()
        hidden = self.initial(regions.mean(dim=1)).tanh().unsqueeze(0)
        logits, _ = self.decode(words, hidden, regions, regions.transpose(1, 2), self.word_bias(features))
        return logits

    def generate(self, features):
        """Keep up to three candidate sentences and return the highest-ranked one."""
        sequences, _ = self._beam(features, width=3)
        return sequences[:, 0].cpu().tolist()

    def generate_candidates(self, features, width=8):
        """Return token sequences and length-normalized scores in beam order."""
        sequences, scores = self._beam(features, width)
        return sequences.cpu().tolist(), scores.cpu().tolist()

    @torch.no_grad()
    def _beam(self, features, width):
        batch = len(features)
        vocab_size = self.output.out_features
        width = min(width, vocab_size - 4)
        regions = self.regions(features).relu()
        hidden = self.initial(regions.mean(dim=1)).tanh().unsqueeze(0).repeat_interleave(width, dim=1)
        regions = regions.repeat_interleave(width, dim=0)
        keys = regions.transpose(1, 2)
        bias = self.word_bias(features)
        if bias is not None:
            bias = bias.repeat_interleave(width, dim=0)
        rewards = self.generation_rewards(features)

        def step(words, sequences):
            nonlocal hidden
            logits, hidden = self.decode(words, hidden, regions, keys, bias)
            return logits[:, 0]

        def reorder(parents):
            nonlocal hidden
            hidden = hidden.index_select(1, parents)

        return beam_search(batch, vocab_size, features.device, step, reorder, rewards, width)


class HierarchicalCaptioner(SpatialCaptioner):
    """Use coarse and fine prototypes to adjust the shared decoder's word scores."""

    def __init__(self, size, pretrained, thresholds, state):
        super().__init__(size, pretrained=pretrained, restore=True)
        s1_count = len(state["hierarchy.s1"]) - 1 if state is not None else 0
        s2_count = len(state["hierarchy.s2"]) - 1 if state is not None else 0
        self.hierarchy = ImageHierarchy(s1_count, s2_count, thresholds)
        self.category_bias = nn.Sequential(
            nn.Linear(3 * CHANNELS, 64, bias=False),
            nn.ReLU(),
            nn.Linear(64, size, bias=False),
        )
        nn.init.zeros_(self.category_bias[-1].weight)

    def word_bias(self, features):
        parent, child = self.hierarchy.route(features)
        hints = torch.cat((self.hierarchy.s1[parent], self.hierarchy.s2[child]), dim=1)
        return self.category_bias(hints)


def build_captioner(architecture, size, pretrained=False, *, thresholds=DEFAULT_THRESHOLDS, state=None):
    if architecture == "baseline":
        return Captioner(size, pretrained=pretrained)
    if architecture in {"spatial", "restoration"}:
        return SpatialCaptioner(size, pretrained=pretrained, restore=architecture == "restoration")
    if architecture == "hierarchical":
        return HierarchicalCaptioner(size, pretrained, thresholds, state)
    raise ValueError(f"Unknown model architecture: {architecture}")
