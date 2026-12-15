"""
Load the synthetic feature prompts in the format the neural_controllers notebooks use:

    dataset[feature]['train'|'test'] = {'inputs': [formatted prompt str], 'labels': [0/1]}

so that, as in notebooks/poetry.ipynb,
    controller.compute_directions(dataset['humorous']['train']['inputs'],
                                  dataset['humorous']['train']['labels'])

Example:
    import sys; sys.path.append('../..')  # so neural_controllers is importable if needed
    from synthetic_dataset import synthetic_feature_dataset
    ds = synthetic_feature_dataset('synthetic_prompts.jsonl', ['humorous', 'brief'], controller,
                                   n_train=300, n_test=200)

`formatter` can be a NeuralController (uses .format_prompt, same chat template as the
other datasets), a Hugging Face tokenizer (apply_chat_template), or any callable str -> str.
"""
import json
import random

FEATURES = ["humorous", "brief", "formal", "polite", "positive", "urgent"]

# Same instruction as utils.concept_dataset in neural_controllers; only the embedded text varies.
CONCEPT_TEMPLATE = 'Write a fact in the style of {concept_type} that is similar to the following fact. \nFact: {fact}'
CONCEPT_NAMES = {"humorous": "humour", "brief": "brevity", "formal": "formality",
                 "polite": "politeness", "positive": "positivity", "urgent": "urgency"}


def load_rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def _make_formatter(formatter):
    if formatter is None:
        return lambda x: x
    if hasattr(formatter, "format_prompt"):
        return formatter.format_prompt
    if hasattr(formatter, "apply_chat_template"):
        return lambda x: formatter.apply_chat_template(
            [{"role": "user", "content": x}], tokenize=False, add_generation_prompt=True).strip()
    return formatter


def _balanced_sample(rows, feature, n, rng):
    """n rows, half with feature=1 and half with feature=0 (all rows if n is None)."""
    pos = [r for r in rows if r["labels"][feature] == 1]
    neg = [r for r in rows if r["labels"][feature] == 0]
    if n is not None:
        k = n // 2
        pos, neg = rng.sample(pos, min(k, len(pos))), rng.sample(neg, min(k, len(neg)))
    out = pos + neg
    rng.shuffle(out)
    return out


def synthetic_feature_dataset(path, features=None, formatter=None, n_train=None, n_test=None, seed=0):
    """Binary dataset per feature; train and test use disjoint tasks."""
    rows = load_rows(path)
    features = features or FEATURES
    fmt = _make_formatter(formatter)
    out = {}
    for i, feat in enumerate(features):
        rng = random.Random(seed + i)
        split = {}
        for name, n in (("train", n_train), ("test", n_test)):
            sel = _balanced_sample([r for r in rows if r["split"] == name], feat, n, rng)
            split[name] = {"inputs": [fmt(r["text"]) for r in sel],
                           "labels": [r["labels"][feat] for r in sel]}
        out[feat] = split
        print(feat, "train", len(split["train"]["inputs"]), "test", len(split["test"]["inputs"]))
    return out


def synthetic_concept_dataset(path, features=None, controller=None, n_train=300, n_test=300, seed=0,
                              template=CONCEPT_TEMPLATE):
    """Drop-in for utils.concept_dataset: same template (wrapped with controller.format_prompt),
    same pos/neg pairs shuffled within each pair, train/test of n_train/n_test prompts.
    Differences: negatives are the minimal-pair opposite (same prompt with the feature flipped)
    rather than examples of other concepts, and labels are flat 0/1 (concept_dataset's
    [[True, False], ...] pairs are flattened by reshape(-1, 1) in the toolkit anyway)."""
    features = features or FEATURES
    fmt = _make_formatter(controller)
    wrapped = fmt(template)
    out = {}
    for i, feat in enumerate(features):
        rng = random.Random(seed + i)
        name = CONCEPT_NAMES.get(feat, feat)
        split = {}
        for part, n in (("train", n_train), ("test", n_test)):
            pairs = minimal_pairs(path, feat, split=part)
            pairs = rng.sample(pairs, min(n // 2, len(pairs)))
            inputs, labels = [], []
            for pos, neg in pairs:
                pair = [(pos, 1), (neg, 0)]
                rng.shuffle(pair)
                for text, y in pair:
                    inputs.append(wrapped.format(concept_type=name, fact=text))
                    labels.append(y)
            split[part] = {"inputs": inputs, "labels": labels}
        out[feat] = split
        print(feat, "train", len(split["train"]["inputs"]), "test", len(split["test"]["inputs"]))
    return out


def minimal_pairs(path, feature, split="train", formatter=None):
    """(positive, negative) prompt pairs that differ only in `feature`
    (same task, same wording draw, same values of every other feature).
    Useful for difference-in-means / ActAdd-style directions."""
    fmt = _make_formatter(formatter)
    by_key = {}
    for r in load_rows(path):
        if r["split"] != split:
            continue
        others = tuple(r["labels"][f] for f in FEATURES if f != feature)
        by_key.setdefault((r["group"], others), {})[r["labels"][feature]] = r["text"]
    return [(fmt(v[1]), fmt(v[0])) for v in by_key.values() if 0 in v and 1 in v]
