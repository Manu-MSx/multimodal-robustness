"""Fashion category phrase matcher. Character offsets use the original string."""
from collections import defaultdict
from dataclasses import dataclass

FLAGS = ("own", "any", "other", "multiple_distinct")


def words(text):
    """Casefold alphanumeric runs while keeping offsets in the original Python string."""
    result, word = [], []
    start = end = 0
    for i, char in enumerate(text):
        for folded in char.casefold():
            if folded.isalnum():
                if not word:
                    start = i
                word.append(folded)
                end = i + 1
            elif word:
                result.append(("".join(word), start, end))
                word.clear()
    if word:
        result.append(("".join(word), start, end))
    return result


@dataclass(frozen=True, order=True)
class Hit:
    start: int
    end: int
    target: int
    kind: str
    phrase: str


def dictionary(labels, aliases):
    by_first = defaultdict(list)
    for i, label in enumerate(labels):
        for phrase in (label, *aliases.get(label, [])):
            seq = tuple(w for w, _, _ in words(phrase))
            by_first[seq[0]].append((seq, i, "canonical" if phrase == label else "alias", phrase))
    return by_first


def occurrences(tokens, dictionary_index):
    sequence = tuple(word for word, _, _ in tokens)
    result = []
    for i, (word, start, _) in enumerate(tokens):
        for phrase_words, target, kind, phrase in dictionary_index.get(word, ()):
            j = i + len(phrase_words)
            if sequence[i:j] == phrase_words:
                result.append(Hit(start, tokens[j - 1][2], target, kind, phrase))
    return sorted(result)


def visible(hit, left, right):
    return left <= hit.start and hit.end <= right


def flags(hits, target):
    keys = {h.target for h in hits}
    return dict(zip(FLAGS, (target in keys, bool(keys), bool(keys - {target}), len(keys) > 1), strict=True))
