"""How much two topics overlap, shared by the monthly pipeline and the importer.

Two measures per pair of topics:
  - keyword overlap: how many of their (15) keywords they share;
  - shared papers: papers assigned to both, as a share of each topic's papers.

On top of these:
  - RELATED topics (the topic page's "Related topics" panel, built by
    import_notebook_outputs.py): >= RELATED_MIN_KEYWORDS shared keywords, or
    more than RELATED_MIN_PAPER_SHARE of the smaller topic's papers shared.
  - DUPLICATE topics (merged by update_data_monthly.py before papers are
    assigned): at least DUPLICATE_MIN_SHARE_SMALLER of the smaller topic's
    papers AND at least DUPLICATE_MIN_SHARE_LARGER of the larger topic's
    papers shared. Requiring both directions keeps a small subtopic that
    sits inside a broad topic separate. Shared keywords aren't used: on the
    November 2026 corpus, topics with near-identical paper sets typically
    shared only 1-6 of 15 keywords.

Plain Python (no numpy), so the importer needs nothing beyond the standard
library.
"""
from collections import Counter
from itertools import combinations

RELATED_MIN_KEYWORDS = 8
RELATED_MIN_PAPER_SHARE = 0.5
DUPLICATE_MIN_SHARE_SMALLER = 0.8
DUPLICATE_MIN_SHARE_LARGER = 0.5


class Pair:
    """Overlap between topics a < b."""
    __slots__ = ("a", "b", "keyword_overlap", "shared_papers", "n_a", "n_b")

    def __init__(self, a, b, keyword_overlap, shared_papers, n_a, n_b):
        self.a, self.b = a, b
        self.keyword_overlap, self.shared_papers = keyword_overlap, shared_papers
        self.n_a, self.n_b = n_a, n_b

    def share_of(self, topic):
        """Shared papers as a share of `topic`'s papers (a or b)."""
        n = self.n_a if topic == self.a else self.n_b
        return self.shared_papers / n if n else 0.0

    @property
    def share_of_smaller(self):
        smaller = min(self.n_a, self.n_b)
        return self.shared_papers / smaller if smaller else 0.0

    @property
    def share_of_larger(self):
        larger = max(self.n_a, self.n_b)
        return self.shared_papers / larger if larger else 0.0

    @property
    def is_related(self):
        return (self.keyword_overlap >= RELATED_MIN_KEYWORDS
                or self.share_of_smaller > RELATED_MIN_PAPER_SHARE)

    @property
    def is_duplicate(self):
        return (self.share_of_smaller >= DUPLICATE_MIN_SHARE_SMALLER
                and self.share_of_larger >= DUPLICATE_MIN_SHARE_LARGER)


def topic_pairs(paper_topic_lists, keywords):
    """Every pair of topics sharing at least one paper or keyword.

    paper_topic_lists: iterable with, per paper, the topic ids it's assigned to.
    keywords: {topic id: list of keywords}; topics without papers count as size 0.
    """
    sizes, shared = Counter(), Counter()
    for topics in paper_topic_lists:
        topics = sorted(set(topics))
        sizes.update(topics)
        shared.update(combinations(topics, 2))
    kw_sets = {t: {k.lower() for k in kws} for t, kws in keywords.items()}
    ids = sorted(set(kw_sets) | set(sizes))
    pairs = []
    for i, a in enumerate(ids):
        kw_a = kw_sets.get(a, set())
        for b in ids[i + 1:]:
            kw = len(kw_a & kw_sets.get(b, set()))
            n_shared = shared.get((a, b), 0)
            if kw or n_shared:
                pairs.append(Pair(a, b, kw, n_shared, sizes.get(a, 0), sizes.get(b, 0)))
    return pairs


def duplicate_groups(pairs):
    """Groups (lists of >= 2 topic ids, each sorted) of topics connected by
    duplicate pairs, largest group first."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if p.is_duplicate:
            parent[find(p.a)] = find(p.b)
    groups = {}
    for t in parent:
        groups.setdefault(find(t), []).append(t)
    return sorted((sorted(g) for g in groups.values() if len(g) > 1), key=lambda g: (-len(g), g))
