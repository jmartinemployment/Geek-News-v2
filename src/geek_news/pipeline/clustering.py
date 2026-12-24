"""TF-IDF pre-clustering of normalized RawItems into candidate story groups."""

import hashlib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from geek_news.models import Cluster, RawItem


class _DisjointSet:
    """Union-Find structure for grouping connected items above a similarity threshold."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            if root_a < root_b:
                self.parent[root_b] = root_a
            else:
                self.parent[root_a] = root_b


def precluster_items(
    items: list[RawItem],
    similarity_threshold: float = 0.28,
) -> list[list[RawItem]]:
    """Group RawItems with similar titles using TF-IDF cosine similarity.

    Args:
        items: Raw items to pre-cluster.
        similarity_threshold: Minimum cosine similarity in [0, 1] required to link two items.

    Returns:
        List of item groups preserving first-seen item ordering.
    """
    if not items:
        return []
    if len(items) == 1:
        return [list(items)]

    titles = [item.title.strip() for item in items]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(titles)
    except ValueError:
        return [[item] for item in items]

    similarity_matrix = cosine_similarity(tfidf_matrix)
    disjoint_set = _DisjointSet(len(items))

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if similarity_matrix[i, j] >= similarity_threshold:
                disjoint_set.union(i, j)

    groups_by_root: dict[int, list[RawItem]] = {}
    for idx, item in enumerate(items):
        root = disjoint_set.find(idx)
        groups_by_root.setdefault(root, []).append(item)

    return list(groups_by_root.values())


def groups_to_clusters(groups: list[list[RawItem]]) -> list[Cluster]:
    """Convert pre-clustered item groups into Cluster models."""
    clusters: list[Cluster] = []
    for group in groups:
        if not group:
            continue
        source_urls = list(dict.fromkeys(item.url for item in group if item.url))
        representative_title = group[0].title
        key_material = "|".join(item.id for item in group)
        cluster_id = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
        clusters.append(
            Cluster(
                id=cluster_id,
                topic=representative_title,
                items=list(group),
                representative_title=representative_title,
                source_urls=source_urls,
            )
        )
    return clusters
