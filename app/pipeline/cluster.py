"""Claim embedding and clustering."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.pipeline.claims import Claim


def embed_claims(claims: List[Claim]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute TF-IDF vectors and cosine similarity matrix."""
    if not claims:
        return np.array([]), np.array([])
    texts = [claim.normalized_text for claim in claims]
    vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1, use_idf=False, stop_words="english")
    vectors = vectorizer.fit_transform(texts).toarray()
    similarity = cosine_similarity(vectors)
    return vectors, similarity


def cluster_claims(
    claims: List[Claim],
    similarity_threshold: float = 0.15,
    *,
    vectors: Optional[np.ndarray] = None,
) -> Dict[str, int]:
    """
    Cluster semantically similar claims.

    Lower thresholds produce larger clusters. Output maps claim_id -> cluster_id.
    Pass ``vectors`` from a single :func:`embed_claims` call to avoid recomputing TF-IDF.
    """
    if not claims:
        return {}
    if len(claims) == 1:
        return {claims[0].claim_id: 0}

    if vectors is None:
        vectors, _ = embed_claims(claims)
    if vectors.size == 0 or vectors.shape[1] == 0:
        return {claim.claim_id: idx for idx, claim in enumerate(claims)}

    # Check if any vectors are zero-vectors
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        # Assign separate cluster IDs for non-clustering zero-vectors
        labels = []
        c_id = 0
        for i, norm in enumerate(norms):
            if norm == 0:
                labels.append(c_id)
                c_id += 1
            else:
                labels.append(-1)
        # Cluster remaining non-zero vectors if any
        non_zero_idx = [i for i, norm in enumerate(norms) if norm > 0]
        if len(non_zero_idx) > 1:
            sub_vectors = vectors[non_zero_idx]
            clustering = AgglomerativeClustering(
                metric="cosine",
                linkage="average",
                distance_threshold=1.0 - similarity_threshold,
                n_clusters=None,
            )
            sub_labels = clustering.fit_predict(sub_vectors)
            for idx, label in zip(non_zero_idx, sub_labels):
                labels[idx] = c_id + int(label)
        elif len(non_zero_idx) == 1:
            labels[non_zero_idx[0]] = c_id
        return {claim.claim_id: int(label) for claim, label in zip(claims, labels)}

    clustering = AgglomerativeClustering(
        metric="cosine",
        linkage="average",
        distance_threshold=1.0 - similarity_threshold,
        n_clusters=None,
    )
    labels = clustering.fit_predict(vectors)
    return {claim.claim_id: int(label) for claim, label in zip(claims, labels)}


def cluster_cohesion(
    claims: List[Claim],
    cluster_map: Dict[str, int],
    *,
    similarity: Optional[np.ndarray] = None,
) -> Dict[int, float]:
    """Estimate cohesion score for each cluster from average similarity."""
    if similarity is None:
        _, similarity = embed_claims(claims)
    if similarity.size == 0:
        return {}

    cluster_to_indices: Dict[int, List[int]] = {}
    for idx, claim in enumerate(claims):
        cluster_id = cluster_map.get(claim.claim_id, -1)
        cluster_to_indices.setdefault(cluster_id, []).append(idx)

    cohesion: Dict[int, float] = {}
    for cluster_id, indices in cluster_to_indices.items():
        if len(indices) <= 1:
            cohesion[cluster_id] = 1.0
            continue
        values = []
        for i in indices:
            for j in indices:
                if i >= j:
                    continue
                values.append(float(similarity[i, j]))
        cohesion[cluster_id] = float(np.mean(values)) if values else 1.0
    return cohesion
