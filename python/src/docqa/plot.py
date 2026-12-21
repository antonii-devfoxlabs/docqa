"""Put the passages' vectors on a flat map, to see what the collection
covers and where it has nothing to say."""

from xml.sax.saxutils import escape

import numpy
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from docqa.similarity import distance, dot

# A point on the map: across, then up.
Point = list[float]


def flatten(vectors: list[list[float]], method: str = "tsne") -> list[Point]:
    """Two numbers for every vector, so each can stand on a flat map.

    pca keeps the two directions the points spread along most. tsne keeps
    each point's nearest neighbours near it; random_state fixes its random
    start, so the same vectors give the same map every run."""
    # scikit-learn works on a NumPy array: one row of numbers per vector.
    rows = numpy.array(vectors)
    if method == "pca":
        flat = PCA(n_components=2).fit_transform(rows)
    else:
        # The perplexity is about how many neighbours each point keeps
        # close. It must be smaller than the number of points.
        perplexity = min(30.0, len(vectors) - 1)
        tsne = TSNE(perplexity=perplexity, init="pca", random_state=0)
        flat = tsne.fit_transform(rows)
    return [[float(x), float(y)] for x, y in flat]


def spread_kept(vectors: list[list[float]]) -> float:
    """The share of the points' spread that PCA's two directions keep,
    from 0 to 1."""
    pca = PCA(n_components=2).fit(vectors)
    return float(sum(pca.explained_variance_ratio_))


def neighbours_kept(
    vectors: list[list[float]], points: list[Point], k: int = 5
) -> float:
    """How far to trust the map, from 0 to 1: for each passage, the share
    of its k nearest neighbours in all its numbers that are still among
    its k nearest on the map, averaged over every passage."""
    kept = 0
    for index, vector in enumerate(vectors):
        others = [other for other in range(len(vectors)) if other != index]
        by_meaning = sorted(
            others, key=lambda other: -dot(vector, vectors[other])
        )
        on_map = sorted(
            others, key=lambda other: distance(points[index], points[other])
        )
        kept += len(set(by_meaning[:k]) & set(on_map[:k]))
    return kept / (k * len(vectors))


# Ten colours that stay apart for most kinds of colour blindness: the
# Tableau 10 palette.
COLOURS = [
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ac",
]


def svg_map(points: list[Point], groups: list[str], titles: list[str]) -> str:
    """An SVG picture, which any browser opens: a dot for every point,
    coloured by its group, with its title shown when the mouse is over it.
    Points in the group "question" are black rings with their title
    beside them."""
    all_x = [x for x, _ in points]
    all_y = [y for _, y in points]

    def place(x: float, y: float) -> tuple[float, float]:
        # Into a 600 by 600 square with a margin of 20; up is up.
        across = (x - min(all_x)) / ((max(all_x) - min(all_x)) or 1)
        up = (y - min(all_y)) / ((max(all_y) - min(all_y)) or 1)
        return 20 + across * 560, 580 - up * 560

    names = sorted({group for group in groups if group != "question"})
    colour = {
        name: COLOURS[number % len(COLOURS)]
        for number, name in enumerate(names)
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="600"'
        ' font-family="sans-serif" font-size="13">',
        '<rect width="960" height="600" fill="white"/>',
    ]
    for (x, y), group, title in zip(points, groups, titles, strict=True):
        left, top = place(x, y)
        tip = f"<title>{escape(title)}</title>"
        if group == "question":
            # The title goes on the side of the ring with more room.
            side = "start" if left < 300 else "end"
            text_left = left + 12 if side == "start" else left - 12
            parts.append(
                f'<circle cx="{left:.1f}" cy="{top:.1f}" r="8" fill="none"'
                f' stroke="black" stroke-width="3">{tip}</circle>'
            )
            parts.append(
                f'<text x="{text_left:.1f}" y="{top + 4:.1f}"'
                f' text-anchor="{side}">{escape(title)}</text>'
            )
        else:
            parts.append(
                f'<circle cx="{left:.1f}" cy="{top:.1f}" r="6"'
                f' fill="{colour[group]}">{tip}</circle>'
            )
    for row, name in enumerate(names):
        top = 30 + row * 24
        parts.append(
            f'<circle cx="640" cy="{top - 4}" r="6" fill="{colour[name]}"/>'
            f'<text x="654" y="{top}">{escape(name)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
