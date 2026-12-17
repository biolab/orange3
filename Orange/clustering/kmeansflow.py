"""
Computation for the k-Means Flow widget.

Clusters the data with k-means for a range of k, counts how instances move
between clusterings for consecutive k, computes per-cluster statistics of a
feature for coloring, and orders the clusters in each column so that the
flows between columns cross as little as possible.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import pairwise_distances, silhouette_samples

from Orange.clustering import KMeans
from Orange.data import Table, Variable
from Orange.preprocess import Normalize

Labels = Dict[int, np.ndarray]  # k -> cluster index of each instance
SILHOUETTE_MAX_SAMPLES = 5000  # as in the k-Means widget
Transitions = Dict[Tuple[int, int], np.ndarray]  # (k, k') -> (k, k') counts


# --- Clustering ---------------------------------------------------------------

def preprocess(data: Table) -> Table:
    """
    Preprocess as in the k-Means widget: normalize numeric features (unless
    data is sparse), continuize categorical features (one-hot) and impute
    missing values. Raise ValueError if nothing can be clustered.
    """
    if data is None or len(data) == 0:
        raise ValueError("No data")
    if not data.domain.attributes:
        raise ValueError("Data is missing features")
    if not sp.issparse(data.X):
        data = Normalize()(data)
    for preprocessor in KMeans.preprocessors:
        data = preprocessor(data)
    return data


def cluster(
    data: Table,
    ks: Sequence[int],
    known: Optional[Labels] = None,
    state=None,
) -> Labels:
    """
    Run k-means on preprocessed data for each k in `ks`. Clusterings in
    `known` are reused. `state` (optional) is a TaskState for reporting
    progress and checking for interruption.
    """
    known = known or {}
    if max(ks) > len(data):
        raise ValueError("Dataset too small for requested k")
    labels = {}
    todo = [k for k in ks if k not in known]
    for k in ks:
        if k in known:
            labels[k] = known[k]
            continue
        if state is not None:
            if state.is_interruption_requested():
                raise InterruptedError
            state.set_progress_value(100 * todo.index(k) / len(todo))
        model = KMeans(
            n_clusters=k, init="k-means++", n_init=10, max_iter=300,
            random_state=0, preprocessors=[],
        ).get_model(data)
        labels[k] = np.asarray(model.labels, dtype=np.int32)
    return labels


def silhouettes(
    data: Table, labels: Labels
) -> Tuple[Dict[int, float], Dict[int, np.ndarray]]:
    """
    Silhouette scores of clusterings on preprocessed data: the score of each
    clustering and of each of its clusters (mean over the cluster's
    instances; NaN for empty clusters and undefined clusterings).

    Up to SILHOUETTE_MAX_SAMPLES instances, the scores are exact; for larger
    data, they are computed with simplified silhouette, which uses distances
    to cluster centroids instead of to all instances.
    """
    scores, cluster_scores = {}, {}
    for k, lab in labels.items():
        if not 2 <= len(np.unique(lab)) < len(lab):
            scores[k], cluster_scores[k] = np.nan, np.full(k, np.nan)
            continue
        if len(lab) <= SILHOUETTE_MAX_SAMPLES:
            sil = silhouette_samples(data.X, lab)
        else:
            sil = simplified_silhouette(data.X, lab, k)
        scores[k] = float(np.mean(sil))
        counts = np.bincount(lab, minlength=k)
        sums = np.bincount(lab, weights=sil, minlength=k)
        cluster_scores[k] = np.full(k, np.nan)
        np.divide(sums, counts, out=cluster_scores[k], where=counts > 0)
    return scores, cluster_scores


def simplified_silhouette(x, lab: np.ndarray, k: int) -> np.ndarray:
    """
    Silhouette of each instance, with distances to cluster centroids instead
    of mean distances to instances of clusters. O(n k) instead of O(n^2).
    As in standard silhouette, instances in singleton clusters get 0.
    """
    n = len(lab)
    counts = np.bincount(lab, minlength=k)
    membership = sp.csr_matrix((np.ones(n), (lab, np.arange(n))), shape=(k, n))
    centroids = membership @ x
    if sp.issparse(centroids):
        centroids = centroids.toarray()
    centroids = np.asarray(centroids) / np.maximum(counts, 1)[:, None]
    dist = pairwise_distances(x, centroids)
    dist[:, counts == 0] = np.inf
    rows = np.arange(n)
    a = dist[rows, lab]
    dist[rows, lab] = np.inf
    b = dist.min(axis=1)
    denom = np.maximum(a, b)
    sil = np.zeros(n)
    np.divide(b - a, denom, out=sil, where=denom > 0)
    sil[counts[lab] == 1] = 0
    return sil


def transitions(labels: Labels) -> Transitions:
    """Counts of instances moving from cluster i at k to cluster j at next k."""
    ks = sorted(labels)
    return {
        (k, k1): np.bincount(
            labels[k] * k1 + labels[k1], minlength=k * k1).reshape(k, k1)
        for k, k1 in zip(ks, ks[1:])
    }


def visible_flows(t: np.ndarray, min_flow: float) -> np.ndarray:
    """
    Flows that are shown: those of at least `min_flow` instances, and the
    largest inflow into each cluster, so that no cluster is disconnected.
    """
    visible = np.where(t >= min_flow, t, 0)
    cols = np.arange(t.shape[1])
    dominant = t.argmax(axis=0)
    visible[dominant, cols] = t[dominant, cols]
    return visible


# --- Cluster statistics -------------------------------------------------------

def cluster_means(column: np.ndarray, labels: Labels) -> Dict[int, np.ndarray]:
    """Mean of `column` in each cluster (nan where all values are missing)."""
    valid = np.isfinite(column)
    x = column[valid]
    means = {}
    for k, lab in labels.items():
        lab = lab[valid]
        sums = np.bincount(lab, weights=x, minlength=k)
        counts = np.bincount(lab, minlength=k)
        means[k] = np.full(k, np.nan)
        np.divide(sums, counts, out=means[k], where=counts > 0)
    return means


def cluster_distributions(
    column: np.ndarray, n_values: int, labels: Labels
) -> Dict[int, np.ndarray]:
    """
    Proportions of values of a discrete `column` in each cluster, as arrays of
    shape (k, n_values + 1); the last column holds missing values.
    """
    valid = np.isfinite(column) & (column >= 0) & (column < n_values)
    codes = np.where(valid, column, n_values).astype(int)
    width = n_values + 1
    dists = {}
    for k, lab in labels.items():
        counts = np.bincount(lab * width + codes, minlength=k * width)
        counts = counts.reshape(k, width).astype(float)
        totals = counts.sum(axis=1)
        empty = totals == 0
        counts[empty, -1] = 1  # empty clusters count as all missing
        totals[empty] = 1
        dists[k] = counts / totals[:, None]
    return dists


def normalize_means(
    means: Dict[int, np.ndarray]
) -> Tuple[Dict[int, np.ndarray], float, float]:
    """
    Scale means to [0, 1] with a common range across all k; missing means
    become 0.5. Return normalized means and the range (vmin, vmax).
    """
    finite = np.concatenate([m[np.isfinite(m)] for m in means.values()]
                            or [np.empty(0)])
    if not finite.size:
        return {k: np.full(len(m), 0.5) for k, m in means.items()}, 0.0, 1.0
    vmin, vmax = float(finite.min()), float(finite.max())
    if vmax <= vmin:
        vmax = vmin + 1
    normalized = {}
    for k, m in means.items():
        norm = np.clip((m - vmin) / (vmax - vmin), 0, 1)
        norm[~np.isfinite(m)] = 0.5
        normalized[k] = norm
    return normalized, vmin, vmax


def feature_relevance(
    data: Table, attrs: Sequence[Variable], y: np.ndarray
) -> np.ndarray:
    """Mutual information between each attribute and cluster labels `y`."""
    columns = []
    for attr in attrs:
        col = data.get_column(attr).astype(float)
        missing = np.isnan(col)
        if attr.is_discrete:
            fill = len(attr.values)
        else:
            fill = np.mean(col[~missing]) if not missing.all() else 0
        col[missing] = fill
        columns.append(col)
    return mutual_info_classif(
        np.column_stack(columns), y, random_state=0,
        discrete_features=np.array([attr.is_discrete for attr in attrs]))


# --- Layout -------------------------------------------------------------------

def column_box_heights(
    counts: Sequence[int], height: float, gap: float, min_h: float
) -> np.ndarray:
    """
    Box heights for one column so that boxes plus gaps span exactly `height`.

    Heights are proportional to counts, but no box is shorter than `min_h`;
    the space given to small boxes is taken from the larger ones.
    """
    counts = np.asarray(counts, dtype=float)
    k = len(counts)
    if k == 0:
        return counts
    avail = max(height - gap * (k - 1), float(k))
    min_h = min(min_h, avail / k)
    heights = np.full(k, min_h, dtype=float)
    free = np.ones(k, dtype=bool)
    while free.any():
        rest = avail - min_h * np.count_nonzero(~free)
        total = counts[free].sum()
        if total <= 0:
            heights[free] = rest / np.count_nonzero(free)
            break
        prop = counts * rest / total
        small = free & (prop < min_h)
        if not small.any():
            heights[free] = prop[free]
            break
        free &= ~small
    return heights


# --- Ordering -----------------------------------------------------------------
#
# Clusters at consecutive k form layers of a layered graph; flows between them
# are weighted edges. Orders are lists of node indices, top to bottom.
# weights[i] is the (n_i, n_{i+1}) matrix of edge weights between layers i, i+1.

def crossings(order_a: List[int], order_b: List[int], w: np.ndarray) -> float:
    """
    Weighted number of crossings between two adjacent layers: edges (a1, b1)
    and (a2, b2) cross if a1 is above a2 and b1 below b2; they contribute
    w[a1, b1] * w[a2, b2].
    """
    m = w[np.ix_(order_a, order_b)]
    # below[i, j]: weight in rows strictly below i, in columns <= j
    below = np.cumsum(np.cumsum(m[::-1], axis=0)[::-1][1:], axis=1)
    # ... and in columns strictly left of j
    below[:, 1:] = below[:, :-1].copy()
    below[:, 0] = 0
    return float(np.sum(m[:-1] * below))


def _positions(order: List[int]) -> np.ndarray:
    pos = np.empty(len(order), dtype=int)
    pos[order] = np.arange(len(order))
    return pos


def _barycenters(
    w: np.ndarray, neighbor_order: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Weighted mean positions of neighbors of nodes (rows of w) in the
    neighboring layer (columns of w), and total weights. Nodes without
    neighbors get 0.
    """
    total = w.sum(axis=1)
    bc = np.zeros(len(w))
    np.divide(w @ _positions(neighbor_order), total, out=bc, where=total > 0)
    return bc, total


def _swap_pass(order: List[int], delta) -> bool:
    """Swap adjacent nodes while `delta(i)` (the cost of swapping i and i+1)
    is negative; return True if anything changed."""
    changed = False
    i = 0
    while i < len(order) - 1:
        if delta(i) < 0:
            order[i], order[i + 1] = order[i + 1], order[i]
            changed = True
            i = max(i - 1, 0)
        else:
            i += 1
    return changed


def _sweep_orders(
    n_nodes: List[int], weights: List[np.ndarray],
    max_sweeps: int = 24, alpha: float = 0.7,
    initial: Optional[List[List[int]]] = None,
) -> List[List[int]]:
    """
    Barycenter heuristic with alternating sweeps and adjacent-swap refinement.
    Interior layers are placed by a blend of left (`alpha`) and right
    barycenters. The first layer is kept fixed.
    """
    n_layers = len(n_nodes)
    orders = [list(o) for o in initial] if initial is not None \
        else [list(range(n)) for n in n_nodes]

    def reorder(i):
        prev_pos = _positions(orders[i])
        left, left_w = _barycenters(weights[i - 1].T, orders[i - 1])
        if i == n_layers - 1:
            keys = left
        else:
            right, right_w = _barycenters(weights[i], orders[i + 1])
            keys = np.where(
                left_w > 0,
                np.where(right_w > 0, alpha * left + (1 - alpha) * right, left),
                np.where(right_w > 0, right, prev_pos))
        return sorted(orders[i], key=lambda v: (keys[v], prev_pos[v]))

    def swap_delta(li, i):
        a, b = orders[li][i], orders[li][i + 1]
        delta = 0.
        neighbors = []
        if li > 0:
            neighbors.append((weights[li - 1].T, orders[li - 1]))
        if li < n_layers - 1:
            neighbors.append((weights[li], orders[li + 1]))
        for w, neighbor_order in neighbors:
            wa, wb = w[a, neighbor_order], w[b, neighbor_order]
            delta += wb @ (np.cumsum(wa) - wa) - wa @ (np.cumsum(wb) - wb)
        return delta

    for _ in range(max_sweeps):
        previous = [list(o) for o in orders]
        for i in [*range(1, n_layers), *range(n_layers - 2, 0, -1)]:
            orders[i] = reorder(i)
        changed = True
        while changed:
            changed = False
            for li in range(1, n_layers):
                changed |= _swap_pass(
                    orders[li], lambda i, li=li: swap_delta(li, i))
        if orders == previous:
            break
    return orders


def _dominant_parents(
    w_in: np.ndarray, parent_order: List[int]
) -> List[Optional[int]]:
    """Parent with the largest inflow into each node (rows of w_in); ties go
    to the upper parent. None for nodes without inflow."""
    # Lambda is called immediately, pylint: disable=cell-var-from-loop
    pos = _positions(parent_order)
    parents = []
    for row in w_in:
        candidates = np.flatnonzero(row > 0)
        parents.append(
            int(max(candidates, key=lambda p: (row[p], -pos[p], -p)))
            if len(candidates) else None)
    return parents


def _contiguity_penalty(order: List[int], parents: List[Optional[int]]) -> float:
    """Sum of squared gaps within groups of nodes sharing a dominant parent."""
    spans = {}
    for i, v in enumerate(order):
        first, _, size = spans.get(parents[v], (i, i, 0))
        spans[parents[v]] = (first, i, size + 1)
    return float(sum((last - first + 1 - size) ** 2
                     for first, last, size in spans.values()))


def _drift_penalty(
    order: List[int], anchors: Sequence[float], weights: Sequence[float]
) -> float:
    """Weighted distances of nodes from their anchor positions."""
    total = 0.
    for i, v in enumerate(order):
        total += abs(i - anchors[v]) * weights[v]
    return total


def _hierarchy_orders(
    n_nodes: List[int], weights: List[np.ndarray], fixed: List[List[int]],
    max_passes: int = 10, backward_weight: float = 0.1,
    lambda_contiguity: float = 10., lambda_drift: float = 2.,
    lambda_cross_group: float = 10., size_weight_factor: float = 2.,
) -> List[List[int]]:
    """
    Ordering that preserves ancestry: children of the same dominant parent
    stay together and close to the parent; residual crossings are then
    reduced by adjacent swaps penalized for breaking these groups.
    Orders of the first len(fixed) layers are given and not changed.
    """
    # Lambdas are called immediately, pylint: disable=cell-var-from-loop
    n_layers = len(n_nodes)
    first_free = len(fixed)
    free = range(max(1, first_free), n_layers)
    orders = [list(o) for o in fixed] \
        + [list(range(n)) for n in n_nodes[first_free:]]

    sizes = [np.zeros(n) for n in n_nodes]
    for i, w in enumerate(weights):
        sizes[i] += w.sum(axis=1)
        sizes[i + 1] += w.sum(axis=0)
    size_weights = [1 + size_weight_factor / np.maximum(1, s) for s in sizes]

    # Initial orders by barycenters from left
    for i in free:
        bc, _ = _barycenters(weights[i - 1].T, orders[i - 1])
        orders[i] = sorted(range(n_nodes[i]), key=lambda v: (bc[v], v))

    # Hierarchy matters less when there are many layers
    scale = 1 / (1 + 0.15 * (n_layers - 6)) if n_layers > 6 else 1
    lam_cont = lambda_contiguity * scale
    lam_drift = lambda_drift * scale
    lam_cross = lambda_cross_group * scale
    use_backward = 0 < backward_weight < 0.2 and n_layers <= 6

    parents = [[None] * n for n in n_nodes]
    anchors = [[0.] * n for n in n_nodes]

    def objective(li, order):
        c = 0.
        if li > 0:
            c += crossings(orders[li - 1], order, weights[li - 1])
        if li < n_layers - 1:
            c += crossings(order, orders[li + 1], weights[li])
        c += lam_cont * _contiguity_penalty(order, parents[li])
        c += lam_drift * _drift_penalty(order, anchors[li], size_weights[li])
        return c

    def swap_delta(li, i):
        order = orders[li]
        swapped = order[:i] + [order[i + 1], order[i]] + order[i + 2:]
        delta = objective(li, swapped) - objective(li, order)
        if lam_cross > 0 and \
                parents[li][order[i]] != parents[li][order[i + 1]]:
            delta += lam_cross
        return delta

    for _ in range(max_passes):
        previous = [list(o) for o in orders]

        # Group children by dominant parent, in order of parents
        for i in free:
            w_in = weights[i - 1].T
            pos = _positions(orders[i - 1])
            parents[i] = dp = _dominant_parents(w_in, orders[i - 1])
            bc, _ = _barycenters(w_in, orders[i - 1])
            anchors[i] = bc.tolist()
            orders[i] = sorted(range(n_nodes[i]), key=lambda v: (
                n_nodes[i - 1] + 1 if dp[v] is None else pos[dp[v]],
                bc[v],
                -w_in[v, dp[v]] if dp[v] is not None else 0.,
                -sizes[i][v],
                v))

        # Weak pull from the right, without breaking groups
        if use_backward:
            for i in range(n_layers - 2, first_free - 1, -1):
                w_out = weights[i]
                total = w_out.sum(axis=1)
                right = w_out @ _positions(orders[i + 1])
                for v in np.flatnonzero(total > 0):
                    anchors[i][v] = (1 - backward_weight) * anchors[i][v] \
                        + backward_weight * (right[v] / total[v])
                groups = {}
                for v in orders[i]:
                    groups.setdefault(parents[i][v], []).append(v)
                orders[i] = [v for group in groups.values()
                             for v in sorted(group, key=lambda v: (anchors[i][v], v))]

        # Adjacent swaps
        for li in free:
            while _swap_pass(orders[li], lambda i, li=li: swap_delta(li, i)):
                pass

        if orders == previous:
            break
    return orders


def _best_orders(
    n_nodes: List[int], weights: List[np.ndarray], restarts: int = 20
) -> List[List[int]]:
    """
    Run the sweep heuristic from several starting orders (the hierarchy-
    preserving order, identity and seeded random permutations) and return
    the orders with the fewest crossings; on ties, earlier candidates win.
    """
    def cost(orders):
        return sum(crossings(orders[i], orders[i + 1], w)
                   for i, w in enumerate(weights))

    hierarchy = _hierarchy_orders(n_nodes, weights, [])
    candidates = [hierarchy,
                  _sweep_orders(n_nodes, weights, initial=hierarchy),
                  _sweep_orders(n_nodes, weights)]
    rng = np.random.default_rng(0)
    for _ in range(restarts):
        if min(map(cost, candidates)) == 0:
            break
        initial = [list(range(n_nodes[0]))] \
            + [rng.permutation(n).tolist() for n in n_nodes[1:]]
        candidates.append(_sweep_orders(n_nodes, weights, initial=initial))
    return min(candidates, key=cost)


def order_clusters(
    ks: Sequence[int],
    transitions: Transitions,
    min_flow: float = 0,
    previous: Optional[Dict[int, List[int]]] = None,
) -> Dict[int, List[int]]:
    """
    Order clusters in each column (k) to reduce crossings of visible flows
    (see `visible_flows`).

    `previous` are orders from an earlier call; if `ks` extend its ks
    (e.g. k_max increased), orders for those ks are kept.
    """
    # pylint: disable=redefined-outer-name
    ks = list(ks)
    if not ks:
        return {}
    weights = []
    for k, k1 in zip(ks, ks[1:]):
        t = transitions.get((k, k1))
        weights.append(np.zeros((k, k1)) if t is None
                       else visible_flows(t, min_flow).astype(float))
    fixed = []
    if previous:
        prev_ks = sorted(previous)
        if len(ks) > len(prev_ks) and ks[:len(prev_ks)] == prev_ks:
            fixed = [previous[k] for k in prev_ks]
    if fixed:
        orders = _hierarchy_orders(ks, weights, fixed)
    else:
        orders = _best_orders(ks, weights)
    return dict(zip(ks, orders))
