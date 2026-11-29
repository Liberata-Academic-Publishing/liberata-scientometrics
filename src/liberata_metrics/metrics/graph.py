"""
Graph algorithms for liberata
"""
from typing import Dict, Optional, Tuple
from collections import deque

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans




def _bipartite_adjacency(shares: sparse.spmatrix) -> sparse.csr_matrix:

    M = shares.shape[0]
    N = shares.shape[1]  # M + 3C
    B = shares.tocsr()[:, M:].astype(float).tocoo()  # (M, 3C)
    rows = np.concatenate([B.row, B.col + M])
    cols = np.concatenate([B.col + M, B.row])
    data = np.concatenate([B.data, B.data])
    return sparse.csr_matrix((data, (rows, cols)), shape=(N, N))


def _adjacency_laplacian(adjacency: sparse.spmatrix, normalised: bool) -> sparse.csr_matrix:
    """Build the (optionally symmetric-normalised) Laplacian of an undirected adjacency."""
    G = adjacency.tocsr().astype(float)
    degrees = np.asarray(G.sum(axis=1)).ravel()
    if normalised:
        degrees[degrees == 0] = 1.0
        d_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees), format='csr')
        N = G.shape[0]
        return (sparse.eye(N, format='csr') - d_inv_sqrt @ G @ d_inv_sqrt).tocsr()
    D = sparse.diags(degrees, format='csr')
    return (D - G).tocsr()


def _laplacian(shares: sparse.spmatrix, normalised: bool) -> sparse.csr_matrix:
    return _adjacency_laplacian(_bipartite_adjacency(shares), normalised)


def _spectral_cluster(
    adjacency: sparse.spmatrix,
    n_clusters: int,
    normalised: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Spectral k-means on the `n_clusters` smallest Laplacian eigenvectors.
    Eigenvectors are row-normalised before k-means (Ng–Jordan–Weiss).
    """
    N = adjacency.shape[0]
    if n_clusters < 1 or n_clusters >= N:
        raise ValueError(f'n_clusters must satisfy 1 <= n_clusters < N={N}')

    L = _adjacency_laplacian(adjacency, normalised)
    eigenvalues, eigenvectors = eigsh(L, k=n_clusters, which='SM')
    order = np.argsort(eigenvalues)
    eigenvectors = eigenvectors[:, order]

    norms = np.linalg.norm(eigenvectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embedding = eigenvectors / norms

    return KMeans(n_clusters=n_clusters, random_state=seed, n_init='auto').fit_predict(embedding)


def get_shares_laplacian_spectrum(
    shares: sparse.spmatrix,
    k: int = 10,
    normalised: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the k smallest eigenvalues and corresponding eigenvectors of the
    shares graph Laplacian.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C)
    k : int
        Number of eigenvalues eigenvector pairs to compute
    normalised : bool
        If True, use the symmetric normalised Laplacian.
        If False (default), use the unnormalised Laplacian.

    Returns
    -------
    eigenvalues : np.ndarray, shape (k,)
        Sorted ascending. First value(s) are ~0.
    eigenvectors : np.ndarray, shape (M + 3C, k)
        Columns are the corresponding eigenvectors. Rows 0..M-1 correspond
        to manuscripts; rows M..M+3C-1 correspond to contributors.

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    ValueError
        If k < 1 or k >= M + 3C.
    """

    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')
    
    N = shares.shape[1]
    if k < 1 or k >= N:
        raise ValueError(f'k must satisfy 1 <= k < N={N}, got k={k}')

    L = _laplacian(shares, normalised)
    eigenvalues, eigenvectors = eigsh(L, k=k, which='SM')

    order = np.argsort(eigenvalues)
    return eigenvalues[order], eigenvectors[:, order]


def get_shares_fiedler_value(
    shares: sparse.spmatrix,
    normalised: bool = False,
) -> float:
    """
    Return the Fiedler value (second smallest eigenvalue) of the
    shares graph Laplacian. A nonzero Fiedler value means the shares graph is connected.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).
    normalised : bool
        If True, use the symmetric normalised Laplacian. If False (default),
        use the unnormalised Laplacian.

    Returns
    -------
    float
        The fiedler value of the shares graph Laplacian

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    ValueError
        If M + 3C < 2.
    """
    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')
    if shares.shape[1] < 2:
        raise ValueError('Need at least 2 nodes to compute the Fiedler value')

    eigenvalues, _ = get_shares_laplacian_spectrum(shares, k=2, normalised=normalised)
    return float(eigenvalues[1])


def get_shares_connected_components(
    shares: sparse.spmatrix,
    k: int = 10,
    normalised: bool = False,
) -> int:
    """
    Estimate the number of connected components in the shares graph by counting
    eigenvalues of the Laplacian that are approximately zero.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).
    k : int
        Number of smallest eigenvalues to inspect. Should be at least as large
        as the expected number of connected components.
    normalised : bool
        If True, use the symmetric normalised Laplacian. If False (default),
        use the unnormalised Laplacian.

    Returns
    -------
    int
        Number of eigenvalues <= 1e-8, i.e. the estimated number of connected
        components.

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.

    Examples
    --------
    >>> n_components = get_shares_connected_components(shares, k=10)
    >>> n_components
    2
    """
    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')

    eigenvalues, _ = get_shares_laplacian_spectrum(shares, k=k, normalised=normalised)
    return int(np.sum(eigenvalues <= 1e-8))


def get_shares_clusters(
    shares: sparse.spmatrix,
    n_clusters: int,
    normalised: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Cluster nodes of the shares graph using spectral k-means on the k smallest
    eigenvectors of the Laplacian. The eigenvectors are row-normalised before k-means.

    Defaults to the symmetric normalised Laplacian (Ng–Jordan–Weiss), which is
    more stable on the bipartite shares graph than the unnormalised Laplacian.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).
    n_clusters : int
        Number of clusters. Must satisfy 1 <= n_clusters < M + 3C.
    normalised : bool
        If True (default), use the normalised Laplacian for the spectral embedding.
        If False, use the unnormalised Laplacian.
    seed : int, optional
        Random seed for k-means initialisation.

    Returns
    -------
    np.ndarray of int, shape (M + 3C,)
        Cluster index for each node

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    ValueError
        If n_clusters < 1 or n_clusters >= M + 3C.
    """

    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')

    return _spectral_cluster(
        _bipartite_adjacency(shares),
        n_clusters=n_clusters,
        normalised=normalised,
        seed=seed,
    )


def get_references_clusters(
    references: sparse.spmatrix,
    n_clusters: int,
    normalised: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Cluster manuscripts in the references graph via spectral community detection.

    Implements Liberata paper section 4.4: citation networks are DAGs, so the
    references graph is first symmetrized as ``G_W + G_W^T``, then partitioned
    with the same spectral k-means procedure used on the shares graph.

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        References matrix of shape (M, M). Entry [i, j] is nonzero if
        manuscript j cites manuscript i.
    n_clusters : int
        Number of communities. Must satisfy 1 <= n_clusters < M.
    normalised : bool
        If True (default), use the normalised Laplacian.
        If False, use the unnormalised Laplacian.
    seed : int, optional
        Random seed for k-means initialisation.

    Returns
    -------
    np.ndarray of int, shape (M,)
        Community index for each manuscript.

    Raises
    ------
    TypeError
        If `references` is not a scipy sparse matrix.
    ValueError
        If n_clusters < 1 or n_clusters >= M.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')

    G = references.tocsr().astype(float)
    symmetrized = (G + G.T).tocsr()
    return _spectral_cluster(
        symmetrized,
        n_clusters=n_clusters,
        normalised=normalised,
        seed=seed,
    )


def normalize_citations_by_field_publication_rate(
    references: sparse.spmatrix,
    manuscript_memberships: sparse.spmatrix,
    field_publication_rates: np.ndarray,
) -> sparse.csr_matrix:
    """
    Normalize citation weights by each citing manuscript's field publication rate.

    Implements Liberata paper eq. (7):
        w' = w / ρ(d₄)

    Each nonzero entry in column j (citations from manuscript j) is scaled by
    ``1 / ρ(d₄(j))``, where ``d₄(j)`` is the primary academic field of manuscript
    j taken from ``manuscript_memberships``. Fields with higher publication rates
    therefore contribute less credit per citation, equalizing productivity across
    fields.

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        Weighted or unweighted references matrix of shape (M, M).
        Entry [i, j] is nonzero if manuscript j cites manuscript i.
    manuscript_memberships : scipy.sparse.spmatrix
        Field-by-manuscript membership matrix of shape (n_fields, M).
        For each manuscript column, the first nonzero row is treated as the
        primary field. Manuscripts with no membership are left unscaled.
    field_publication_rates : np.ndarray
        1D array of length n_fields with average publication rates ρ(d₄)
        (manuscripts per year per person). Must be strictly positive for every
        field that appears as a primary membership.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (M, M)
        Field-normalized references matrix.

    Raises
    ------
    TypeError
        If `references` or `manuscript_memberships` is not a scipy sparse matrix.
    ValueError
        If `field_publication_rates` length does not match the number of field
        rows, or if any used rate is non-positive.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')
    if not sparse.issparse(manuscript_memberships):
        raise TypeError('Manuscript memberships must be a scipy sparse matrix')

    refs = references.tocsr().astype(float)
    M = refs.shape[0]
    memberships = manuscript_memberships.tocsc()
    n_fields = memberships.shape[0]
    rates = np.asarray(field_publication_rates, dtype=float).ravel()

    if rates.shape[0] != n_fields:
        raise ValueError(
            f'field_publication_rates length ({rates.shape[0]}) must equal '
            f'number of fields ({n_fields})'
        )

    field_of_manuscript = np.full(M, -1, dtype=int)
    for j in range(min(M, memberships.shape[1])):
        rows = memberships[:, j].nonzero()[0]
        if len(rows) > 0:
            field_of_manuscript[j] = int(rows[0])

    used_fields = field_of_manuscript[field_of_manuscript >= 0]
    if len(used_fields) > 0 and np.any(rates[np.unique(used_fields)] <= 0):
        raise ValueError('field_publication_rates must be strictly positive for used fields')

    scale = np.ones(M, dtype=float)
    assigned = field_of_manuscript >= 0
    scale[assigned] = 1.0 / rates[field_of_manuscript[assigned]]

    return (refs @ sparse.diags(scale, format='csr')).tocsr()


def get_cross_citation_count(
    references: sparse.spmatrix,
    group_a: np.ndarray,
    group_b: np.ndarray,
) -> int:
    """
    Count binarized citations between two manuscript groups.

    Adds the number of nonzero entries in the two cross blocks of the
    references matrix: cited manuscripts in one group and citing manuscripts
    in the other, then the swap. Entry [i, j] is nonzero if manuscript j
    cites manuscript i. Stored weights are ignored, so each citation
    contributes 1. Citations that stay inside one group are not counted.
    Duplicate indices are ignored. A citation with both ends in the overlap
    of the two groups falls in both blocks and is counted twice.

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        References matrix of shape (M, M).
    group_a : np.ndarray
        Integer indices of manuscripts in the first group.
    group_b : np.ndarray
        Integer indices of manuscripts in the second group.

    Returns
    -------
    int
        Citations from group B to group A, plus citations from group A to
        group B.

    Raises
    ------
    TypeError
        If `references` is not a scipy sparse matrix.
    ValueError
        If `references` is not square, or a group index falls outside
        ``[0, M)``.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')
    if references.ndim != 2 or references.shape[0] != references.shape[1]:
        raise ValueError('References matrix must be square')

    num_manuscripts = references.shape[0]
    manuscripts_a = np.unique(np.asarray(group_a, dtype=int).ravel())
    manuscripts_b = np.unique(np.asarray(group_b, dtype=int).ravel())
    
    for name, group in (('group_a', manuscripts_a), ('group_b', manuscripts_b)):
        if group.size and (int(group[0]) < 0 or int(group[-1]) >= num_manuscripts):
            raise ValueError(
                f'{name} indices must lie in [0, {num_manuscripts})'
            )
    if manuscripts_a.size == 0 or manuscripts_b.size == 0:
        return 0

    coo = references.tocoo()
    nonzero = coo.data != 0
    cited = coo.row[nonzero]
    citing = coo.col[nonzero]
    binarized = sparse.csc_matrix(
        (np.ones(cited.shape[0], dtype=float), (cited, citing)),
        shape=(num_manuscripts, num_manuscripts),
    )
    binarized.sum_duplicates()

    in_a = np.zeros(num_manuscripts, dtype=bool)
    in_b = np.zeros(num_manuscripts, dtype=bool)
    in_a[manuscripts_a] = True
    in_b[manuscripts_b] = True

    count = 0
    indptr = binarized.indptr
    indices = binarized.indices
    for citing_group, cited_mask in ((manuscripts_b, in_a), (manuscripts_a, in_b)):
        for manuscript in citing_group:
            start = indptr[manuscript]
            end = indptr[manuscript + 1]
            if start == end:
                continue
            count += int(np.count_nonzero(cited_mask[indices[start:end]]))
    return count


def get_references_gram_matrix(
    references: sparse.spmatrix,
) -> sparse.csr_matrix:
    """
    Compute the Gram matrix of the references graph. For the unweighted references matrix, 
    entry (i,j) counts the number of references manuscripts i and j have in common.

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        References matrix of shape (M, M).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (M, M)
        Gram matrix G^T G. Symmetric, with non-negative entries.

    Raises
    ------
    TypeError
        If `references` is not a scipy sparse matrix.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')

    G = references.tocsr().astype(float)
    return (G.T @ G).tocsr()


def get_references_transpose_gram_matrix(
    references: sparse.spmatrix,
) -> sparse.csr_matrix:
    """
    Compute the transpose Gram matrix of the references graph. For the unweighted references matrix, 
    entry (i,j) counts the number of manuscripts that cite both manuscript i and manuscript j

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        References matrix of shape (M, M). Entry [i, j] is nonzero if
        manuscript j cites manuscript i.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (M, M)
        Transpose Gram matrix G G^T. Symmetric, with non-negative entries.

    Raises
    ------
    TypeError
        If `references` is not a scipy sparse matrix.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')

    G = references.tocsr().astype(float)
    return (G @ G.T).tocsr()


def get_shares_two_step_graph(
    shares: sparse.spmatrix,
) -> sparse.csr_matrix:
    """
    Compute the two-step shares graph.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (M + 3C, M + 3C)
        Two-step graph adjacency matrix G2S = GS^T @ GS.

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    """
    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')

    GS = _bipartite_adjacency(shares)
    return (GS.T @ GS).tocsr()


def get_capital_two_step_graph(
    capital: sparse.spmatrix,
) -> sparse.csr_matrix:
    """
    Compute the two-step capital graph.

    Parameters
    ----------
    capital : scipy.sparse.spmatrix
        Capital matrix of shape (M, M + 3C).

    Returns
    -------
    scipy.sparse.csr_matrix
        Two-step capital graph adjacency matrix

    Raises
    ------
    TypeError
        If `capital` is not a scipy sparse matrix.
    """
    if not sparse.issparse(capital):
        raise TypeError('Capital matrix must be a scipy sparse matrix')

    GK = _bipartite_adjacency(capital)
    return (GK.T @ GK).tocsr()


def get_references_power(
    references: sparse.spmatrix,
    n: int,
) -> sparse.csr_matrix:
    """
    Compute the n-th matrix power of the weighted references graph.
    This gives gives the academic capital manuscript y contributes to
    manuscript x through n step citation chains. Row sums give the 
    total impact of x on manuscripts n generations later.

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        Weighted references matrix of shape (M, M).
    n : int
        Number of steps. Must be >= 1.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (M, M)
        n-th matrix power of the references graph.

    Raises
    ------
    TypeError
        If `references` is not a scipy sparse matrix.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')
    

    G = references.tocsr().astype(float)
    result = sparse.eye(G.shape[0], format='csr', dtype=float)
    while n:
        if n & 1:
            result = result @ G
        G = G @ G
        n >>= 1
    return result.tocsr()


def get_references_betweenness_centrality(
    references: sparse.spmatrix,
    manuscript_index_map: Dict[str, int],
) -> Dict[str, float]:
    """
    Compute betweenness centrality over the references graph.

    Implements eq. (29) of the Liberata paper (section 4.5):
        Centrality^btw_y = sum_{y != x != z} SP_{x,z}(y) / SP_{x,z}

    Uses Brandes' algorithm for directed, unweighted graphs -- eq. (29) is
    purely combinatorial over shortest-path counts, so weighted citations
    are not used as distances here.

    Direction convention: entry [i, j] of `references` is nonzero if
    manuscript j cites manuscript i (row = cited, column = citing, per
    get_references_transpose_gram_matrix's convention elsewhere in this
    module). Betweenness traverses citer -> cited (i.e. along
    `references.T`), matching the direction capital/influence propagates
    backward through the graph. Pass `references.T` instead if your
    convention differs.

    Parameters
    ----------
    references : scipy.sparse.spmatrix
        References matrix of shape (M, M).
    manuscript_index_map : Dict[str, int]
        Mapping from manuscript identifier to row/column index.

    Returns
    -------
    Dict[str, float]
        Manuscript identifier -> betweenness centrality score.

    Raises
    ------
    TypeError
        If `references` is not a scipy sparse matrix.
    """
    if not sparse.issparse(references):
        raise TypeError('References matrix must be a scipy sparse matrix')

    adjacency = references.T.tocsr()
    n = adjacency.shape[0]
    adj_list = [
        adjacency.indices[adjacency.indptr[i]:adjacency.indptr[i + 1]]
        for i in range(n)
    ]

    centrality = np.zeros(n, dtype=float)

    for s in range(n):
        sigma = np.zeros(n, dtype=float)
        sigma[s] = 1.0
        dist = -np.ones(n, dtype=int)
        dist[s] = 0
        preds = [[] for _ in range(n)]
        order = []
        queue = deque([s])
        while queue:
            v = queue.popleft()
            order.append(v)
            for w in adj_list[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    preds[w].append(v)

        delta = np.zeros(n, dtype=float)
        for w in reversed(order):
            for v in preds[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                centrality[w] += delta[w]

    index_to_id = {v: k for k, v in manuscript_index_map.items()}
    return {index_to_id[i]: float(centrality[i]) for i in range(n)}


def _log_kirchhoff_spanning_trees(adjacency: sparse.spmatrix) -> float:

    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    active = np.where(degrees > 0)[0]
    A_sub = adjacency.tocsr()[active, :][:, active].toarray()

    #Find the degree matrix
    d_sub = A_sub.sum(axis=1)

    #Compute Laplacian
    L = np.diag(d_sub) - A_sub
    
    #Compute the 0,0 cofactor
    cofactor = L[1:, 1:]

    #Find the log of the determinant
    _, logabsdet = np.linalg.slogdet(cofactor)
    return logabsdet


def get_spanning_tree_ratio(
    shares: sparse.spmatrix,
) -> float:
    """
    Compute the unweighted spanning tree ratio of the shares graph, which is the
    ratio of the log of the maximum spanning tree count to the log of the actual count.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).

    Returns
    -------
    float
        Unweighted spanning tree ratio. Values closer to 1 indicate a denser
        collaboration graph.

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    """
    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')

    M = shares.shape[0]
    c_total = shares.shape[1] - M

    log_tau_c = (c_total - 1) * np.log(M) + (M - 1) * np.log(c_total)

    A = _bipartite_adjacency(shares)
    a_bin = A.astype(bool).astype(float)
    log_tau_k = _log_kirchhoff_spanning_trees(a_bin)

    return log_tau_c / log_tau_k


def get_weighted_spanning_tree_ratio(
    shares: sparse.spmatrix,
) -> float:
    """
    Compute the weighted spanning tree ratio of the shares graph, which is the
    ratio of the log of the maximum weighted spanning tree count to the log of 
    the actual count of the weighted Laplacian.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).

    Returns
    -------
    float
        Weighted spanning tree ratio.

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    """
    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')

    M = shares.shape[0]
    c_total = shares.shape[1] - M
    s = 1.0 / c_total

    log_tau_cw = (M + c_total - 1) * np.log(s) + (c_total - 1) * np.log(M) + (M - 1) * np.log(c_total)

    A = _bipartite_adjacency(shares)
    log_tau_kw = _log_kirchhoff_spanning_trees(A)

    return log_tau_cw / log_tau_kw


def get_relative_spanning_tree_ratio(
    shares: sparse.spmatrix,
) -> float:
    """
    Compute the relative spanning tree ratio of the shares graph, which is
    the ratio of the weighted spanning tree ratio to the unweighted ratio.
    When RSTR < 1, share distributions are more uneven.
    RSTR closer to 1 indicates uniform contribution splits.

    Parameters
    ----------
    shares : scipy.sparse.spmatrix
        Shares matrix of shape (M, M + 3C).

    Returns
    -------
    float
        Relative spanning tree ratio.

    Raises
    ------
    TypeError
        If `shares` is not a scipy sparse matrix.
    """
    if not sparse.issparse(shares):
        raise TypeError('Shares matrix must be a scipy sparse matrix')

    return get_weighted_spanning_tree_ratio(shares) / get_spanning_tree_ratio(shares)