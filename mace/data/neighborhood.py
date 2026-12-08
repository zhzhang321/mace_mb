from typing import Optional, Tuple

import numpy as np
from matscipy.neighbours import neighbour_list
from numba import njit, prange


def get_neighborhood(
    positions: np.ndarray,  # [num_positions, 3]
    cutoff: float,
    pbc: Optional[Tuple[bool, bool, bool]] = None,
    cell: Optional[np.ndarray] = None,  # [3, 3]
    true_self_interaction=False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if pbc is None:
        pbc = (False, False, False)

    if cell is None or cell.any() == np.zeros((3, 3)).any():
        cell = np.identity(3, dtype=float)

    assert len(pbc) == 3 and all(isinstance(i, (bool, np.bool_)) for i in pbc)
    assert cell.shape == (3, 3)

    pbc_x = pbc[0]
    pbc_y = pbc[1]
    pbc_z = pbc[2]
    identity = np.identity(3, dtype=float)
    max_positions = np.max(np.absolute(positions)) + 1
    # Extend cell in non-periodic directions
    # For models with more than 5 layers, the multiplicative constant needs to be increased.
    # temp_cell = np.copy(cell)
    if not pbc_x:
        cell[0, :] = max_positions * 5 * cutoff * identity[0, :]
    if not pbc_y:
        cell[1, :] = max_positions * 5 * cutoff * identity[1, :]
    if not pbc_z:
        cell[2, :] = max_positions * 5 * cutoff * identity[2, :]

    sender, receiver, unit_shifts = neighbour_list(
        quantities="ijS",
        pbc=pbc,
        cell=cell,
        positions=positions,
        cutoff=cutoff,
        # self_interaction=True,  # we want edges from atom to itself in different periodic images
        # use_scaled_positions=False,  # positions are not scaled positions
    )

    if not true_self_interaction:
        # Eliminate self-edges that don't cross periodic boundaries
        true_self_edge = sender == receiver
        true_self_edge &= np.all(unit_shifts == 0, axis=1)
        keep_edge = ~true_self_edge

        # Note: after eliminating self-edges, it can be that no edges remain in this system
        sender = sender[keep_edge]
        receiver = receiver[keep_edge]
        unit_shifts = unit_shifts[keep_edge]

    # Build output
    edge_index = np.stack((sender, receiver))  # [2, n_edges]

    # From the docs: With the shift vector S, the distances D between atoms can be computed from
    # D = positions[j]-positions[i]+S.dot(cell)
    shifts = np.dot(unit_shifts, cell)  # [n_edges, 3]

    return edge_index, shifts, unit_shifts, cell

@njit(parallel=True)
def unique_with_inverse_simple(arr):
    """
    适用于 arr 是非负整数，且最大值不太大（比如 < 1e6）
    """
    max_val = arr.max()
    min_val = arr.min()

    # 创建标记数组（类似哈希表）
    seen = np.full(max_val - min_val + 1, -1, dtype=np.int32)
    uniques = []
    current_idx = 0

    # 第一次遍历：收集唯一值 + 建立映射
    for x in arr:
        idx = x - min_val
        if seen[idx] == -1:
            seen[idx] = current_idx
            uniques.append(x)
            current_idx += 1

    uniques = np.array(uniques)
    
    # 第二次遍历：构建 inverse
    inverse = np.empty_like(arr)
    for i in range(arr.size):
        inverse[i] = seen[arr[i] - min_val]

    return uniques, inverse

@njit(parallel=True)
def meshgrid_flatten_numba_parallel(x, y):
    m, n = len(x), len(y)
    X = np.empty((m, n), dtype=x.dtype)
    Y = np.empty((m, n), dtype=y.dtype)
    
    for i in prange(m):  # ← 并行化外层循环
        for j in range(n):
            X[i, j] = x[i]
            Y[i, j] = y[j]
    
    return X.flatten(), Y.flatten()

@njit
def get_triple_edge(edge_index):
    receivers, senders = edge_index[0], edge_index[1]

    unique_recv, inverse_idx = unique_with_inverse_simple(receivers)

    cnt = 0 
    for i in prange(len(unique_recv)):
        mask = inverse_idx == i
        current_senders = senders[mask]
        n = len(current_senders)

        if n < 2:
            continue
        cnt += n * (n - 1) // 2

    if cnt == 0:
        return (np.empty((3, 0), dtype=edge_index.dtype),
                np.empty((2, 0), dtype=edge_index.dtype))

    result = np.empty((3, cnt), dtype=edge_index.dtype)
    ijjk = np.empty((2, cnt), dtype=edge_index.dtype)
    cnt = 0
    for i in prange(len(unique_recv)):
        mask = inverse_idx == i
        current_senders = senders[mask]
        n = len(current_senders)

        if n < 2:
            continue

        rows, cols = np.triu_indices(n, 1)

        result[0, cnt:cnt + n * (n - 1) // 2] = np.full_like(rows, unique_recv[i])
        result[1, cnt:cnt + n * (n - 1) // 2] = current_senders[rows]
        result[2, cnt:cnt + n * (n - 1) // 2] = current_senders[cols]

        ijjk[0, cnt:cnt + n * (n - 1) // 2] = np.nonzero(mask)[0][rows]
        ijjk[1, cnt:cnt + n * (n - 1) // 2] = np.nonzero(mask)[0][cols]

        cnt += n * (n - 1) // 2
        
    
    return (result, ijjk)

@njit
def get_full_triple_edge(edge_index):
    receivers, senders = edge_index[0], edge_index[1]

    unique_recv, inverse_idx = unique_with_inverse_simple(receivers)

    cnt = 0 
    for i in prange(len(unique_recv)):
        mask = inverse_idx == i
        current_senders = senders[mask]
        n = len(current_senders)

        if n < 2:
            continue
        cnt += n * (n - 1)

    if cnt == 0:
        return (np.empty((3, 0), dtype=edge_index.dtype),
                np.empty((2, 0), dtype=edge_index.dtype))

    result = np.empty((3, cnt), dtype=edge_index.dtype)
    ijjk = np.empty((2, cnt), dtype=edge_index.dtype)
    cnt = 0
    for i in prange(len(unique_recv)):
        mask = inverse_idx == i
        current_senders = senders[mask]
        n = len(current_senders)

        if n < 2:
            continue

        rows, cols = np.triu_indices(n, 1)

        result[0, cnt:cnt + n * (n - 1) // 2] = np.full_like(rows, unique_recv[i])
        result[1, cnt:cnt + n * (n - 1) // 2] = current_senders[rows]
        result[2, cnt:cnt + n * (n - 1) // 2] = current_senders[cols]
        result[0, cnt + n * (n - 1) // 2:cnt + n * (n - 1)] = np.full_like(cols, unique_recv[i])
        result[1, cnt + n * (n - 1) // 2:cnt + n * (n - 1)] = current_senders[cols]
        result[2, cnt + n * (n - 1) // 2:cnt + n * (n - 1)] = current_senders[rows]

        ijjk[0, cnt:cnt + n * (n - 1) // 2] = np.nonzero(mask)[0][rows]
        ijjk[1, cnt:cnt + n * (n - 1) // 2] = np.nonzero(mask)[0][cols]
        ijjk[0, cnt + n * (n - 1) // 2:cnt + n * (n - 1)] = np.nonzero(mask)[0][cols]
        ijjk[1, cnt + n * (n - 1) // 2:cnt + n * (n - 1)] = np.nonzero(mask)[0][rows]

        cnt += n * (n - 1)
        
    
    return (result, ijjk)

@njit(parallel=True)
def all_with_last_axis(arr):
    result = np.empty((arr.shape(0),arr.shape(1)))
    for i in prange(arr.shape[0]):
        for j in prange(arr.shape[1]):
            result[i,j] = arr[i,j]

@njit(parallel=True)
def find_opposite_edges(edge_index, shifts):
    # 创建反向边
    reversed_edges = edge_index[np.array([1, 0], dtype=np.int64)]  # [2, num_edges]
    # 批量比较边
    edge_matches = reversed_edges.T.reshape(-1, 1, 2) == edge_index.T.reshape(1, -1, 2)
    edge_matches = np.logical_and(edge_matches[:,:,0], edge_matches[:,:,1])
    # 批量比较shifts
    shift_matches = shifts.reshape(-1, 1, 3) == -shifts.reshape(1, -1, 3)
    shift_matches = np.logical_and(np.logical_and(shift_matches[:,:,0], shift_matches[:,:,1]), shift_matches[:,:,2])
    
    # 综合匹配
    all_matches = np.logical_and(edge_matches, shift_matches)
    # 直接返回匹配矩阵，避免循环
    return np.where(all_matches)[1]

@njit
def get_quad_edge(edge_index, shifts):
    opposite_edge_index=find_opposite_edges(edge_index, shifts)
    full_triple_edge_index = get_full_triple_edge(edge_index)
    edge_index_ji, edge_index_jk, index_j, index_i, index_k = (
        full_triple_edge_index[1][0],
        full_triple_edge_index[1][1],
        full_triple_edge_index[0][0],
        full_triple_edge_index[0][1],
        full_triple_edge_index[0][2],
    )
    unique_recv_pairs = np.unique(edge_index_ji)
    cnt = 0
    for i in range(len(unique_recv_pairs)):
        # 提取当前接收者的所有发送者
        maski = edge_index_ji == unique_recv_pairs[i]
        maskj = opposite_edge_index[edge_index_ji] == unique_recv_pairs[i]
        n_i = maski.sum()
        n_j = maskj.sum()
        if n_i >= 1 and n_j >= 1:
            cnt += maski.sum() * maskj.sum()

    result = np.empty((4, cnt), dtype=edge_index.dtype)
    hijk = np.empty((3, cnt), dtype=edge_index.dtype)
    if cnt == 0:
        return (np.empty((4, 0), dtype=edge_index.dtype),
                np.empty((3, 0), dtype=edge_index.dtype))
    cnt = 0
    for i in range(len(unique_recv_pairs)):
        maski = edge_index_ji == unique_recv_pairs[i]
        maskj = opposite_edge_index[edge_index_ji] == unique_recv_pairs[i]
        current_is = index_j[maski]
        current_js = index_j[maskj]
        current_hs = index_k[maski]
        current_ks = index_k[maskj]
        n_i = maski.sum()
        n_j = maskj.sum()
    
        if n_i < 1 or n_j < 1:
            continue  # 跳过无法形成pair的情况
        rows, cols = meshgrid_flatten_numba_parallel(np.arange(n_i), np.arange(n_j))

        result[0, cnt:cnt + n_i * n_j] = current_hs[rows]#h
        result[1, cnt:cnt + n_i * n_j] = current_is[rows]#i
        result[2, cnt:cnt + n_i * n_j] = current_js[cols]#j
        result[3, cnt:cnt + n_i * n_j] = current_ks[cols]#k
        
        hijk[0, cnt:cnt + n_i * n_j] = edge_index_jk[maski][rows]
        hijk[1, cnt:cnt + n_i * n_j] = edge_index_ji[maski][rows]
        hijk[2, cnt:cnt + n_i * n_j] = edge_index_jk[maskj][cols]
        
        cnt += n_i * n_j
    return (result, hijk)