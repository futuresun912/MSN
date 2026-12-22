"""Generate the five reconstructed partitions for the MSN Lasso experiments."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import issparse

SEEDS = [1, 23, 347, 811, 1559]
NAMES = ["colon", "relathe", "pcmac", "basehock", "parkinsons", "sarcos", "wine"]
KEYS = ("train", "valid", "test")


def split_rows(indices, target, sizes, rng):
    if target is None:
        return np.split(rng.permutation(indices), np.cumsum(sizes)[:-1])
    # Largest-remainder allocation of the positive class to fixed split sizes.
    quota = np.array(sizes) * np.count_nonzero(target[indices]) / len(indices)
    npos = np.floor(quota).astype(int)
    rem = np.count_nonzero(target[indices]) - npos.sum()
    npos[np.argsort(npos-quota, kind="stable")[:rem]] += 1
    by_class = [np.split(rng.permutation(indices[target[indices] == k]),
                         np.cumsum(counts)[:-1])
                for k, counts in enumerate((sizes-npos, npos))]
    return [rng.permutation(np.concatenate(parts)) for parts in zip(*by_class)]


def check(parts, ids):
    if not np.array_equal(np.sort(np.concatenate(parts)), np.sort(ids)):
        raise ValueError("The split must cover exactly the selected rows")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("The selected row indices must be unique")


def groups_of(x):
    if issparse(x):
        x = x.tocsr(copy=True)
        x.sort_indices()
        codes = {}
        ids = np.empty(x.shape[0], dtype=int)
        for i in range(x.shape[0]):
            a, b = x.indptr[i:i+2]
            key = (x.indices[a:b].tobytes(), x.data[a:b].tobytes())
            ids[i] = codes.setdefault(key, len(codes))
        return ids
    return np.unique(x, axis=0, return_inverse=True)[1].ravel()


def overlap(parts, groups):
    return int(np.isin(groups[parts[2]], groups[parts[0]]).sum())


def save(path, records):
    if path.exists():
        old = loadmat(path)
        if not all(np.array_equal(old.get(k), value) for k, value in records.items()):
            raise FileExistsError(f"Different splits already exist at {path}")
        return
    with path.open("xb") as out:
        savemat(out, records, do_compression=True)


def subset(order, weights, target):
    """Choose whole groups adding up to the requested row count."""
    available = [1]  # bit k means k rows are attainable
    for g in order:
        current = available[-1]
        if (current >> target) & 1:
            break
        available.append(current | (current << weights[g]))
    if not (available[-1] >> target) & 1:
        return None
    chosen = []
    for i in range(len(available)-2, -1, -1):
        if not (available[i] >> target) & 1:
            g = order[i]
            chosen.append(g)
            target -= weights[g]
    return chosen


def grouped_parts(splits, groups, labels, rng):
    """Use the same rows and partition sizes with no group crossing."""
    all_ids = np.sort(np.concatenate(splits))
    pieces = [[], [], []]
    for label in np.unique(labels[all_ids]):
        ids = all_ids[labels[all_ids] == label]
        codes, counts = np.unique(groups[ids], return_counts=True)
        weights = {g: int(n) for g, n in zip(codes, counts)}
        sizes = [int(np.count_nonzero(labels[p] == label)) for p in splits]
        # The first subset may leave an infeasible second subset. Retry
        # with a new order based only on group sizes and class counts.
        for _ in range(100):
            order = rng.permutation(codes)
            test = subset(order, weights, sizes[2])
            if test is None:
                break
            rest = order[~np.isin(order, test)]
            valid = subset(rest, weights, sizes[1])
            if valid is not None:
                train = rest[~np.isin(rest, valid)]
                for part, chosen in zip(pieces, (train, valid, test)):
                    part.append(ids[np.isin(groups[ids], chosen)])
                break
        else:
            raise ValueError("Could not find a group-preserving split")
        if test is None:
            raise ValueError("Could not find a group-preserving test partition")
    parts = [rng.permutation(np.concatenate(piece)) for piece in pieces]
    check(parts, all_ids)
    if list(map(len, parts)) != list(map(len, splits)):
        raise ValueError("Group assignment changed partition sizes")
    if sum(len(np.unique(groups[p])) for p in parts) != len(np.unique(groups[all_ids])):
        raise ValueError("Group overlap between partitions")
    return parts


def matrices(splits, groups):
    matrix = {key: np.column_stack(columns).astype(float)+1
              for key, columns in zip(KEYS, zip(*splits))}
    matrix["seeds"] = np.array([SEEDS], dtype=float)
    matrix["overlap_x"] = np.array([[overlap(parts, groups) for parts in splits]])
    return matrix


def generate(data, name):
    d = loadmat(data / (name+".mat"))
    x, y = d["X"], d["y"].ravel()
    groups = groups_of(x)
    idx = NAMES.index(name)+1
    n = 2000 if name in ("parkinsons", "sarcos") else len(y)
    sizes = [49, 0, 13] if name == "colon" else [3*n//5, n//5, n-3*n//5-n//5]
    binary = name in NAMES[:4]
    if binary and not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"{name} requires labels 0 and 1")
    splits = []
    for seed in SEEDS:
        rng = np.random.default_rng([seed, idx])
        ids = rng.choice(len(y), n, replace=False) if n<len(y) else np.arange(n)
        parts = split_rows(ids, y if binary else None, sizes, rng)
        check(parts, ids)
        if [len(p) for p in parts] != sizes:
            raise ValueError(f"Wrong split sizes for {name}")
        splits.append(parts)
    matrix = matrices(splits, groups)
    dest = data / ("split_"+name+".mat")
    save(dest, matrix)
    print(name, sizes, "overlap_x", matrix["overlap_x"].ravel())
    if name == "parkinsons":
        entities = d["subject_id"].ravel()
        print(name, "overlap_subject", [overlap(parts, entities) for parts in splits])
    elif np.unique(groups).size < len(groups):
        entities = groups
    else:
        return
    classes = y if binary else np.zeros(len(y), dtype=int)
    extra = [grouped_parts(parts, entities, classes,
                           np.random.default_rng([seed, idx, 1]))
             for seed, parts in zip(SEEDS, splits)]
    grouped = matrices(extra, groups)
    if np.any(grouped["overlap_x"]):
        raise ValueError("Identical test and train inputs remained")
    save(data / ("grouped_"+name+".mat"), grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("names", nargs="*", help="optional dataset subset")
    args = parser.parse_args()
    if not set(args.names).issubset(NAMES):
        parser.error("unknown dataset")
    for name in args.names or NAMES:
        generate(args.data, name)


if __name__ == "__main__":
    main()
