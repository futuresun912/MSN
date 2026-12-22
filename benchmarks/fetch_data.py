"""Prepare the seven public MSN Lasso datasets without fitting or scaling.

Requires Python 3.9+, NumPy and SciPy. For example, from the repository root
run python3 benchmarks/fetch_data.py --out data --cache raw
then use --offline to reuse the verified downloads. Downloaded data and
generated MAT files are for local use. Please follow each source's terms.
"""
import argparse
import hashlib
import io
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import csc_matrix, issparse

SK = "https://jundongl.github.io/scikit-feature/files/datasets/"
GP = "https://gaussianprocess.org/gpml/data/"
UCI = "https://archive.ics.uci.edu/static/public/"
# Hash the specific CSV used from each ZIP, so re-packing it is harmless.
SOURCES = {
    "colon.mat": (SK+"colon.mat", None, "ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f"),
    "RELATHE.mat": (SK+"RELATHE.mat", None, "1091fe26c721aa69ddc5ce3ebcef54e03565809cae07e1769cef45ad23ab28d0"),
    "PCMAC.mat": (SK+"PCMAC.mat", None, "9999dfccf97ab88f87127dd3457da436acb75cda9f0af4750e7cae5fe1a31b25"),
    "BASEHOCK.mat": (SK+"BASEHOCK.mat", None, "e0452e0f3c0fefdc5cb6352165e4ba4a25c3a2a7b5a5b4d44e103742d6317aa0"),
    "parkinsons.zip": (UCI+"189/parkinsons+telemonitoring.zip", "parkinsons_updrs.data",
                       "f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39"),
    "sarcos_inv.mat": (GP+"sarcos_inv.mat", None, "b8a249733253ba6097372fedee7696833fcf30de42037d5b4a7227f21a6d1d97"),
    "sarcos_inv_test.mat": (GP+"sarcos_inv_test.mat", None, "161a59b5c3b4f4b404584323f181607b2acbe620eb134dc720760dc3f38f5cec"),
    "wine.zip": (UCI+"186/wine+quality.zip", "winequality-red.csv",
                 "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"),
}
SHAPES = {"colon": (62, 2000), "relathe": (1427, 4322), "pcmac": (1943, 3289),
          "basehock": (1993, 4862), "parkinsons": (5875, 16),
          "sarcos": (48933, 21), "wine": (1599, 11)}
POSITIVES = {"colon": 22, "relathe": 648, "pcmac": 961, "basehock": 999}


def fetch(key, cache, offline):
    url, member, digest = SOURCES[key]
    path = cache / key if cache is not None else None
    cached = path is not None and path.exists()
    if cached:
        raw = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Missing cached dataset {key}")
    else:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as response:
                    raw = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    content = raw
    if member:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if archive.getinfo(member).file_size > 2_000_000:
                raise ValueError(f"Unexpected member size for {member}")
            content = archive.read(member)
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {member or key}")
    if path is not None and not cached:
        with path.open("xb") as out:
            out.write(raw)
    return io.BytesIO(content)


def prepare(name, get):
    extra = {}
    if name in POSITIVES:
        key = "colon.mat" if name == "colon" else name.upper()+".mat"
        raw = loadmat(get(key))
        x, labels = raw["X"].astype(float), raw["Y"]
        classes = [-1, 1] if name == "colon" else [1, 2]
        if not np.array_equal(np.unique(labels), classes):
            raise ValueError(f"Unexpected class mapping for {name}")
        y = labels == classes[1]
        if y.sum() != POSITIVES[name]:
            raise ValueError(f"Unexpected class balance for {name}")
        if name != "colon":
            x = csc_matrix(x)
    elif name == "wine":
        a = np.loadtxt(get("wine.zip"), delimiter=";", skiprows=1)
        x, y = a[:, :-1], a[:, -1]
    elif name == "parkinsons":
        # Explicit reconstruction choice. Exclude subject, age, sex,
        # test time, motor_UPDRS and total_UPDRS from the input features.
        a = np.loadtxt(get("parkinsons.zip"), delimiter=",", skiprows=1)
        x, y = a[:, 6:], a[:, 4]
        extra = {"y_total": a[:, 5:6], "subject_id": a[:, 0:1]}
        if not np.isfinite(a).all() or len(np.unique(extra["subject_id"])) != 42:
            raise ValueError("Unexpected Parkinsons metadata")
    elif name == "sarcos":
        # Table 2 gives the combined size. Pool both GPML partitions,
        # then use only the first torque as a scalar target.
        keys = ["sarcos_inv", "sarcos_inv_test"]
        a = np.vstack([loadmat(get(k+".mat"))[k] for k in keys])
        x, y = a[:, :21], a[:, 21]
    else:
        raise ValueError(name)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if x.shape != SHAPES[name] or y.shape != (x.shape[0], 1):
        raise ValueError(f"Unexpected dimensions for {name}")
    if not np.isfinite(x.data if issparse(x) else x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid data in {name}")
    return x, y, extra


def save_checked(path, x, y, extra):
    if path.exists():
        old = loadmat(path)
        ox, oy = old.get("X"), old.get("y")
        same = all(np.array_equal(value, old.get(k)) for k, value in extra.items())
        if same and np.array_equal(y, oy) and x.shape == getattr(ox, "shape", None):
            if issparse(x) and issparse(ox) and (x != ox).nnz == 0:
                return
            if not issparse(x) and not issparse(ox) and np.array_equal(x, ox):
                return
        raise FileExistsError(f"Different input already exists at {path}")
    with path.open("xb") as output:
        savemat(output, {"X": x, "y": y, **extra}, do_compression=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", help="optional subset of " + ", ".join(SHAPES))
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--cache", type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    names = args.names or list(SHAPES)
    if not set(names).issubset(SHAPES):
        p.error("unknown dataset, see --help")
    if args.offline and not args.cache:
        p.error("--offline requires --cache")
    if args.cache:
        if args.out.resolve() == args.cache.resolve():
            p.error("raw and prepared directories must be different")
        if not args.offline:
            args.cache.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    for name in names:
        x, y, extra = prepare(name, lambda k: fetch(k, args.cache, args.offline))
        path = args.out / (name+".mat")
        save_checked(path, x, y, extra)
        print(f"{path} verified {x.shape[0]} rows, {x.shape[1]} features")


if __name__ == "__main__":
    main()
