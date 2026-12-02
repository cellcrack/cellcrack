"""Kernel ridge with shared response factors and drug-specific expression markers."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import sys
import time
import csv
from pathlib import Path
from statistics import NormalDist
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def numeric_column(column):
    # Parquet floating-point and integer buffers are little-endian. Reading the
    # buffers directly keeps the CLI independent of a dataframe conversion.
    kind = str(column.type)
    if kind == "bool":
        return np.array(column.to_pylist(), dtype=float)
    dtype = np.dtype({"float": "<f4", "double": "<f8"}.get(kind, kind))
    parts = []
    for array in column.chunks:
        valid, data = array.buffers()
        values = np.frombuffer(data, dtype=dtype, count=len(array), offset=array.offset * dtype.itemsize)
        if array.null_count:
            mask = np.unpackbits(np.frombuffer(valid, dtype=np.uint8), bitorder="little")
            values = np.where(mask[array.offset:array.offset + len(array)], values, np.nan)
        parts.append(values)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def read_cells(path, columns=None):
    table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
    if columns is None:
        columns = table.column_names
    names = [name for name in columns if name.startswith("expr_")]
    mutations = [name for name in columns if name.startswith("mut_")]
    def matrix(names):
        return np.column_stack([numeric_column(table[name]) for name in names]).astype(float)
    return table["cell_id"].to_pylist(), (matrix(names), matrix(mutations)), columns


def read_responses(cells, drugs):
    cell_index = {name: i for i, name in enumerate(cells)}
    drug_index = {name: i for i, name in enumerate(drugs)}
    values = np.full((len(cells), len(drugs)), np.nan)
    with (HERE / "y_train.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        ci, di, ri = (header.index(k) for k in ("cell_id", "drug_id", "response"))
        for row in reader:
            values[cell_index[row[ci]], drug_index[row[di]]] = float(row[ri])
    return values


def standardize(values, n, floor):
    return (values - values[:n].mean(axis=0)) / np.maximum(values[:n].std(axis=0), floor)


def cross_kernel(values, n):
    centered = values - values[:n].mean(axis=0)
    scale = np.square(centered[:n]).sum() / n
    return (centered @ centered[:n].T) / max(scale, 1e-10)


def cell_features(train, test):
    n = len(train[0])
    expr = np.vstack([train[0], test[0]])
    expr = np.where(np.isfinite(expr), expr, np.nan_to_num(np.nanmedian(expr[:n], axis=0)))
    mut = np.nan_to_num(np.vstack([train[1], test[1]]))
    expr_z = standardize(expr, n, .3)
    mut_z = standardize(mut, n, .22)
    # Midranks for tied values keep genes with many silent samples stable under jitter.
    probabilities = np.linspace(.005, .995, 101)
    normal_scores = np.array([NormalDist().inv_cdf(p) for p in probabilities])
    knots = np.maximum(np.quantile(expr[:n], probabilities, axis=0), .03)
    ranked = np.empty_like(expr)
    for j in range(expr.shape[1]):
        values, first, counts = np.unique(knots[:, j], return_index=True, return_counts=True)
        ranked[:, j] = np.interp(np.maximum(expr[:, j], .03), values, normal_scores[first + counts // 2])
    k = (.35 * cross_kernel(expr_z, n)
         + .40 * cross_kernel(standardize(ranked, n, .01), n)
         + .25 * cross_kernel(np.clip(standardize(np.maximum(expr, 2), n, .01), -6, 6), n)
         + .09 * cross_kernel(mut_z, n))
    return k, np.clip(np.column_stack([expr_z, mut_z]), -6, 6)


def shrinkage_map(values, strength):
    eig, directions = np.linalg.eigh(values.T @ values / len(values))
    return (directions * (eig / (eig + strength))) @ directions.T


def response_structure(y):
    mu = np.nanmean(y, axis=0)
    sd = np.maximum(np.nanstd(y, axis=0), 1e-8)
    missing = ~np.isfinite(y)
    v = np.nan_to_num((y - mu) / sd)
    for _ in range(3):
        estimate = v @ shrinkage_map(v, .8)
        v[missing] = estimate[missing]

    residual = v - v @ shrinkage_map(v, 2)
    error = np.square(residual).sum(axis=1) / np.maximum(1, (~missing).sum(axis=1))
    noise = 2 * np.diag(np.clip(error / error.mean(), .4, 2.5))
    noise += .2 * cross_kernel(standardize(np.abs(residual), len(v), .1), len(v))

    weights = sd / sd.mean()
    shared = weights[:, None] * shrinkage_map(v * weights, 2) / weights[None, :]
    # Share additional signal among the four most similar response profiles, including self.
    corr = np.corrcoef(v.T)
    idx = np.argpartition(np.abs(corr), -4, axis=0)[-4:]
    near = np.zeros_like(corr)
    np.put_along_axis(near, idx, np.take_along_axis(corr, idx, axis=0), axis=0)
    near /= np.maximum(np.abs(near).sum(axis=0), 1e-10)
    return mu, sd, v, noise, .8 * shared + .2 * near


def sparse_effects(x, n, coefficients):
    indices = np.argpartition(np.abs(x[:n].T @ coefficients), -4, axis=0)[-4:].T
    train = x[:n, indices].transpose(1, 0, 2)
    test = x[n:, indices].transpose(1, 0, 2)
    xt = train.transpose(0, 2, 1)
    effects = np.linalg.solve(xt @ train + .8 * n * np.eye(4), xt @ (3 * coefficients.T[:, :, None]))
    return (test @ effects).squeeze(2).T


def predict(train, test, y):
    n = len(train[0])
    kernel, x = cell_features(train, test)
    mu, sd, v, noise, drug_map = response_structure(y)
    coefficients = np.linalg.solve(kernel[:n] + noise, v)
    raw = kernel[n:] @ coefficients + .30 * sparse_effects(x, n, coefficients)
    return mu + (raw @ drug_map) * sd


if __name__ == "__main__":
    cell_ids, cells, columns = read_cells(HERE / "cells_train.parquet")
    drugs = pq.ParquetFile(HERE / "drugs.parquet").read(columns=["drug_id"])["drug_id"].to_pylist()
    test_ids, features, _ = read_cells(sys.argv[1], columns)
    prediction = predict(cells, features, read_responses(cell_ids, drugs))
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cell_id", "drug_id", "prediction"])
        for cell, row in zip(test_ids, prediction):
            writer.writerows((cell, drug, f"{value:.8f}") for drug, value in zip(drugs, row))
    print(f"{prediction.size} predictions, {time.process_time():.3f} CPU seconds")

