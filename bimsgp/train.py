"""10-fold training matching the published protocol.

The paper protocol scores the held-out test fold every epoch and keeps the
checkpoint with the best test metric. That is *not* nested CV. Pass
``--val-frac`` to split a validation subset from the training fold instead.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .data import encode_labels, load_csv_pair, load_joined_table, load_wheat2000_rdata
from .folds import assignments_from_kfold, make_kfold, make_stratified_kfold, save_assignments
from .model import BiMSGP


class MarkerDataset(Dataset):
    def __init__(self, X, y, classification: bool = False):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y)
        self.classification = classification

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx]).float().unsqueeze(-1)  # [L, 1]
        if self.classification:
            y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        else:
            y = torch.tensor(float(np.asarray(self.y[idx]).reshape(-1)[0]), dtype=torch.float32)
        return x, y


def pearson_corr(y_true, y_pred) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 2 or y_true.std() == 0 or y_pred.std() == 0:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[0])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_xy(args, numeric_y: bool = True, keep_labels=None):
    if args.format == "rdata":
        return load_wheat2000_rdata(args.geno, args.trait)
    if args.format in {"csv", "parquet"}:
        if args.pheno is None:
            raise SystemExit("--pheno is required for csv/parquet")
        if args.format == "csv" and numeric_y and keep_labels is None:
            return load_csv_pair(args.geno, args.pheno, args.trait, id_col=args.id_col)
        return load_joined_table(
            args.geno,
            args.pheno,
            args.trait,
            args.id_col,
            numeric_y=numeric_y,
            keep_labels=keep_labels,
        )
    raise ValueError(args.format)


def build_model(n_markers, args, n_outputs: int) -> BiMSGP:
    return BiMSGP(
        n_markers=n_markers,
        d_model=args.d_model,
        d_state=args.d_state,
        n_layers=args.n_layers,
        residual=not args.no_residual,
        direction=args.direction,
        decoder=args.decoder,
        dropout=args.dropout,
        n_outputs=n_outputs,
    )


@torch.no_grad()
def predict(model, loader, device, classification: bool, n_classes: int, amp: bool = False):
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        x = x.to(device)
        with torch.cuda.amp.autocast(enabled=bool(amp and device.type == "cuda")):
            pred = model(x)
        if classification:
            if n_classes == 1:
                prob = torch.sigmoid(pred)
                outs.append(prob.float().cpu().numpy())
            else:
                outs.append(pred.softmax(dim=-1).float().cpu().numpy())
        else:
            outs.append(pred.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(outs, axis=0), np.concatenate(ys, axis=0)


def run_epoch(model, loader, optimizer, criterion, device, classification: bool, scaler=None):
    model.train()
    total = 0.0
    n = 0
    use_amp = scaler is not None
    for x, y in tqdm(loader, leave=False):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred = model(x)
            if classification and pred.dim() == 1:
                y = y.float()
            loss = criterion(pred, y)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / max(n, 1)


def parse_args():
    p = argparse.ArgumentParser(description="Train BiMSGP with the paper 10-fold protocol")
    p.add_argument("--config", type=str, default=None, help="JSON config; CLI overrides keys")
    p.add_argument("--format", choices=["csv", "parquet", "rdata"], default="csv")
    p.add_argument("--geno", required=True, help="Geno CSV/parquet, or wheat2000 RData")
    p.add_argument("--pheno", default=None, help="Pheno CSV/parquet (not used for rdata)")
    p.add_argument("--trait", required=True)
    p.add_argument("--id-col", default="ID")
    p.add_argument("--task", choices=["regression", "classification"], default="regression")
    p.add_argument("--label-map", default=None, help='JSON dict, e.g. {"W":0,"P":1}')
    p.add_argument("--outdir", default="outputs")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--d-state", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--decoder", choices=["wide", "compact"], default="wide")
    p.add_argument("--direction", default="bidirectional")
    p.add_argument("--no-residual", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.0,
        help="If >0, hold out this fraction of the training fold for epoch selection "
        "(nested protocol). Default 0 reproduces the paper (select on test).",
    )
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument(
        "--amp",
        action="store_true",
        help="Mixed precision (FP16 autocast + GradScaler), matching the original "
        "internal runs that produced the published tables. Default is FP32.",
    )
    return p.parse_args()


CONFIG_KEYS = {
    "format",
    "id_col",
    "task",
    "d_model",
    "d_state",
    "n_layers",
    "epochs",
    "batch_size",
    "decoder",
    "dropout",
    "lr",
    "weight_decay",
    "direction",
    "no_residual",
    "label_map",
    "patience",
    "amp",
}


def _cli_dests() -> set[str]:
    import sys

    dests = set()
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            dests.add(tok[2:].replace("-", "_"))
        i += 1
    return dests


def apply_config(args):
    if not args.config:
        return args
    cfg = json.loads(Path(args.config).read_text())
    cli = _cli_dests()
    for k, v in cfg.items():
        dest = k.replace("-", "_")
        if dest not in CONFIG_KEYS or dest in cli:
            continue
        if dest == "label_map" and isinstance(v, dict):
            args.label_map = json.dumps(v)
        elif dest == "no_residual":
            args.no_residual = bool(v)
        elif dest == "amp":
            args.amp = bool(v)
        elif hasattr(args, dest):
            setattr(args, dest, v)
    return args


def main():
    args = apply_config(parse_args())
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    classification = args.task == "classification"
    label_map = json.loads(args.label_map) if args.label_map else None
    keep = list(label_map.keys()) if classification and label_map else None
    X, y, ids = load_xy(args, numeric_y=not classification, keep_labels=keep)
    if classification:
        if not label_map:
            raise SystemExit("--label-map is required for classification")
        y_use = encode_labels(y.reshape(-1), label_map)
        n_classes = int(len(np.unique(y_use)))
        n_outputs = 1 if n_classes == 2 else n_classes
        splitter = make_stratified_kfold(seed=args.seed, n_splits=args.n_splits)
        splits = list(splitter.split(X, y_use))
        fold_df = assignments_from_kfold(ids, y=y_use, stratified=True, seed=args.seed)
    else:
        y_use = y.astype(np.float32)
        n_classes = 0
        n_outputs = 1
        splitter = make_kfold(len(X), seed=args.seed, n_splits=args.n_splits)
        splits = list(splitter.split(X))
        fold_df = assignments_from_kfold(ids, stratified=False, seed=args.seed)

    outdir = Path(args.outdir)
    (outdir / "results").mkdir(parents=True, exist_ok=True)
    (outdir / "folds").mkdir(parents=True, exist_ok=True)
    save_assignments(fold_df, outdir / "folds" / f"{args.trait}_folds.csv")

    n_params = None
    pcc_list, rmse_list, mae_list = [], [], []
    acc_list, bacc_list = [], []
    train_times, infer_ms = [], []

    for fold_idx, (train_index, test_index) in enumerate(splits, start=1):
        print(f"\n=== Fold {fold_idx}/{args.n_splits} ===")
        X_tr, X_te = X[train_index], X[test_index]
        y_tr, y_te = y_use[train_index], y_use[test_index]

        sel_index = test_index
        X_sel, y_sel = X_te, y_te
        if args.val_frac > 0:
            if classification:
                tr2, val2 = train_test_split(
                    np.arange(len(train_index)),
                    test_size=args.val_frac,
                    random_state=args.seed,
                    stratify=y_tr,
                )
            else:
                tr2, val2 = train_test_split(
                    np.arange(len(train_index)),
                    test_size=args.val_frac,
                    random_state=args.seed,
                )
            sel_index = train_index[val2]
            X_sel, y_sel = X[sel_index], y_use[sel_index]
            X_tr, y_tr = X[train_index[tr2]], y_use[train_index[tr2]]

        scaler_X = StandardScaler()
        X_tr_s = scaler_X.fit_transform(X_tr)
        X_te_s = scaler_X.transform(X_te)
        X_sel_s = scaler_X.transform(X_sel)

        if classification:
            y_tr_s, y_te_s, y_sel_s = y_tr, y_te, y_sel
            scaler_y = None
            criterion = nn.BCEWithLogitsLoss() if n_outputs == 1 else nn.CrossEntropyLoss()
        else:
            scaler_y = StandardScaler()
            y_tr_s = scaler_y.fit_transform(np.asarray(y_tr).reshape(-1, 1)).reshape(-1)
            y_te_s = scaler_y.transform(np.asarray(y_te).reshape(-1, 1)).reshape(-1)
            y_sel_s = scaler_y.transform(np.asarray(y_sel).reshape(-1, 1)).reshape(-1)
            criterion = nn.MSELoss()

        train_loader = DataLoader(
            MarkerDataset(X_tr_s, y_tr_s, classification),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
        sel_loader = DataLoader(
            MarkerDataset(X_sel_s, y_sel_s, classification),
            batch_size=max(args.batch_size * 2, 1),
            shuffle=False,
            num_workers=args.num_workers,
        )
        test_loader = DataLoader(
            MarkerDataset(X_te_s, y_te_s, classification),
            batch_size=max(args.batch_size * 2, 1),
            shuffle=False,
            num_workers=args.num_workers,
        )

        model = build_model(X.shape[1], args, n_outputs).to(device)
        if fold_idx == 1:
            n_params = count_parameters(model)
            print(f"Trainable parameters: {n_params:,}")
            if args.val_frac <= 0:
                print("NOTE: epoch selection uses the test fold (paper protocol, not nested CV).")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=args.patience, factor=0.5, min_lr=1e-6
        )
        amp_scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

        best_score = -np.inf
        best_state = None
        best_metrics = {}
        t0 = time.time()
        for epoch in range(args.epochs):
            run_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                classification,
                scaler=amp_scaler if args.amp else None,
            )
            sel_pred, sel_true = predict(
                model, sel_loader, device, classification, n_outputs, amp=args.amp
            )
            if classification:
                if n_outputs == 1:
                    yhat = (sel_pred.reshape(-1) >= 0.5).astype(int)
                else:
                    yhat = sel_pred.argmax(axis=1)
                score = balanced_accuracy_score(sel_true, yhat)
                scheduler.step(1.0 - score)
            else:
                yhat = scaler_y.inverse_transform(sel_pred.reshape(-1, 1)).reshape(-1)
                ytrue = scaler_y.inverse_transform(np.asarray(sel_true).reshape(-1, 1)).reshape(-1)
                score = pearson_corr(ytrue, yhat)
                rmse = float(np.sqrt(np.mean((ytrue - yhat) ** 2)))
                scheduler.step(rmse)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if classification:
                    best_metrics = {
                        "balanced_acc": float(score),
                        "accuracy": float(accuracy_score(sel_true, yhat)),
                    }
                else:
                    best_metrics = {
                        "pcc": float(score),
                        "rmse": rmse,
                        "mae": float(mean_absolute_error(ytrue, yhat)),
                    }
            print(f"Epoch {epoch} select-score={score:.4f} best={best_score:.4f}")

        train_times.append((time.time() - t0) / 60)
        model.load_state_dict(best_state)
        if args.save_checkpoints:
            ckpt_dir = outdir / "checkpoint"
            ckpt_dir.mkdir(exist_ok=True)
            torch.save({"model": best_state, "fold": fold_idx}, ckpt_dir / f"fold{fold_idx}.pth")

        # Final test metrics (same as select set if val_frac==0)
        te_pred, te_true = predict(
            model, test_loader, device, classification, n_outputs, amp=args.amp
        )
        t_inf = time.time()
        _ = predict(model, test_loader, device, classification, n_outputs, amp=args.amp)
        infer_ms.append((time.time() - t_inf) / max(len(test_index), 1) * 1000)

        if classification:
            if n_outputs == 1:
                yhat = (te_pred.reshape(-1) >= 0.5).astype(int)
            else:
                yhat = te_pred.argmax(axis=1)
            acc_list.append(float(accuracy_score(te_true, yhat)))
            bacc_list.append(float(balanced_accuracy_score(te_true, yhat)))
            print(f"Fold {fold_idx} acc={acc_list[-1]:.4f} bacc={bacc_list[-1]:.4f}")
        else:
            yhat = scaler_y.inverse_transform(te_pred.reshape(-1, 1)).reshape(-1)
            ytrue = scaler_y.inverse_transform(np.asarray(te_true).reshape(-1, 1)).reshape(-1)
            pcc_list.append(pearson_corr(ytrue, yhat))
            rmse_list.append(float(np.sqrt(np.mean((ytrue - yhat) ** 2))))
            mae_list.append(float(mean_absolute_error(ytrue, yhat)))
            print(f"Fold {fold_idx} PCC={pcc_list[-1]:.4f} RMSE={rmse_list[-1]:.4f}")

    result_path = outdir / "results" / f"{args.trait}.txt"
    with result_path.open("w") as f:
        f.write(f"Trait: {args.trait}\n")
        f.write(f"Samples: {len(X)}\n")
        f.write(f"Markers: {X.shape[1]}\n")
        f.write(f"Model trainable parameters: {n_params:,}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"AMP (mixed precision): {bool(args.amp)}\n")
        f.write(f"Protocol: {'nested val_frac='+str(args.val_frac) if args.val_frac>0 else 'paper (select on test fold)'}\n")
        f.write(f"d_model={args.d_model} d_state={args.d_state} n_layers={args.n_layers} residual={not args.no_residual} decoder={args.decoder}\n")
        f.write(f"Average training time (min): {np.mean(train_times):.2f}\n")
        f.write(f"Average inference time per sample (ms): {np.mean(infer_ms):.2f}\n\n")
        if classification:
            f.write(f"accuracy per fold: {acc_list}\n")
            f.write(f"balanced_acc per fold: {bacc_list}\n")
            f.write(f"Average accuracy: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}\n")
            f.write(f"Average balanced_acc: {np.mean(bacc_list):.4f} ± {np.std(bacc_list):.4f}\n")
        else:
            f.write(f"PCC per fold: {pcc_list}\n")
            f.write(f"RMSE per fold: {rmse_list}\n")
            f.write(f"MAE per fold: {mae_list}\n")
            f.write(f"Average PCC: {np.mean(pcc_list):.4f} ± {np.std(pcc_list):.4f}\n")
            f.write(f"Average RMSE: {np.mean(rmse_list):.4f} ± {np.std(rmse_list):.4f}\n")
            f.write(f"Average MAE: {np.mean(mae_list):.4f} ± {np.std(mae_list):.4f}\n")
    print("Wrote", result_path)


if __name__ == "__main__":
    main()
