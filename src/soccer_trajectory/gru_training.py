"""Remote training and held-out conformal evaluation for the single-player GRU."""

import copy
import json
import platform
import math
import time
from collections import defaultdict

import numpy as np

from .gru_data import FUTURE, HISTORY, load_windows, read_split, write_json
from .gru_data import quality_report, save_json
from .skillcorner import FRAMES_PER_SECOND


def linear_features(history):
    flat = history.reshape(len(history), -1)
    return np.column_stack((flat, np.ones(len(history), dtype=flat.dtype)))


def velocity(history):
    return (history[:, -1] - history[:, -3]) * (FRAMES_PER_SECOND / 2)


def conformal_cutoff(scores, alpha=0.05):
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite calibration scores for each example and horizon.")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError("Too few calibration windows for a finite cutoff.")
    return np.partition(scores, rank - 1, axis=0)[rank - 1]


def load_group(cache, match_ids):
    windows = [load_windows(cache, match_id) for match_id in match_ids]
    return tuple(np.concatenate(arrays) for arrays in zip(*windows))


def save_best(run, state, epoch):
    import torch

    temporary = run / "best.tmp"
    torch.save({"state": state, "epoch": epoch}, temporary)
    temporary.replace(run / "best.pt")


def train(args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from .gru_model import PlayerGRU, gaussian_loss

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA. Use the remote GPU environment.")
    split = read_split(args.split)
    quality = quality_report(args.cache, split)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    history, future = load_group(args.cache, split["train"])
    if args.max_train_windows and args.max_train_windows < len(history):
        selected = np.random.default_rng(args.seed).choice(
            len(history), args.max_train_windows, replace=False
        )
        history, future = history[selected], future[selected]
    validation = load_group(args.cache, split["validation"])
    loaders = [
        DataLoader(
            TensorDataset(*(torch.from_numpy(array) for array in arrays)),
            batch_size=args.batch_size, shuffle=shuffle, pin_memory=True,
        )
        for arrays, shuffle in (((history, future), True), (validation, False))
    ]

    config = {
        "cache_sha256": {r["match"]: r["sha256"] for rows in quality.values() for r in rows},
        "python": platform.python_version(), "numpy": np.__version__, "cuda": torch.version.cuda,
        "hidden": 64, "dropout": 0.1, "lr": 0.001, "weight_decay": 0.01,
        "matches": split, "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "patience": args.patience,
        "train_windows": len(history), "max_train_windows": args.max_train_windows,
        "validation_windows": len(validation[0]), "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device),
    }
    model = PlayerGRU().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    best_loss, best_epoch, start = math.inf, 0, 1
    log_path = args.run / "epochs.jsonl"
    if args.resume:
        if json.loads((args.run / "run.json").read_text()) != config:
            raise ValueError("Resume requires identical settings, environment and cache.")
        last = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(last["state"])
        optimizer.load_state_dict(last["optimizer"])
        torch.set_rng_state(last["cpu_rng"])
        torch.cuda.set_rng_state(last["cuda_rng"])
        best_loss, best_epoch = last["best_loss"], last["best_epoch"]
        best_state = last["best_state"]
        save_best(args.run, best_state, best_epoch)
        start = last["epoch"] + 1
        with log_path.open("r+b") as log:
            log.truncate(last["log_bytes"])
        if args.patience is not None and start - 1 - best_epoch >= args.patience:
            return
    else:
        args.run.mkdir(parents=True, exist_ok=False)
        write_json(args.run / "run.json", config)
        coefficients, *_ = np.linalg.lstsq(
            linear_features(history), future.reshape(len(future), -1), rcond=None
        )
        np.save(args.run / "linear.npy", coefficients)
    with log_path.open("ab") as log:
        for epoch in range(start, args.epochs + 1):
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            for loader, training in zip(loaders, (True, False)):
                model.train(training)
                total = torch.zeros((), device=device)
                endpoint_error = torch.zeros((), device=device)
                with torch.set_grad_enabled(training):
                    for features, target in loader:
                        features = features.to(device, non_blocking=True)
                        target = target.to(device, non_blocking=True)
                        mean, scale = model(features)
                        loss = gaussian_loss(target, mean, scale)
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                        if not training:
                            endpoint_error += torch.linalg.vector_norm(
                                target[:, -1] - mean[:, -1], dim=-1
                            ).sum()
                        total += loss.detach() * len(features)
                average = total.item() / len(loader.dataset)
                if not math.isfinite(average):
                    raise RuntimeError(f"Non-finite loss at epoch {epoch}")
                if training:
                    train_loss = average
                else:
                    validation_loss = average
            row = {
                "epoch": epoch, "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_nll": validation_loss + math.log(2 * math.pi),
                "validation_error_2s_m": endpoint_error.item() / len(validation[0]),
                "seconds": time.monotonic() - started,
                "peak_cuda_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            }
            line = json.dumps(row)
            print(line, flush=True)
            log.write((line + "\n").encode())
            log.flush()
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
                save_best(args.run, best_state, best_epoch)
            temporary = args.run / "last.tmp"
            torch.save({
                "state": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "best_loss": best_loss, "best_epoch": best_epoch,
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "log_bytes": log.tell(), "best_state": best_state,
            }, temporary)
            temporary.replace(args.run / "last.pt")
            if args.patience is not None and epoch - best_epoch >= args.patience:
                break


def prediction_scores(history, future, coefficients, model, batch_size, device):
    import torch

    from .gru_model import squared_mahalanobis

    steps = np.arange(1, FUTURE + 1, dtype=np.float32) / FRAMES_PER_SECOND
    linear = (linear_features(history) @ coefficients).reshape(future.shape)
    constant = history[:, -1:, :] + velocity(history)[:, None, :] * steps[None, :, None]
    scores = {
        "velocity_circle": np.linalg.norm(future - constant, axis=-1),
        "linear_circle": np.linalg.norm(future - linear, axis=-1),
    }
    gru_errors, ellipse_scores, ellipse_scales = [], [], []
    with torch.inference_mode():
        for offset in range(0, len(history), batch_size):
            batch = slice(offset, offset + batch_size)
            target = torch.from_numpy(future[batch]).to(device)
            mean, scale = model(torch.from_numpy(history[batch]).to(device))
            gru_errors.append(torch.linalg.vector_norm(target - mean, dim=-1).cpu().numpy())
            ellipse_scores.append(squared_mahalanobis(target, mean, scale).sqrt().cpu().numpy())
            ellipse_scales.append((scale[0] * scale[2]).cpu().numpy())
    scores["gru_circle"] = np.concatenate(gru_errors)
    scores["gru_ellipse"] = np.concatenate(ellipse_scores)
    # Equal-area circle for the uncalibrated ellipse. Calibrate independently.
    area_factor = np.concatenate(ellipse_scales)
    scores["gru_adaptive_circle"] = scores["gru_circle"] / np.sqrt(area_factor)
    return scores, area_factor


def evaluate(args):
    import json

    import torch

    from .gru_model import PlayerGRU

    device = torch.device(args.device)
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    if run["max_train_windows"] is not None:
        raise ValueError("Use the full training run for final calibration and testing.")
    output = args.run / "metrics.json"
    if output.exists():
        raise FileExistsError(output)
    split = run["matches"]
    quality = quality_report(args.cache, split)
    hashes = {r["match"]: r["sha256"] for rows in quality.values() for r in rows}
    if hashes != run["cache_sha256"]:
        raise ValueError("Evaluation cache differs from training.")
    last = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True)
    patience = run["patience"]
    stopped_early = patience is not None and last["epoch"] - last["best_epoch"] >= patience
    if last["epoch"] < run["epochs"] and not stopped_early:
        raise ValueError("Resume training before evaluation.")
    model = PlayerGRU().to(device)
    checkpoint = torch.load(args.run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    coefficients = np.load(args.run / "linear.npy")
    calibration = defaultdict(list)
    for match_id in split["calibration"]:
        history, future = load_windows(args.cache, match_id)
        scores, _ = prediction_scores(history, future, coefficients, model, args.batch_size, device)
        for name, score in scores.items():
            calibration[name].append(score)
    cutoffs = {
        name: conformal_cutoff(np.concatenate(groups))
        for name, groups in calibration.items()
    }
    combined = defaultdict(list)
    rows = []
    for match_id in split["test"]:
        history, future = load_windows(args.cache, match_id)
        scores, ellipse_scale = prediction_scores(
            history, future, coefficients, model, args.batch_size, device
        )
        speed = np.linalg.norm(velocity(history), axis=1)
        for name, score in scores.items():
            error = scores["gru_circle"] if name in ("gru_ellipse", "gru_adaptive_circle") else score
            size = np.pi * cutoffs[name] ** 2
            area = size * ellipse_scale if name in ("gru_ellipse", "gru_adaptive_circle") else np.broadcast_to(size, score.shape)
            for group, mask in (
                ("all", np.ones(len(history), dtype=bool)),
                ("slow", speed < 2),
                ("medium", (speed >= 2) & (speed <= 4)),
                ("fast", speed > 4),
            ):
                if not mask.any():
                    continue
                totals = np.stack([
                    error[mask].sum(axis=0), (score[mask] <= cutoffs[name]).sum(axis=0),
                    area[mask].sum(axis=0), np.full(FUTURE, mask.sum()),
                ])
                combined[name, group].append(totals)
                rows.extend(summarize(name, group, match_id, totals))
    for (name, group), totals in combined.items():
        rows.extend(summarize(name, group, "pooled", np.sum(totals, axis=0)))
    save_json(output, {
        "target_coverage": 0.95, "checkpoint_epoch": checkpoint["epoch"],
        "calibration_windows": sum(map(len, next(iter(calibration.values())))),
        "cutoffs": {name: cutoff.tolist() for name, cutoff in cutoffs.items()},
        "metrics": rows,
    })


def summarize(name, group, match_id, totals):
    return [
        {
            "model_region": name, "speed_group": group, "match": match_id,
            "seconds": (step + 1) / FRAMES_PER_SECOND, "windows": int(count),
            "mean_error_m": float(error / count), "joint_coverage": float(hits / count),
            "mean_area_m2": float(area / count),
        }
        for step, (error, hits, area, count) in enumerate(totals.T)
    ]


def check(device_name):
    import torch

    from .gru_model import PlayerGRU, gaussian_loss

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch environment.")
    device = torch.device(device_name)
    model = PlayerGRU().to(device).eval()
    with torch.inference_mode():
        mean, scale = model(torch.zeros((2, HISTORY, 2), device=device))
        loss = gaussian_loss(torch.zeros_like(mean), mean, scale)
    if mean.shape != (2, FUTURE, 2) or not loss.isfinite().item():
        raise RuntimeError("GRU forward check failed.")
    print(f"{device}: forward check passed, {sum(p.numel() for p in model.parameters()):,} parameters")
