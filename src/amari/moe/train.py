"""Train the weather MoE on clear video frames with synthetic weather.

This is the notebook's recipe for *extra clear images*: no real adverse image
exists, so the cross-condition global loss is inactive. Everything else is
trained as designed: dense descriptors, reliability heads, condition heads and
the router.

The training sequence must differ from every test sequence. Validation uses the
last part of the training sequence, so its numbers describe the same scene and
the same weather renderers. They are not an estimate of real-weather accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..weather import SYNTH, photometric, rand_crop_resize, random_homography, warp, warp_valid
from .losses import compute_losses, dense_pair
from .model import CLEAR, ROUTE_NAMES, WeatherMoE

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


@dataclass
class TrainConfig:
    """Hyperparameters. Loss weights and learning rates match the notebook."""

    sequence: str = "~/amari/data/tum/rgbd_dataset_freiburg3_long_office_household"
    epochs: int = 8
    batch_size: int = 6
    frame_step: int = 2
    validation_fraction: float = 0.15
    image_hw: tuple[int, int] = (256, 448)
    stride: int = 8
    lr_backbone: float = 1e-4
    lr_heads: float = 4e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    grad_clip: float = 1.0
    seed: int = 42
    tau_dense: float = 0.07
    tau_global: float = 0.07
    dense_points: int = 256
    w_dense: float = 1.0
    w_global: float = 0.5
    w_rel: float = 0.2
    w_cond: float = 0.5
    w_router: float = 0.2
    match_px: float = 8.0
    router_epochs: int = 4
    lr_router: float = 3e-3


class ClearFrames(Dataset):
    """Clear frames with homography pairs and rendered weather.

    Images are decoded once and kept in RAM as uint8 at 640x360, which is about
    0.7 MB per frame.
    """

    def __init__(self, paths: list[Path], config: TrainConfig, train: bool) -> None:
        self.config, self.train = config, train
        self.images = [_load(path) for path in paths]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        config, hw = self.config, self.config.image_hw
        # Validation always uses the same samples. Training draws new ones from
        # PyTorch's generator, which the loader seeds differently in each worker.
        seed = int(torch.randint(2**31, (1,))) if self.train else config.seed * 7919 + index
        rng = np.random.default_rng(seed)
        strength = 1.0 if self.train else 0.7
        weather = int(rng.integers(0, 4)) if self.train else index % 4

        def crop(scale: tuple[float, float]) -> np.ndarray:
            return rand_crop_resize(self.images[index], rng, scale, hw).astype(np.float32) / 255

        clear, other = crop((0.8, 1.0)), crop((0.7, 1.0))

        if self.train and rng.random() < 0.5:
            clear, other = clear[:, ::-1].copy(), other[:, ::-1].copy()

        warp_other, warp_clear = random_homography(*hw, rng, strength), random_homography(*hw, rng, strength)
        other_warped = photometric(warp(other, warp_other, hw), rng, strength)
        valid_other, valid_clear = warp_valid(warp_other, hw), warp_valid(warp_clear, hw)

        adverse, condition, transient = SYNTH[weather](warp(clear, warp_clear, hw), rng)
        adverse = photometric(np.clip(adverse, 0, 1), rng, 0.5 * strength)

        return {
            "A": to_tensor(other),
            "A2": to_tensor(other_warped),
            "R": to_tensor(clear),
            "Rs": to_tensor(adverse),
            "HA": torch.from_numpy(warp_other),
            "HR": torch.from_numpy(warp_clear),
            "vA2": torch.from_numpy(valid_other),
            "vRs": torch.from_numpy(valid_clear),
            "cond": torch.from_numpy(np.ascontiguousarray(condition * valid_clear, np.float32))[None],
            "trans": torch.from_numpy(np.ascontiguousarray(transient * valid_clear, np.float32))[None],
            "w": torch.tensor(CLEAR),
            "s": torch.tensor(weather),
            "seq": torch.tensor(0),
            "has_adv": torch.tensor(0.0),
        }


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert (H, W, 3) RGB in [0, 1] to a normalized (3, H, W) tensor."""
    return (torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() - MEAN) / STD


def _load(path: Path) -> np.ndarray:
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(image[60:420], (640, 360), interpolation=cv2.INTER_AREA)


def _routes(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Expert for each image of the stacked batch (A, A2, R, Rs)."""
    clear = torch.full_like(batch["w"], CLEAR)
    return torch.cat([batch["w"], batch["w"], clear, batch["s"]])


def load_frames(config: TrainConfig) -> tuple[ClearFrames, ClearFrames]:
    """Split the sequence in time into training and validation frames."""
    paths = sorted((Path(config.sequence).expanduser() / "rgb").glob("*.png"))[:: config.frame_step]
    split = int(len(paths) * (1 - config.validation_fraction))
    # Skip a second of video at the boundary: neighbouring frames are near copies.
    gap = max(1, 30 // config.frame_step)
    return ClearFrames(paths[: split - gap], config, train=True), ClearFrames(paths[split:], config, train=False)


def train(config: TrainConfig, output: Path, workers: int = 6, router_only: bool = False) -> dict:
    """Train both phases, save the best checkpoint, and return its validation report."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.backends.cudnn.benchmark = True

    training, validation = load_frames(config)
    print(f"{len(training)} training and {len(validation)} validation frames", flush=True)

    loader = DataLoader(
        training, config.batch_size, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True,
        persistent_workers=workers > 0,
    )  # fmt: skip
    validation_loader = DataLoader(validation, config.batch_size, num_workers=2)
    model = WeatherMoE(pretrained=not router_only).cuda()

    if not router_only:
        _train_experts(model, loader, validation_loader, config, output)

    checkpoint = torch.load(output, map_location="cuda", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    report = calibrate_router(model, training, validation_loader, config, workers)
    print(json.dumps({"phase": "router", **{k: round(v, 4) for k, v in report.items()}}), flush=True)
    torch.save({"model": model.state_dict(), "config": asdict(config), "report": report}, output)
    output.with_name(output.stem + "_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _train_experts(
    model: WeatherMoE, loader: DataLoader, validation_loader: DataLoader, config: TrainConfig, output: Path
) -> None:
    """Train backbone, experts and heads. Saves the epoch with the best matching."""
    backbone = list(model.backbone.parameters())
    known = {id(parameter) for parameter in backbone}
    heads = [parameter for parameter in model.parameters() if id(parameter) not in known]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": config.lr_backbone}, {"params": heads, "lr": config.lr_heads}],
        weight_decay=config.weight_decay,
    )

    total, warmup = config.epochs * len(loader), max(1, int(config.warmup_epochs * len(loader)))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))),
    )
    scaler = torch.amp.GradScaler("cuda")
    best, history = -1.0, []

    for epoch in range(1, config.epochs + 1):
        model.train()
        totals = defaultdict(list)

        for batch in loader:
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}

            with torch.autocast("cuda", dtype=torch.float16):
                # Each expert learns from its own condition, not the router's guess.
                output_maps = model(_stack(batch), route=_routes(batch))

            loss, logs = compute_losses(output_maps, batch, config)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            totals["loss"].append(float(loss.detach()))

            for key, value in logs.items():
                totals[key].append(value)

        report = evaluate(model, validation_loader, config)
        history.append({"epoch": epoch, **{k: float(np.nanmean(v)) for k, v in totals.items()}, **report})
        print(json.dumps({k: round(v, 4) for k, v in history[-1].items()}), flush=True)

        if report["val_match_accuracy"] > best:
            best = report["val_match_accuracy"]
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "config": asdict(config), "report": history[-1]}, output)

    output.with_suffix(".json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def calibrate_router(
    model: WeatherMoE, training: ClearFrames, validation: DataLoader, config: TrainConfig, workers: int = 6
) -> dict[str, float]:
    """Retrain only the router, with all conditions weighted equally.

    Clear-image training shows each batch three clear images per weather image,
    which biases the router towards "clear". The router works on detached
    features, so retraining it leaves descriptors and experts unchanged. The
    backbone runs in evaluation mode, exactly as it does inside the SLAM system.
    """
    model.eval()
    loader = DataLoader(training, 16, shuffle=True, num_workers=workers, pin_memory=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.router.parameters(), lr=config.lr_router, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, config.lr_router, total_steps=config.router_epochs * len(loader)
    )
    # Half of the images are clear and one eighth shows each weather.
    weights = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.25], device="cuda")

    for _ in range(config.router_epochs):
        for batch in loader:
            images = torch.cat([batch["R"], batch["Rs"]]).cuda(non_blocking=True)
            labels = torch.cat([torch.full_like(batch["s"], CLEAR), batch["s"]]).cuda()

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                features = model.backbone(images)

            loss = torch.nn.functional.cross_entropy(model.router(features.float()), labels, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()

    return evaluate(model, validation, config)


def _stack(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([batch["A"], batch["A2"], batch["R"], batch["Rs"]])


@torch.no_grad()
def evaluate(model: WeatherMoE, loader: DataLoader, config: TrainConfig) -> dict[str, float]:
    """Measure routing and clear-to-weather matching with the router's own choices."""
    model.eval()
    generator_state = torch.get_rng_state()
    torch.manual_seed(0)
    matches, per_route = [], defaultdict(list)

    for batch in loader:
        batch = {key: value.cuda() for key, value in batch.items()}

        with torch.autocast("cuda", dtype=torch.float16):
            maps = model(torch.cat([batch["R"], batch["Rs"]]))

        count = len(batch["R"])
        targets = torch.cat([torch.full_like(batch["s"], CLEAR), batch["s"]])

        for target, predicted in zip(targets.tolist(), maps["router_logits"].argmax(1).tolist()):
            per_route[ROUTE_NAMES[target]].append(target == predicted)

        for item in range(count):
            clear, adverse = maps["desc"][item], maps["desc"][count + item]
            pair = dense_pair(clear, adverse, batch["HR"][item], batch["vRs"][item], config)

            if pair is not None:
                matches.append(float(pair[3].mean()))

    torch.set_rng_state(generator_state)
    accuracies = {f"val_router_{name}": float(np.mean(values)) for name, values in per_route.items()}
    return {
        "val_match_accuracy": float(np.mean(matches)),
        # Averaged over classes, because half of all validation images are clear.
        "val_router_accuracy": float(np.mean(list(accuracies.values()))),
        **accuracies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/moe_tum_fr3.pth"))
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--frame-step", type=int, default=TrainConfig.frame_step)
    parser.add_argument("--router-only", action="store_true", help="recalibrate the router of an existing checkpoint")
    options = parser.parse_args()
    config = TrainConfig(epochs=options.epochs, frame_step=options.frame_step)
    train(config, options.output, router_only=options.router_only)


if __name__ == "__main__":
    main()
