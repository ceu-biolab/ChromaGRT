"""Training adapter for ChromaGRT."""

import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Sampler

from src.training.model_backends.chromagrt_dataset import (
    ChromaGRTDataset,
    TANAKA_COLUMNS,
    build_target_scaler,
    collate_chromagrt,
    get_condition_columns,
    resolve_tanaka_indices,
)
from src.training.model_backends.chromagrt_defaults import (
    DEFAULT_CHROMAGRT_CONFIG,
    EARLY_STOPPING_PATIENCE,
    MAX_DISTANCE,
)
from src.training.model_backends.chromagrt_model import ChromaGRTRegressor

def _config_from_param_dict(param_dict):
    config = DEFAULT_CHROMAGRT_CONFIG.copy()
    config.update(param_dict)
    return config


class _EpochRandomSampler(Sampler):
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())

    def __len__(self):
        return self.size


class _ExperimentTrainingState(pl.Callback):
    """Carry fit time through checkpoints and make epoch RNG streams restartable."""

    def __init__(self, seed, sampler):
        self.seed = seed
        self.sampler = sampler
        self.elapsed = 0.0
        self.started = None
        self.pending_val_mae = None
        self.stopped = False

    def on_train_start(self, trainer, pl_module):
        if self.pending_val_mae is not None:
            trainer.lr_scheduler_configs[0].scheduler.step(self.pending_val_mae)
        if self.stopped:
            trainer.should_stop = True
        self.started = monotonic()

    def on_train_epoch_start(self, trainer, pl_module):
        epoch_seed = (self.seed + trainer.current_epoch) % (2**32)
        pl.seed_everything(epoch_seed, workers=True, verbose=False)

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # Lightning may create the resumed dataloader iterator before its
        # first epoch hook, especially when workers prefetch samples.
        self.sampler.set_epoch(checkpoint["epoch"] + 1)
        self.pending_val_mae = checkpoint["cc_resume"]["val_mae"]
        self.stopped = checkpoint["cc_resume"]["stopped"]

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        # Lightning saves monitored checkpoints before the epoch's plateau
        # update and does not replay that update when resuming.
        checkpoint["cc_resume"] = {
            "val_mae": float(trainer.callback_metrics["val_mae"]),
            "stopped": bool(trainer.should_stop),
        }

    def state_dict(self):
        return {"elapsed": self.seconds}

    def load_state_dict(self, state_dict):
        self.elapsed = state_dict["elapsed"]

    @property
    def seconds(self):
        return self.elapsed if self.started is None else self.elapsed + monotonic() - self.started


def _build_loader(df, condition_columns, target_scaler, config, shuffle, sampler=None):
    dataset = ChromaGRTDataset(
        df,
        condition_columns=condition_columns,
        target_scaler=target_scaler,
        max_distance=MAX_DISTANCE,
    )
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config["seed"]) if sampler is not None else None,
        num_workers=config["num_workers"],
        collate_fn=collate_chromagrt,
    )


def train_chromagrt(
    train_df, val_df, param_dict, results_path, using_moldescs=False, save_model=True,
    *, model_class=None, condition_columns=None, resumable=False,
):
    if model_class is None:
        model_class = ChromaGRTRegressor
    config = _config_from_param_dict(param_dict)
    seed = config.get("seed")
    if seed is not None:
        pl.seed_everything(int(seed), workers=True)
    monitor_name = "val_mae"
    include_tanaka = config.get("use_tanaka", True)
    excluded_condition_blocks = config.get("excluded_condition_blocks", ())
    excluded_molecular_descriptors = config.get("excluded_molecular_descriptors", ())
    if condition_columns is None:
        condition_columns = get_condition_columns(
            train_df,
            using_moldescs=using_moldescs,
            include_tanaka=include_tanaka,
            excluded_blocks=excluded_condition_blocks,
            excluded_molecular_descriptors=excluded_molecular_descriptors,
        )
    tanaka_block_dropout = float(config.get("tanaka_block_dropout", 0.0))
    if not 0.0 <= tanaka_block_dropout <= 1.0:
        raise ValueError("tanaka_block_dropout must be between 0 and 1")
    if tanaka_block_dropout > 0.0:
        if not include_tanaka:
            raise ValueError("Tanaka block dropout requires Tanaka inputs")
        if config.get("condition_normalization") != "deterministic" and (
            not resumable or len(config.get("tanaka_mask_values", ())) != len(TANAKA_COLUMNS)
        ):
            raise ValueError(
                "Tanaka block dropout requires deterministic normalization or an explicit "
                "mask in the transformed condition space"
            )
        value_indices, missing_indices = resolve_tanaka_indices(
            condition_columns, mask_without_missingness=config.get("tanaka_mask_without_missingness", False),
        )
        tanaka_metadata = {
            "tanaka_value_indices": value_indices,
            "tanaka_missing_indices": missing_indices,
            "metadata_tanaka_block_dropout_scope": "per_observation",
            "metadata_tanaka_block_dropout_training_only": True,
        }
        config.update(tanaka_metadata)
        param_dict.update(tanaka_metadata)
    target_scaler = build_target_scaler(train_df)
    sampler = _EpochRandomSampler(len(train_df), seed) if resumable else None
    train_loader = _build_loader(
        train_df,
        condition_columns,
        target_scaler,
        config,
        shuffle=True,
        sampler=sampler,
    )
    val_loader = _build_loader(
        val_df,
        condition_columns,
        target_scaler,
        config,
        shuffle=False,
    )

    model = model_class(
        condition_dim=len(condition_columns),
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        config=config,
    )

    es_cb = EarlyStopping(monitor=monitor_name, mode="min", patience=EARLY_STOPPING_PATIENCE)
    checkpoint_cb = ModelCheckpoint(
        dirpath=results_path,
        filename=f"best-chromagrt-{{epoch}}-{{{monitor_name}:.4f}}",
        monitor=monitor_name,
        mode="min",
        save_top_k=1,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    csv_logger = CSVLogger(save_dir=results_path, name="lightning_logs")
    callbacks = [es_cb, checkpoint_cb, lr_monitor]
    if resumable:
        training_state = _ExperimentTrainingState(seed, sampler)
        # A monitored callback can leave "last" at the most recent best epoch
        # in Lightning 2.6. Keep an independent checkpoint for every epoch.
        last_checkpoint_cb = ModelCheckpoint(
            dirpath=results_path,
            filename="last",
            save_top_k=1,
            enable_version_counter=False,
            save_on_train_epoch_end=True,
        )
        callbacks.extend([training_state, last_checkpoint_cb])
    trainer = pl.Trainer(
        logger=csv_logger,
        enable_progress_bar=not resumable,
        log_every_n_steps=50 if resumable else 1,
        accelerator=config["accelerator"],
        devices=1,
        max_epochs=config["max_epochs"],
        callbacks=callbacks,
        deterministic=True if resumable else None,
    )
    last_checkpoint = Path(results_path) / "last.ckpt"
    resume_path = last_checkpoint if resumable and last_checkpoint.is_file() else None
    trainer.fit(model, train_loader, val_loader, ckpt_path=resume_path)
    fit_seconds = training_state.seconds if resumable else None
    if checkpoint_cb.best_model_path:
        model = model_class.load_from_checkpoint(
            checkpoint_cb.best_model_path,
            condition_dim=len(condition_columns),
            target_mean=target_scaler.mean,
            target_std=target_scaler.std,
            config=config,
        )
    if save_model:
        torch.save(model.state_dict(), os.path.join(results_path, "model.pt"))
    if not resumable:
        for ckpt in os.listdir(results_path):
            if ckpt.endswith(".ckpt"):
                os.unlink(os.path.join(results_path, ckpt))

    return {
        "backend_name": "chromagrt",
        "model": model,
        "trainer": trainer,
        "target_scaler": target_scaler,
        "condition_columns": condition_columns,
        "config": config,
        "best_checkpoint_path": checkpoint_cb.best_model_path,
        "best_validation_mae": float(checkpoint_cb.best_model_score) if checkpoint_cb.best_model_score is not None else None,
        "fit_seconds": fit_seconds,
    }


def load_chromagrt_predictor(checkpoint, condition_columns, target_scaler, config, model_class):
    model = model_class.load_from_checkpoint(
        checkpoint,
        map_location="cpu",
        condition_dim=len(condition_columns),
        target_mean=target_scaler.mean,
        target_std=target_scaler.std,
        config=config,
    )
    return {
        "model": model,
        "trainer": pl.Trainer(
            accelerator=config["accelerator"], devices=1, logger=False,
            enable_progress_bar=False, deterministic=True,
        ),
        "condition_columns": condition_columns,
        "target_scaler": target_scaler,
        "config": config,
    }


def predict_chromagrt(model_bundle, test_df):
    test_loader = _build_loader(
        test_df,
        condition_columns=model_bundle["condition_columns"],
        target_scaler=model_bundle["target_scaler"],
        config=model_bundle["config"],
        shuffle=False,
    )
    pred = model_bundle["trainer"].predict(model_bundle["model"], test_loader)
    return np.concatenate([batch.cpu().numpy() for batch in pred], axis=0)
