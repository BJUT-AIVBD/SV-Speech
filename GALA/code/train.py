# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from dataclasses import is_dataclass
from typing import Union

import lightning.pytorch as pl
from omegaconf import DictConfig, OmegaConf, open_dict

from nemo.collections.asr.losses.rnnt import RNNTLoss
from nemo.collections.asr.losses.streaming_consistency import install_streaming_consistency
from nemo.collections.asr.models import ASRModel
from nemo.core import adapter_mixins
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg


def update_model_config_to_support_adapter(model_cfg, current_cfg):
    with open_dict(model_cfg):
        # Override prediction logging in config
        model_cfg.log_prediction = current_cfg.model.get('log_prediction', False)

        # Update encoder adapter compatible config
        adapter_metadata = adapter_mixins.get_registered_adapter(model_cfg.encoder._target_)
        if adapter_metadata is not None:
            model_cfg.encoder._target_ = adapter_metadata.adapter_class_path

        # Match the attention context in the regular and cached training branches.
        model_cfg.encoder.att_context_size = list(current_cfg.model.att_context_size)
        model_cfg.encoder.att_context_probs = None


def update_model_cfg(original_cfg, new_cfg):
    with open_dict(original_cfg), open_dict(new_cfg):
        # force inject some keys into the config
        whitelist_keys = [
            'num_workers',
            'pin_memory',
            'batch_duration',
            'num_buckets',
            'bucket_buffer_size',
            'pretokenize',
            'min_tps',
            'max_tps',
            'concurrent_bucketing',
        ]
        for wkey in whitelist_keys:
            if wkey in new_cfg:
                original_cfg[wkey] = new_cfg[wkey]
                print(f"Injecting white listed key `{wkey}` into config")

        # drop keys which don't exist in old config and are not whitelisted
        new_keys = list(new_cfg.keys())
        for key in new_keys:
            if key not in original_cfg:
                new_cfg.pop(key)
                print("Removing unavailable key from config :", key)

        new_cfg = OmegaConf.merge(original_cfg, new_cfg)
    return new_cfg


def add_global_adapter_cfg(model: ASRModel, global_adapter_cfg: Union[DictConfig, dict]):
    # Convert to DictConfig from dict or Dataclass
    if is_dataclass(global_adapter_cfg):
        global_adapter_cfg = OmegaConf.structured(global_adapter_cfg)

    if not isinstance(global_adapter_cfg, DictConfig):
        global_adapter_cfg = DictConfig(global_adapter_cfg)

    # Update the model.cfg with information about the new adapter global cfg
    with open_dict(global_adapter_cfg), open_dict(model.cfg):
        if 'adapters' not in model.cfg:
            model.cfg.adapters = OmegaConf.create({})

        # Add the global config for adapters to the model's internal config
        model.cfg.adapters[model.adapter_global_cfg_key] = global_adapter_cfg

        # Update all adapter modules (that already exist) with this global adapter config
        model.update_adapter_cfg(model.cfg.adapters)


def maybe_force_pytorch_rnnt_loss(model: ASRModel, cfg: DictConfig) -> None:
    if not cfg.model.get("force_pytorch_rnnt_loss", False):
        return

    if not hasattr(model, "joint") or not hasattr(model, "decoder"):
        logging.warning("Skipping PyTorch RNNT loss override because this model does not look like an RNNT model.")
        return

    with open_dict(model.cfg):
        if "loss" not in model.cfg or model.cfg.loss is None:
            model.cfg.loss = OmegaConf.create({})
        model.cfg.loss.loss_name = "pytorch"

    model.loss = RNNTLoss(
        num_classes=model.joint.num_classes_with_blank - 1,
        loss_name="pytorch",
        loss_kwargs=None,
    )

    if hasattr(model.joint, "set_fuse_loss_wer"):
        model.joint.set_fuse_loss_wer(False)
    if hasattr(model.decoding, "joint_fused_batch_size"):
        model.decoding.joint_fused_batch_size = -1

    with open_dict(model.cfg):
        if "joint" in model.cfg:
            model.cfg.joint.fuse_loss_wer = False
        if "decoding" in model.cfg:
            model.cfg.decoding.fused_batch_size = -1

    logging.info("Forced RNNT loss to PyTorch implementation and disabled fused Joint-Loss-WER.")


def maybe_validate_after_fit(trainer: pl.Trainer, model: ASRModel, cfg: DictConfig) -> None:
    if not cfg.model.get("validate_after_fit", False):
        return

    if 'validation_ds' not in cfg.model or cfg.model.validation_ds.get("manifest_filepath", None) is None:
        logging.warning("Skipping post-training validation because no validation manifest was configured.")
        return

    logging.info("Running validation after training to report WER.")
    validation_results = trainer.validate(model, verbose=True)
    logging.info(f"Post-training validation results: {validation_results}")


class TrainLossLoggingCallback(pl.Callback):
    def __init__(self, log_every_n_steps: int):
        self.log_every_n_steps = max(1, int(log_every_n_steps or 1))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step % self.log_every_n_steps != 0:
            return

        loss = outputs.get('loss') if isinstance(outputs, dict) else outputs
        if loss is None:
            return

        if hasattr(loss, 'detach'):
            loss = loss.detach().float().item()

        optimizer = getattr(pl_module, '_optimizer', None)
        lr = optimizer.param_groups[0]['lr'] if optimizer is not None and optimizer.param_groups else None
        log_msg = f"Training loss: step={step}, batch_idx={batch_idx}, train_loss={float(loss):.6f}"
        if lr is not None:
            log_msg += f", learning_rate={lr:.6g}"
        logging.info(log_msg)




@hydra_runner(config_path=None)
def main(cfg):
    logging.info(f'Hydra config: {OmegaConf.to_yaml(cfg)}')

    if cfg.get('seed') is not None:
        pl.seed_everything(int(cfg.seed), workers=True)

    consistency_cfg = cfg.model.get("consistency", {})
    consistency_beta = float(consistency_cfg.get("beta", 0.0))
    logging.info(f"Consistency experiment beta={consistency_beta}.")

    if cfg.model.pretrained_model is None and cfg.model.nemo_model is None:
        raise ValueError("Either set `cfg.model.nemo_model` or `cfg.model.pretrained_model`")
    if cfg.model.pretrained_model is not None and cfg.model.nemo_model is not None:
        raise ValueError("Cannot set both `cfg.model.nemo_model` and `cfg.model.pretrained_model`. Select one only.")

    trainer = pl.Trainer(**resolve_trainer_cfg(cfg.trainer))
    exp_log_dir = exp_manager(trainer, cfg.get("exp_manager", None))
    trainer.callbacks.append(TrainLossLoggingCallback(cfg.trainer.get("log_every_n_steps", 50)))

    if cfg.model.pretrained_model is not None:
        model_cfg = ASRModel.from_pretrained(cfg.model.pretrained_model, return_config=True)
        update_model_config_to_support_adapter(model_cfg, cfg)
        model = ASRModel.from_pretrained(cfg.model.pretrained_model, override_config_path=model_cfg, trainer=trainer)

    else:
        model_cfg = ASRModel.restore_from(cfg.model.nemo_model, return_config=True)
        update_model_config_to_support_adapter(model_cfg, cfg)
        model = ASRModel.restore_from(cfg.model.nemo_model, override_config_path=model_cfg, trainer=trainer)

    maybe_force_pytorch_rnnt_loss(model, cfg)

    # Setup model for finetuning (train and validation only)
    cfg.model.train_ds = update_model_cfg(model.cfg.train_ds, cfg.model.train_ds)
    model.setup_training_data(cfg.model.train_ds)

    if 'validation_ds' in cfg.model:
        cfg.model.validation_ds = update_model_cfg(model.cfg.validation_ds, cfg.model.validation_ds)
        model.setup_multiple_validation_data(cfg.model.validation_ds)

    # Setup optimizer
    model.setup_optimization(cfg.model.optim)

    # Setup spec augmentation
    if 'spec_augment' in cfg.model:
        model.spec_augmentation = model.from_config_dict(cfg.model.spec_augment)
    else:
        model.spec_augmentation = None
        del model.cfg.spec_augment

    # Setup adapters
    with open_dict(cfg.model.adapter):
        # Extract the name of the adapter (must be give for training)
        adapter_name = cfg.model.adapter.pop("adapter_name")
        adapter_type = cfg.model.adapter.pop("adapter_type")
        adapter_module_name = cfg.model.adapter.pop("adapter_module_name", None)
        adapter_state_dict_name = cfg.model.adapter.pop("adapter_state_dict_name", None)

        # Resolve the config of the specified `adapter_type`
        if adapter_type not in cfg.model.adapter.keys():
            raise ValueError(
                f"Adapter type ({adapter_type}) config could not be found. Adapter setup config - \n"
                f"{OmegaConf.to_yaml(cfg.model.adapter)}"
            )

        adapter_type_cfg = cfg.model.adapter[adapter_type]
        print(f"Found `{adapter_type}` config :\n" f"{OmegaConf.to_yaml(adapter_type_cfg)}")

        # Augment adapter name with module name, if not provided by user
        if adapter_module_name is not None and ':' not in adapter_name:
            adapter_name = f'{adapter_module_name}:{adapter_name}'

        # Extract the global adapter config, if provided
        adapter_global_cfg = cfg.model.adapter.pop(model.adapter_global_cfg_key, None)
        if adapter_global_cfg is not None:
            add_global_adapter_cfg(model, adapter_global_cfg)

    model.add_adapter(adapter_name, cfg=adapter_type_cfg)
    assert model.is_adapter_available()

    # Disable all other adapters, enable just the current adapter.
    model.set_enabled_adapters(enabled=False)  # disable all adapters prior to training
    model.set_enabled_adapters(adapter_name, enabled=True)  # enable just one adapter by name

    # First, Freeze all the weights of the model (not just encoder, everything)
    model.freeze()
    # Activate dropout() and other modules that depend on train mode.
    model = model.train()
    # Then, Unfreeze just the adapter weights that were enabled above (no part of encoder/decoder/joint/etc)
    model.unfreeze_enabled_adapters()

    install_streaming_consistency(model, consistency_beta)

    # Update model config prior to training
    model.cfg = model.cfg

    # Finally, train model
    resume_ckpt_path = cfg.model.get("resume_ckpt_path", None)
    if resume_ckpt_path:
        logging.info(f"Restoring training state from {resume_ckpt_path}")
        trainer.fit(model, ckpt_path=resume_ckpt_path)
    else:
        trainer.fit(model)
    maybe_validate_after_fit(trainer, model, cfg)

    # Save the adapter state dict
    if adapter_state_dict_name is not None:
        state_path = exp_log_dir if exp_log_dir is not None else os.getcwd()
        ckpt_path = os.path.join(state_path, "checkpoints")
        if os.path.exists(ckpt_path):
            state_path = ckpt_path
        state_path = os.path.join(state_path, adapter_state_dict_name)

        # Save the adapter parameters separately from the full model.
        model.save_adapters(str(state_path))

if __name__ == '__main__':
    main()  # noqa pylint: disable=no-value-for-parameter
