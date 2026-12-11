# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Run local GALA checkpoints through the cache-aware RNNT pipeline."""

import hydra

from nemo.collections.asr.inference.factory.pipeline_builder import PipelineBuilder
from nemo.collections.asr.inference.utils.manifest_io import dump_output, prepare_audio_data
from nemo.collections.asr.inference.utils.pipeline_eval import evaluate_pipeline
from nemo.collections.asr.inference.utils.progressbar import TQDMProgressBar
from nemo.collections.common.parts.adapter_modules import LatentRNNFormerAdapter
from nemo.utils import logging


def _get_underlying_asr_model(pipeline):
    """Return the NeMo ASR model stored inside the streaming pipeline wrapper."""
    asr_wrapper = getattr(pipeline, "asr_model", None)
    if asr_wrapper is None:
        return None
    return getattr(asr_wrapper, "asr_model", asr_wrapper)


def _configured_adapter_names(model):
    if model is None or not hasattr(model, "cfg") or "adapters" not in model.cfg:
        return []

    global_key = getattr(model, "adapter_global_cfg_key", None)
    return [name for name in model.cfg.adapters.keys() if name != global_key]


def _enabled_adapter_names(model):
    if model is None or not hasattr(model, "get_enabled_adapters"):
        return []

    try:
        return model.get_enabled_adapters()
    except Exception as exc:
        logging.warning(f"Could not query enabled adapters: {exc}")
        return []


def enable_requested_adapter(pipeline, adapter_name=None, disable_others=True, adapter_enabled=True):
    model = _get_underlying_asr_model(pipeline)
    if model is None:
        logging.warning("Could not find the underlying ASR model in the streaming pipeline.")
        return

    configured = _configured_adapter_names(model)
    if not configured:
        logging.warning(
            "No adapters were found in the loaded model. If this is unexpected, make sure `asr.model_name` points "
            "to the adapted `.nemo`, not the original baseline `.nemo`."
        )
        return

    logging.info(f"Configured adapters in loaded model: {configured}")
    logging.info(f"Enabled adapters before selection: {_enabled_adapter_names(model)}")

    if not adapter_enabled:
        model.set_enabled_adapters(enabled=False)
        model.eval()
        logging.info("Adapter inference disabled by adapter.enabled=false.")
        logging.info(f"Enabled adapters after disabling: {_enabled_adapter_names(model)}")
        return

    if adapter_name is None:
        logging.info("No adapter.name was provided. Keeping the adapter enabled state stored in the loaded model.")
        model.eval()
        return

    candidates = [adapter_name]
    if ":" not in adapter_name:
        candidates.append(f"encoder:{adapter_name}")

    last_error = None
    if disable_others:
        model.set_enabled_adapters(enabled=False)

    for candidate in candidates:
        try:
            model.set_enabled_adapters(candidate, enabled=True)
            model.eval()
            logging.info(f"Enabled adapter for streaming inference: {candidate}")
            logging.info(f"Enabled adapters after selection: {_enabled_adapter_names(model)}")
            return
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Could not enable adapter `{adapter_name}`. Tried {candidates}. "
        f"Configured adapter names are {configured}. Last error: {last_error}"
    )


def _require_enabled_gala_adapter(pipeline):
    model = _get_underlying_asr_model(pipeline)
    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        for layer in encoder.modules():
            adapters = getattr(layer, "adapter_layer", None)
            if adapters is None:
                continue
            if any(
                isinstance(adapters[name], LatentRNNFormerAdapter)
                for name in layer.get_enabled_adapters()
                if name in adapters
            ):
                return

    raise ValueError(
        "Public GALA inference requires a .nemo checkpoint with an enabled CTGM/GLSA GALA encoder adapter. "
        "Select the trained adapter with --adapter-name if needed."
    )


@hydra.main(version_base=None)
def main(cfg):
    logging.setLevel(cfg.log_level)
    audio, manifest, options, order = prepare_audio_data(cfg.audio_file, sort_by_duration=True)
    pipeline = PipelineBuilder.build_pipeline(cfg)
    adapter = cfg.get('adapter', {})
    enable_requested_adapter(pipeline, adapter_name=adapter.get('name'), adapter_enabled=adapter.get('enabled', True))
    _require_enabled_gala_adapter(pipeline)
    if cfg.run_steps < 1:
        raise ValueError("run_steps must be at least 1")
    for _ in range(cfg.warmup_steps):
        pipeline.run(audio, options=options)
    for _ in range(cfg.run_steps):
        output = pipeline.run(audio, options=options, progress_bar=TQDMProgressBar())
    dump_output(
        output=output,
        output_filename=cfg.output_filename,
        output_dir=cfg.output_dir,
        manifest=manifest,
        filepath_order=order,
    )
    evaluate_pipeline(cfg.output_filename, cfg)


if __name__ == '__main__':
    main()
