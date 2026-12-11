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


"""Consistency regularization between full and cache-aware RNN-T encoding."""

from types import MethodType

import torch

from nemo.utils import logging


def install_streaming_consistency(model, beta: float) -> None:
    """Add the weighted streaming consistency loss to the model's training step."""
    if beta == 0.0:
        return

    original_training_step = model.training_step

    def consistency_training_step(self, batch, batch_nb):
        result, regular, streaming = _run_training_branches(
            self.encoder, original_training_step, batch, batch_nb
        )
        consistency_loss = _valid_frame_squared_l2(regular, streaming)
        total_loss = result["loss"] + beta * consistency_loss
        logging.info(
            "Consistency loss: beta=%.6g value=%.8g total_loss=%.8g",
            beta,
            float(consistency_loss.detach()),
            float(total_loss.detach()),
        )
        self.log("train_consistency_loss", consistency_loss.detach(), on_step=True, on_epoch=False)
        self.log("train_loss_with_consistency", total_loss.detach(), on_step=True, on_epoch=False)
        result["loss"] = total_loss
        return result

    model.training_step = MethodType(consistency_training_step, model)


def _run_training_branches(encoder, training_step, batch, batch_nb):
    encoder_input = None
    regular = None

    def capture_encoder_forward(_module, args, kwargs, output):
        nonlocal encoder_input, regular
        # Reuse the regular branch's input, including any feature augmentation.
        signal = args[0] if args else kwargs["audio_signal"]
        lengths = args[1] if len(args) > 1 else kwargs["length"]
        encoder_input = (signal, lengths)
        regular = output[:2]

    hook = encoder.register_forward_hook(capture_encoder_forward, with_kwargs=True)
    try:
        result = training_step(batch, batch_nb)
    finally:
        hook.remove()

    if regular is None:
        raise RuntimeError("Could not capture the regular encoder output.")
    streaming = _run_cache_aware_encoder_on_chunks(encoder, *encoder_input)
    return result, regular, streaming


def _valid_frame_squared_l2(regular, streaming):
    """Average squared L2 distance over frames valid in both branches."""
    full_encoded, full_lengths = regular
    stream_encoded, stream_lengths = streaming
    target_len = min(full_encoded.size(-1), stream_encoded.size(-1))
    if target_len <= 0:
        raise RuntimeError("No overlapping encoder frames available for consistency loss.")

    lengths = torch.minimum(full_lengths, stream_lengths).clamp(max=target_len)
    valid = torch.arange(target_len, device=full_encoded.device) < lengths[:, None]
    regular_frames = full_encoded[..., :target_len].transpose(1, 2)[valid]
    streaming_frames = stream_encoded[..., :target_len].transpose(1, 2)[valid]
    squared_distance = (regular_frames.float() - streaming_frames.float()).square().sum()
    return squared_distance / valid.sum().clamp_min(1)


def _iter_streaming_adapters(encoder):
    for module in encoder.modules():
        adapter_layer = getattr(module, "adapter_layer", None)
        if adapter_layer is not None:
            for adapter in adapter_layer.values():
                if hasattr(adapter, "set_streaming_cache_stream_ids"):
                    yield adapter


@torch.no_grad()
def _run_cache_aware_encoder_on_chunks(encoder, processed_signal, processed_len):
    """Simulate online encoder execution over the current batch."""
    if getattr(encoder, "streaming_cfg", None) is None:
        encoder.setup_streaming_params()

    batch_size = processed_signal.size(0)
    cache_channel, cache_time, cache_len = encoder.get_initial_cache_state(
        batch_size=batch_size,
        dtype=processed_signal.dtype,
        device=processed_signal.device,
    )
    adapters = list(_iter_streaming_adapters(encoder))
    stream_ids = list(range(batch_size))

    cfg = encoder.streaming_cfg
    outputs = []
    lengths = torch.zeros_like(processed_len)
    start = 0
    try:
        for adapter in adapters:
            adapter.reset_streaming_cache()
            adapter.set_streaming_cache_stream_ids(stream_ids)
        while start < processed_signal.size(-1):
            # The first chunk has no pre-encoder history. Later chunks carry
            # the context needed by the subsampler and drop its repeated outputs.
            index = 0 if start == 0 else -1
            chunk_size = cfg.chunk_size[index] if isinstance(cfg.chunk_size, (list, tuple)) else cfg.chunk_size
            shift = cfg.shift_size[index] if isinstance(cfg.shift_size, (list, tuple)) else cfg.shift_size
            if chunk_size < 1 or shift < 1:
                raise ValueError("Streaming chunk size and shift must be positive")
            history = cfg.pre_encode_cache_size if start else 0
            if isinstance(history, (list, tuple)):
                history = history[-1]
            left = max(0, start - history)
            chunk = processed_signal[..., left : start + chunk_size]
            padding = max(0, history - start)
            if padding:
                chunk = torch.nn.functional.pad(chunk, (padding, 0))
            valid = (processed_len - left + padding).clamp(min=0, max=chunk.size(-1))
            full_chunk_size = history + chunk_size
            if chunk.size(-1) < full_chunk_size:
                chunk = torch.nn.functional.pad(chunk, (0, full_chunk_size - chunk.size(-1)))
            encoded, encoded_len, cache_channel, cache_time, cache_len = encoder.cache_aware_stream_step(
                processed_signal=chunk,
                processed_signal_length=valid,
                cache_last_channel=cache_channel,
                cache_last_time=cache_time,
                cache_last_channel_len=cache_len,
                keep_all_outputs=False,
                drop_extra_pre_encoded=cfg.drop_extra_pre_encoded if start else 0,
            )
            outputs.append(encoded)
            lengths += encoded_len
            start += shift
    finally:
        for adapter in adapters:
            adapter.reset_streaming_cache()
            adapter.set_streaming_cache_stream_ids(None)
    return torch.cat(outputs, dim=-1), lengths
