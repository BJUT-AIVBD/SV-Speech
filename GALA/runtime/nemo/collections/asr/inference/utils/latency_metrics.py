# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from omegaconf import DictConfig

from nemo.collections.asr.inference.pipelines.base_pipeline import BasePipeline
from nemo.collections.asr.inference.streaming.framing.request_options import ASRRequestOptions
from nemo.collections.asr.inference.utils.progressbar import ProgressBar
from nemo.utils import logging
from nemo.utils.timers import SimpleTimer


def is_latency_metrics_enabled(cfg: DictConfig) -> bool:
    metrics_cfg = cfg.get("latency_metrics", {})
    return bool(metrics_cfg.get("enabled", False))


def run_pipeline_with_optional_latency_metrics(
    pipeline: BasePipeline,
    audio_filepaths: list[str],
    options: list[ASRRequestOptions] | None,
    cfg: DictConfig,
    progress_bar_factory: Callable[[], ProgressBar],
) -> tuple[dict, list[float], list[dict]]:
    if not is_latency_metrics_enabled(cfg):
        return _run_batched_pipeline(pipeline, audio_filepaths, options, cfg, progress_bar_factory)

    return _run_utterance_latency_pipeline(pipeline, audio_filepaths, options, cfg)


def _run_batched_pipeline(
    pipeline: BasePipeline,
    audio_filepaths: list[str],
    options: list[ASRRequestOptions] | None,
    cfg: DictConfig,
    progress_bar_factory: Callable[[], ProgressBar],
) -> tuple[dict, list[float], list[dict]]:
    timer = SimpleTimer()
    measurements = []
    output = {}
    for run_step in range(cfg.warmup_steps + cfg.run_steps):
        if run_step < cfg.warmup_steps:
            logging.info(f"Running warmup step {run_step}")
        else:
            logging.info(f"Running inference step {run_step}")

        progress_bar = progress_bar_factory()
        timer.reset()
        timer.start(device=pipeline.device)
        output = pipeline.run(audio_filepaths, progress_bar=progress_bar, options=options)
        timer.stop(pipeline.device)
        if run_step >= cfg.warmup_steps:
            measurements.append(timer.total_sec())

    return output, measurements, []


def _run_utterance_latency_pipeline(
    pipeline: BasePipeline,
    audio_filepaths: list[str],
    options: list[ASRRequestOptions] | None,
    cfg: DictConfig,
) -> tuple[dict, list[float], list[dict]]:
    logging.info(
        "Utterance latency metrics enabled. Running one audio file at a time to measure wall-clock latency."
    )

    dataset_timer = SimpleTimer()
    utterance_timer = SimpleTimer()
    measurements = []
    latency_records = []
    output = {}
    total_steps = cfg.warmup_steps + cfg.run_steps

    for run_step in range(total_steps):
        if run_step < cfg.warmup_steps:
            logging.info(f"Running latency warmup step {run_step}")
        else:
            logging.info(f"Running latency inference step {run_step}")

        step_output = {}
        dataset_timer.reset()
        dataset_timer.start(device=pipeline.device)
        for idx, audio_filepath in enumerate(audio_filepaths):
            request_options = [options[idx]] if options is not None else None
            utterance_timer.reset()
            utterance_timer.start(device=pipeline.device)
            single_output = pipeline.run([audio_filepath], options=request_options)
            utterance_timer.stop(pipeline.device)

            if run_step >= cfg.warmup_steps:
                latency_records.append(
                    {
                        "audio_filepath": audio_filepath,
                        "run_step": run_step - cfg.warmup_steps,
                        "latency_sec": utterance_timer.total_sec(),
                    }
                )

            if run_step == total_steps - 1:
                step_output[idx] = next(iter(single_output.values()))

        dataset_timer.stop(pipeline.device)
        if run_step >= cfg.warmup_steps:
            measurements.append(dataset_timer.total_sec())
        if run_step == total_steps - 1:
            output = step_output

    return output, measurements, latency_records


def log_and_dump_latency_metrics(
    latency_records: list[dict],
    durations: dict[str, float],
    output_filename: str,
    cfg: DictConfig,
) -> None:
    if len(latency_records) == 0:
        return

    latencies_sec = [record["latency_sec"] for record in latency_records]
    latencies_ms = [latency * 1000.0 for latency in latencies_sec]
    total_latency_sec = sum(latencies_sec)
    total_audio_sec = sum(durations.get(record["audio_filepath"], 0.0) for record in latency_records)

    summary = {
        "count": len(latency_records),
        "avg_ms": sum(latencies_ms) / len(latencies_ms),
        "min_ms": min(latencies_ms),
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "p99_ms": _percentile(latencies_ms, 99),
        "max_ms": max(latencies_ms),
        "total_audio_sec": total_audio_sec,
        "total_latency_sec": total_latency_sec,
        "rtf": total_latency_sec / total_audio_sec if total_audio_sec > 0 else float("inf"),
        "rtfx": total_audio_sec / total_latency_sec if total_latency_sec > 0 else float("inf"),
    }

    logging.info(
        "Utterance latency: "
        f"avg={summary['avg_ms']:.2f}ms, "
        f"p50={summary['p50_ms']:.2f}ms, "
        f"p95={summary['p95_ms']:.2f}ms, "
        f"p99={summary['p99_ms']:.2f}ms, "
        f"rtf={summary['rtf']:.4f}, "
        f"rtfx={summary['rtfx']:.2f}"
    )

    for record in latency_records:
        audio_filepath = record["audio_filepath"]
        duration_sec = durations.get(audio_filepath)
        record["duration_sec"] = duration_sec
        record["rtf"] = record["latency_sec"] / duration_sec if duration_sec else None

    metrics_cfg = cfg.get("latency_metrics", {})
    metrics_filename = metrics_cfg.get("output_filename", None)
    if metrics_filename is None:
        metrics_filename = f"{output_filename}.latency.json"

    metrics_path = Path(metrics_filename)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fout:
        json.dump({"summary": summary, "utterances": latency_records}, fout, indent=2, ensure_ascii=False)
        fout.write("\n")

    logging.info(f"Latency metrics written to {metrics_path}")


def _percentile(values: list[float], percentile: float) -> float:
    if len(values) == 0:
        return float("nan")
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]

    rank = (len(sorted_values) - 1) * percentile / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
