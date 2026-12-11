#!/usr/bin/env python3
"""Portable entry points for the SV-Speech GALA release."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir

ROOT = Path(__file__).resolve().parent
CACHE_DIR = Path(gettempdir()) / 'gala-speech'


def execute(entry, overrides, dry_run=False):
    command = [sys.executable, str(ROOT / entry), *overrides]
    print(json.dumps(command, indent=2), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'runtime')
    env.setdefault('NUMBA_CACHE_DIR', str(CACHE_DIR / 'numba'))
    env.setdefault('MPLCONFIGDIR', str(CACHE_DIR / 'matplotlib'))
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def train(args):
    config = args.config.resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    if config.suffix != '.yaml':
        raise ValueError('--config must point to a Hydra .yaml configuration')
    execute(
        'code/train.py',
        ['--config-path=' + str(config.parent), '--config-name=' + config.stem, *args.overrides],
        args.dry_run,
    )


def evaluate(args):
    if not args.dry_run:
        for path in (args.model, args.manifest):
            if not path.is_file():
                raise FileNotFoundError(path)
        args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    overrides = [
        '--config-path=' + str(ROOT / 'configs'), '--config-name=streaming',
        'asr.model_name=' + json.dumps(args.model.resolve().as_posix(), ensure_ascii=False),
        'audio_file=' + json.dumps(args.manifest.resolve().as_posix(), ensure_ascii=False),
        'output_filename=' + json.dumps(args.output.resolve().as_posix(), ensure_ascii=False),
        f'asr.device={args.device}', f'asr.compute_dtype={args.dtype}',
        f'asr.use_amp={str(args.device == "cuda").lower()}',
        f'streaming.batch_size={args.batch_size}', f'streaming.num_slots={args.batch_size}',
        f'streaming.att_context_size=[70,{args.lookahead}]', 'streaming.chunk_size_in_secs=null',
        '++adapter.enabled=true',
        'enable_itn=false', 'enable_nmt=false', 'calculate_wer=true', 'calculate_bleu=false',
        'warmup_steps=0', 'run_steps=1',
        'hydra.run.dir=' + json.dumps((args.output.resolve().parent / 'hydra').as_posix(), ensure_ascii=False),
    ]
    if args.adapter_name is not None:
        overrides.append('++adapter.name=' + json.dumps(args.adapter_name, ensure_ascii=False))
    execute('code/infer.py',
            [*overrides, *args.overrides], args.dry_run)


def score(args):
    # Exactly the same Raw scorer and Clean normalizer as the existing evaluation.
    sys.path.insert(0, str(ROOT / 'runtime'))
    os.environ.setdefault('MPLCONFIGDIR', str(CACHE_DIR / 'matplotlib'))
    os.environ.setdefault('NUMBA_CACHE_DIR', str(CACHE_DIR / 'numba'))
    from nemo.collections.asr.parts.utils.eval_utils import cal_write_wer
    from nemo.collections.asr.metrics.wer import word_error_rate_detail
    from whisper_normalizer.english import EnglishTextNormalizer

    args.output.parent.mkdir(parents=True, exist_ok=True)
    _, raw, _ = cal_write_wer(str(args.manifest), clean_groundtruth_text=False,
                             ignore_capitalization=True, ignore_punctuation=True,
                             output_filename=str(args.output.with_suffix('.raw.jsonl')))
    normalize = EnglishTextNormalizer()
    refs, hyps, normalized = [], [], []
    for line in args.manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row['text_whisper_norm'] = normalize(row['text']).strip()
        row['pred_text_whisper_norm'] = normalize(row['pred_text']).strip()
        if row['text_whisper_norm']:
            refs.append(row['text_whisper_norm'])
            hyps.append(row['pred_text_whisper_norm'])
        normalized.append(row)
    if not refs:
        raise ValueError('No nonempty normalized references')
    wer, tokens, ins, dele, sub = word_error_rate_detail(hypotheses=hyps, references=refs)
    result = {'raw': raw, 'clean': {'wer': wer, 'wer_percent': wer * 100,
              'reference_tokens': tokens, 'insertion_rate': ins, 'deletion_rate': dele,
              'substitution_rate': sub, 'scored_samples': len(refs),
              'skipped_empty_reference': len(normalized) - len(refs)},
              'normalizer': 'whisper_normalizer.english.EnglishTextNormalizer',
              'normalizer_applied_to': ['reference', 'hypothesis']}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    args.output.with_suffix('.normalized.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in normalized))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('train', help='Train with a user-supplied Hydra configuration')
    p.add_argument('--config', type=Path, required=True, help='Path to your own Hydra training YAML')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('overrides', nargs='*')
    p.set_defaults(func=train)
    p = subs.add_parser('evaluate', help='Cache-aware streaming inference with explicit adapter activation')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--adapter-name', help='Use the enabled adapter in the model when omitted')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/test.predictions.jsonl')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--dtype', choices=['float16', 'float32', 'bfloat16'], default='float16')
    p.add_argument('--lookahead', type=int, default=13)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('overrides', nargs='*')
    p.set_defaults(func=evaluate)
    p = subs.add_parser('score')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/scores.json')
    p.set_defaults(func=score)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
