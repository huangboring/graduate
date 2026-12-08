"""Train VSAS with pairwise ranking and a frozen reconstruction backend."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch

from .egohumans import _hash
from .preparation_cache import atomic_json, atomic_npz
from .reconstruction import PROTOCOL, ReconstructionHistory
from .replay import align_frame_ids, load_sequence
from .rollout import Rollout
from .selection import SelectionConfig, masks_for
from .selector import ViewSelector
from .single_exo import SingleExo


def _run(data, model, selector, config, mode, seed=2026, windows=None, optimiser=None,
         match_rows=None, chunk_size=32, batch_size=16):
    """Every reported prediction uses a past-only window and its last output."""
    frames, ids, sizes, fixed, requester, _, truth, rotations = data
    stop = min(len(frames)-1, windows*model.window) if windows is not None else len(frames)-1
    rollout = Rollout(selector, frames, requester, truth[:, 15], rotations, sizes, fixed, config, seed)
    history = ReconstructionHistory(data, model, batch_size)
    rows, predictions, joint_states, terms = [], [], [], []
    for index in range(1, stop+1):
        step = rollout.step(frames[index], index, mode, match_rows[index-1] if match_rows is not None else None)
        prediction = history.predict(index, step.points, step.states)[0]
        target = torch.as_tensor(truth[index], device=prediction.device)
        error = torch.linalg.vector_norm(prediction-target, dim=-1).mean()
        if not bool(torch.isfinite(error)):
            raise FloatingPointError('Nonfinite reconstruction; check calibration and weights')
        if optimiser is not None:
            terms.append(error)
            if index % chunk_size == 0 or index == stop:
                optimiser.zero_grad(set_to_none=True)
                torch.stack(terms).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1., error_if_nonfinite=True)
                optimiser.step()
                terms = []
                rollout.detach()
        history.append(index, step.points, step.states)
        rows.append({'frame': ids[index], 'selected': list(step.selected),
            'mpjpe_mm': float(error.detach())*1000,
            'triangulated_joints': int((step.states == 2).sum()), **step.trace})
        predictions.append(prediction.detach().cpu().numpy())
        joint_states.append(step.states)
    return rows, np.asarray(predictions), np.asarray(joint_states)


def _checkpoint_path(path):
    path = Path(path).resolve()
    return path/'checkpoint.pt' if path.is_dir() else path


def _save(path, selector, model, optimiser, epoch, history, best_validation):
    temporary = path.with_suffix('.tmp')
    torch.save({'architecture_version': selector.architecture_version,
        'selector': selector.state_dict(), 'adapter': model.adapter.state_dict(),
        'optimiser': optimiser.state_dict(), 'epoch': epoch, 'history': history,
        'best_validation_mm': best_validation}, temporary)
    temporary.replace(path)


def _load_data(entry, model, default_sources=None, max_windows=None):
    from .preparation_quality import check_preparation
    from .scorer_experiments import restrict_sources
    prepared, sequence = Path(entry['prepared']).resolve(), Path(entry['sequence']).resolve()
    manifest = json.loads((prepared/'manifest.json').read_text(encoding='utf-8'))
    if (manifest['scene_id'], manifest['sequence_id']) != (sequence.parent.name, sequence.name):
        raise ValueError('Prepared input and raw sequence identify different sessions')
    quality = check_preparation(prepared/'replay.npz')
    frames = restrict_sources(load_sequence(prepared/'replay.npz'), entry.get('sources', default_sources))
    requester, target = manifest['requester_id'], manifest['target_id']
    if any(f.observation.target_id != target for f in frames):
        raise ValueError('Manifest target differs from replay target')
    ids, sizes = None, {}
    for source in (requester, *frames[0].candidates):
        pair = Path(manifest.get('pairs', {}).get(source, source))
        if not pair.is_absolute():
            pair = prepared/pair
        grid = json.loads((pair/'meta.json').read_text(encoding='utf-8'))['raw_frame_ids']
        if ids is not None and grid != ids:
            raise ValueError(f'Raw capture frame grid differs for {source}')
        ids = grid
        with np.load(pair/'observer.npz', allow_pickle=False) as camera:
            sizes[source] = tuple(int(x) for x in camera['observer_img_size'][:2])
    frames = align_frame_ids(frames, ids)
    if max_windows is not None:
        limit = min(len(frames), max_windows*model.window+1)
        frames, ids = frames[:limit], ids[:limit]
    if len(frames) < 2:
        raise ValueError('Need initialization and at least one decision frame')
    masks_for(len(frames[0].candidates))  # fail before an exponential label job starts
    sparse, truth, rotations = model.load_tracking(sequence, target, ids)
    if (len(sparse) < len(frames)-1 or len(truth) != len(frames)
            or len(rotations) != len(frames) or not np.isfinite(truth).all()):
        raise ValueError('Tracking/reference arrays do not align with capture frames')
    fixed = {s for s in frames[0].candidates if (sequence/'exo'/s).is_dir()}
    data = frames, ids, sizes, fixed, requester, sparse, truth, rotations
    digest = hashlib.sha256()
    for array in (sparse, truth, rotations):
        digest.update(np.ascontiguousarray(array).tobytes())
    descriptor = {'prepared': str(prepared), 'sequence': str(sequence),
        'replay_sha256': _hash(prepared/'replay.npz'), 'tracking_reference_sha256': digest.hexdigest(),
        'sources': list(frames[0].candidates), 'target_id': target, 'requester_id': requester,
        'raw_frame_range': [ids[0], ids[-1]], 'decision_frames': len(frames)-1}
    return data, descriptor, quality


def _split_entries(prepared, sequence, split_config):
    if split_config is None:
        return {'train': [{'prepared': prepared, 'sequence': sequence}], 'validation': [], 'test': []}
    path = Path(split_config).resolve()
    entries = json.loads(path.read_text(encoding='utf-8'))
    if set(entries)-{'train', 'validation', 'test'} or not entries.get('train'):
        raise ValueError('Split config needs train and optional validation/test lists')
    output = {}
    for split in ('train', 'validation', 'test'):
        output[split] = []
        for item in entries.get(split, []):
            row = dict(item)
            for key in ('prepared', 'sequence'):
                p = Path(row[key])
                row[key] = str((path.parent/p).resolve() if not p.is_absolute() else p.resolve())
            output[split].append(row)
    return output


def load_adapter(path, model, contract):
    """Explicit adapter import only. Never import an old selector or label cache."""
    path = _checkpoint_path(path)
    previous = json.loads((path.parent/'experiment.json').read_text(encoding='utf-8'))
    if previous.get('joint_weights') != 'vitpose':
        raise ValueError('Adapter must use ViTPose joint confidences')
    if previous.get('checkpoint_sha256') != contract['checkpoint_sha256']:
        raise ValueError('Adapter uses different official reconstruction weights')
    if 'training_inputs' in previous:
        if previous['training_inputs'] != contract['training_inputs']:
            raise ValueError('Frozen adapter training inputs differ; refit or use the matching adapter')
    else:
        # Earlier single-sequence adapters may be deliberately imported via --adapter-from.
        current = contract['training_inputs']
        if len(current) != 1 or any(previous.get(k) != current[0][k] for k in
                ('sequence', 'replay_sha256', 'sources', 'target_id', 'requester_id')):
            raise ValueError('Legacy adapter differs in dataset, target or camera set')
        if previous.get('windows') != current[0]['decision_frames']//model.window:
            raise ValueError('Legacy adapter training frame range differs')
    state = torch.load(path, map_location=model.device, weights_only=True)
    model.adapter.load_state_dict(state['adapter'], strict=True)
    return path, previous.get('reconstruction_protocol', 'legacy_block_window_v2')


@torch.no_grad()
def _evaluate_many(datasets, model, selector, config, batch_size=16):
    selector.eval()
    details, total, frames = [], 0., 0
    for data, descriptor, _ in datasets:
        rows, _, _ = _run(data, model, selector, config, 'learned', batch_size=batch_size)
        mean = float(np.mean([r['mpjpe_mm'] for r in rows]))
        details.append({'sequence': descriptor['sequence'], 'mpjpe_mm': mean, 'frames': len(rows)})
        total += sum(r['mpjpe_mm'] for r in rows); frames += len(rows)
    return (total/frames if frames else None), details


def train(prepared, sequence, output, repo='external/EgoExoMoCap', checkpoint=None, device='cuda',
          epochs=100, max_windows=None, resume=False, render=True, stage='selector',
          adapter_from=None, scorer='vsas', sources=None, evaluate_from=None, save_every=25,
          label_stride=8, tau_mm=10., chunk_size=32, batch_size=16, radius=5., lr=1e-4,
          split_config=None, validation_every=5, exploration_start=.3, exploration_end=.05,
          exploration_decay_epochs=50, compare_original=False, check_only=False):
    from .scorer_experiments import evaluate_policies, load_transfer
    from .selection_video import export_outputs, image_paths, raw_joint_overlay
    from .subset_training import SubsetTargetCache, fit_epoch
    if (min(epochs, save_every, label_stride, chunk_size, batch_size, validation_every,
            exploration_decay_epochs) < 1 or not math.isfinite(tau_mm) or tau_mm <= 0
            or not math.isfinite(lr) or lr <= 0 or not 0 <= exploration_end <= exploration_start <= 1
            or (max_windows is not None and max_windows < 1)):
        raise ValueError('Invalid positive training settings or exploration probabilities')
    if stage not in ('adapter', 'selector'):
        raise ValueError('Unknown training stage')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this Python environment')
    torch.manual_seed(2026)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output, repo = Path(output).resolve(), Path(repo).resolve()
    checkpoint = Path(checkpoint).resolve() if checkpoint else repo/'model_zoo/egohumans_syn_tracker_3pt/model.pth'
    model = SingleExo(repo, checkpoint, device)
    entries = _split_entries(prepared, sequence, split_config)
    datasets = {split: [_load_data(e, model, sources, max_windows) for e in rows]
                for split, rows in entries.items()}
    seen = {}
    for split, items in datasets.items():
        for _, d, _ in items:
            key = d['sequence']  # Entire sequences, including all targets/cameras, stay together.
            if key in seen:
                raise ValueError(f'Sequence duplicated across {seen[key]} and {split}; split by full sequence')
            seen[key] = split
    selector = ViewSelector(scorer).to(device)
    config = SelectionConfig(radius)
    contract = {'architecture_version': selector.architecture_version, 'stage': stage,
        'checkpoint_sha256': _hash(checkpoint), 'training_inputs': [d for _, d, _ in datasets['train']],
        'validation_inputs': [d for _, d, _ in datasets['validation']],
        'test_inputs': [d for _, d, _ in datasets['test']],
        'policy': 'highest_subset_score', 'joint_weights': 'vitpose', 'appearance': 'none',
        'encoding': 'frame_difference_71_41', 'scorer': scorer, 'label_stride': label_stride,
        'objective': 'adapter_all_views_mpjpe' if stage == 'adapter' else 'pairwise_soft_bce_ranking',
        'reconstruction_protocol': PROTOCOL, 'window': model.window, 'radius_m': radius,
        'tau_mm': tau_mm, 'chunk_size': chunk_size, 'batch_size': batch_size,
        'lr': lr if stage == 'selector' else 3e-4,
        'weight_decay': .01, 'validation_every': validation_every,
        'exploration_start': exploration_start, 'exploration_end': exploration_end,
        'exploration_decay_epochs': exploration_decay_epochs,
        'scope': 'held-out full sequences' if datasets['validation'] else 'IN-SAMPLE; no validation sequence supplied',
        'tracking': 'synthetic target trackers; initial reference-derived floor; no GT input to VSAS'}
    primary, descriptor, quality = datasets['train'][0]
    if check_only:
        # Exercise actual CUDA/model/calibration interfaces before a long training job.
        selector.eval()
        with torch.no_grad():
            for split, items in datasets.items():
                for data, d, _ in items:
                    frames, _, sizes, fixed, requester, _, truth, rotations = data
                    rollout = Rollout(selector, frames, requester, truth[:,15], rotations,
                                      sizes, fixed, config)
                    step = rollout.step(frames[1], 1)
                    history_probe = ReconstructionHistory(data, model, batch_size)
                    probe_count = min(batch_size, len(rollout.latest_subsets.logits))
                    prediction = history_probe.predict(1,
                        np.repeat(step.points[None], probe_count, axis=0),
                        np.repeat(step.states[None], probe_count, axis=0))
                    if prediction.shape != (probe_count,22,3) or not bool(torch.isfinite(prediction).all()):
                        raise RuntimeError('Backend preflight produced invalid batched reconstruction')
                    print(json.dumps({'preflight': 'passed', 'split': split,
                        'sequence': d['sequence'], 'subsets': len(rollout.latest_subsets.logits),
                        'device': device, 'prediction_shape': list(prediction.shape)}), flush=True)
        return {'preflight': 'passed'}
    if evaluate_from:
        if split_config:
            raise ValueError('Use explicit prepared/sequence for fixed-weight camera/sequence evaluation')
        load_transfer(evaluate_from, selector, model, contract, primary[0][0].candidates,
                      Path(descriptor['sequence']), output)
        result = evaluate_policies(primary, model, selector, config, batch_size=batch_size)
        atomic_json(output/'camera_transfer.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return result
    if stage == 'selector':
        if not adapter_from:
            raise ValueError('Selector training requires --adapter-from (a frozen residual adapter)')
        frozen, backend_training_protocol = load_adapter(adapter_from, model, contract)
        model.adapter.eval().requires_grad_(False)
        contract.update(frozen_from=str(frozen), frozen_sha256=_hash(frozen),
                        adapter_training_protocol=backend_training_protocol)
        optimiser = torch.optim.AdamW(selector.parameters(), lr=lr, weight_decay=.01)
    else:
        if adapter_from:
            raise ValueError('Adapter fitting does not accept --adapter-from')
        selector.requires_grad_(False)
        optimiser = torch.optim.AdamW(model.adapter.parameters(), lr=3e-4, weight_decay=.01)
    saved, start, history, best = output/'checkpoint.pt', 0, [], None
    if resume:
        old = json.loads((output/'experiment.json').read_text(encoding='utf-8'))
        if old != contract:
            raise ValueError('Resume config/input differs or old architecture: use a fresh output directory')
        state = torch.load(saved, map_location=device, weights_only=True)
        if state.get('architecture_version') != selector.architecture_version:
            raise ValueError('Old selector checkpoint is incompatible with VSAS')
        selector.load_state_dict(state['selector'], strict=True)
        model.adapter.load_state_dict(state['adapter'], strict=True)
        optimiser.load_state_dict(state['optimiser'])
        start, history, best = state['epoch'], state['history'], state.get('best_validation_mm')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a fresh output or use --resume')
    if start > epochs:
        raise ValueError('Final epoch is lower than saved epoch')
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'experiment.json', contract)
    atomic_json(output/'preparation_quality.json', quality)
    atomic_json(output/'model_architecture.json', selector.architecture_summary())
    atomic_json(output/'candidate_subsets.json', {'sources': descriptor['sources'],
        'masks': masks_for(len(descriptor['sources'])).tolist(), 'tie_break': 'first binary-order subset',
        'initialization': 'acquire all once; not counted as a decision frame'})
    if compare_original:
        if not resume:
            raise ValueError('--compare-original requires a resumed VSAS run')
        return compare_original_fusion(primary, model, selector, config, output, batch_size)
    caches = []
    if stage == 'selector':
        for _, d, _ in datasets['train']:
            key = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
            caches.append(SubsetTargetCache(output/'labels'/key, contract['frozen_sha256'],
                                           d['replay_sha256'], batch_size))
    for epoch in range(start, epochs):
        selector.train(stage == 'selector')
        training_rows, details = [], []
        for number, (data, _, _) in enumerate(datasets['train']):
            if stage == 'adapter':
                rows, _, _ = _run(data, model, selector, config, 'all', optimiser=optimiser,
                                  chunk_size=chunk_size, batch_size=batch_size)
                detail = {'optimizer_updates': math.ceil(len(rows)/chunk_size)}
            else:
                ratio = min(epoch/exploration_decay_epochs, 1.)
                exploration = exploration_start+(exploration_end-exploration_start)*ratio
                detail = fit_epoch(data, model, selector, config, caches[number], optimiser, epoch,
                    tau_m=tau_mm/1000, label_stride=label_stride, chunk_size=chunk_size, exploration=exploration)
                selector.eval()
                with torch.no_grad():
                    rows, _, _ = _run(data, model, selector, config, 'learned', batch_size=batch_size)
                selector.train()
            training_rows.extend(rows); details.append(detail)
        row = {'epoch': epoch+1, 'mpjpe_mm': float(np.mean([r['mpjpe_mm'] for r in training_rows])),
               'mean_requests': float(np.mean([len(r['selected']) for r in training_rows]))}
        for key in details[0]:
            values = [d[key] for d in details if d[key] is not None]
            row[key] = sum(values) if key in ('optimizer_updates','ranking_frames','label_cache_hits','label_cache_misses') else (float(np.mean(values)) if values else None)
        validation = None
        if datasets['validation'] and ((epoch+1) % validation_every == 0 or epoch == start or epoch+1 == epochs):
            if stage == 'selector':
                validation, result = _evaluate_many(datasets['validation'], model, selector, config, batch_size)
            else:
                with torch.no_grad():
                    result = [_run(d, model, selector, config, 'all', batch_size=batch_size)[0]
                              for d, _, _ in datasets['validation']]
                validation = float(np.mean([r['mpjpe_mm'] for rows in result for r in rows]))
            row['validation_mpjpe_mm'] = validation
        history.append(row)
        improved = validation is not None and (best is None or validation < best)
        if improved:
            best = validation
        _save(saved, selector, model, optimiser, epoch+1, history, best)
        if improved:
            shutil.copy2(saved, output/'best.pt')
            atomic_json(output/'best_validation.json', {'epoch': epoch+1, 'mpjpe_mm': best})
        atomic_json(output/'learning_curve.json', history)
        if (epoch+1) % save_every == 0 or epoch+1 == epochs:
            milestone = output/f'epoch_{epoch+1:04}'
            milestone.mkdir(exist_ok=True)
            shutil.copy2(saved, milestone/'checkpoint.pt')
            atomic_json(milestone/'experiment.json', contract)
            if stage == 'selector':
                atomic_json(milestone/'metrics.json', evaluate_policies(primary, model, selector,
                    config, batch_size=batch_size))
        print(row, flush=True)
    chosen = output/'best.pt' if datasets['validation'] else saved
    if chosen != saved:
        chosen_state = torch.load(chosen, map_location=device, weights_only=True)
        selector.load_state_dict(chosen_state['selector'], strict=True)
        model.adapter.load_state_dict(chosen_state['adapter'], strict=True)
    atomic_json(output/'evaluated_checkpoint.json', {'path': str(chosen),
        'selection': 'lowest validation MPJPE' if datasets['validation'] else 'last epoch; no held-out validation'})
    if stage == 'adapter':
        return history[-1]
    selector.eval()
    with torch.no_grad():
        learned, predictions, states = _run(primary, model, selector, config, 'learned', batch_size=batch_size)
        local, _, _ = _run(primary, model, selector, config, 'local', batch_size=batch_size)
        all_views, _, _ = _run(primary, model, selector, config, 'all', batch_size=batch_size)
        random_rows, _, _ = _run(primary, model, selector, config, 'random',
            match_rows=learned, batch_size=batch_size)
    frames, ids, _, fixed, requester, _, truth, _ = primary
    atomic_json(output/'frame_trace.json', learned)
    atomic_npz(output/'predictions.npz', raw_frame_ids=np.asarray(ids[1:]),
        predicted=predictions, reference=truth[1:], joint_states=states)
    images = image_paths(Path(descriptor['sequence']), (requester, *frames[0].candidates), ids) if render else {}
    warmup = {'frame': ids[0], 'selected': list(frames[0].candidates), 'mpjpe_mm': None,
              'triangulated_joints': None}
    export_outputs(output, history, learned, local, all_views, warmup, frames[0].candidates, requester,
        predictions, images, omitted_frames=0, random_matched=random_rows,
        joints_for=raw_joint_overlay(Path(descriptor['sequence']), images, ids, frames, requester, fixed) if images else None,
        reference=truth[1:])
    for split in ('validation', 'test'):
        if datasets[split]:
            results = []
            for data, d, _ in datasets[split]:
                results.append({'sequence': d['sequence'], **evaluate_policies(data, model, selector,
                                config, batch_size=batch_size)})
            atomic_json(output/f'{split}_metrics.json', results)
    return json.loads((output/'metrics.json').read_text(encoding='utf-8'))


@torch.no_grad()
def compare_original_fusion(data, model, selector, config, output, batch_size=16):
    """Both branches use identical past-only tracking windows and acquired views."""
    frames, ids, _, _, requester, sparse, truth, rotations = data
    _, triangulated, _ = _run(data, model, selector, config, 'all', batch_size=batch_size)
    original = []
    floor = float(truth[0, [10,11], 2].min())
    for index in range(1, len(frames)):
        grid = np.maximum(np.arange(index-model.window+1, index+1), 0)
        chunk = [frames[int(i)] for i in grid]
        streams = [[f.observation for f in chunk]]
        streams.extend([f.packets[s] for f in chunk] for s in frames[0].candidates)
        prediction = model.reconstruct_original(sparse[np.maximum(grid-1, 0)], truth[grid,15],
            rotations[grid], streams, floor)
        original.append(prediction[-1].cpu().numpy())
    result = {'scope': 'Same observations; DINOv2 replacement; not official paper evaluation',
        'reconstruction_protocol': PROTOCOL, 'frames': len(original),
        'view_ids': [requester, *frames[0].candidates], 'unit': 'MPJPE mm',
        'methods': {name: float(np.linalg.norm(np.asarray(value)-truth[1:],axis=-1).mean()*1000)
                    for name, value in [('EgoExoMoCap original fusion (DINOv2)', original),
                                        ('Triangulation + single Exo token', triangulated)]}}
    atomic_json(output/'fusion_comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'sequence', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--repo', default='external/EgoExoMoCap')
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--stage', choices=('adapter','selector'), default='selector')
    parser.add_argument('--adapter-from')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--max-windows', type=int)
    parser.add_argument('--scorer', choices=('vsas',), default='vsas')
    parser.add_argument('--sources', nargs='+')
    parser.add_argument('--evaluate-from')
    parser.add_argument('--save-every', type=int, default=25)
    parser.add_argument('--label-stride', type=int, default=8)
    parser.add_argument('--tau-mm', type=float, default=10.)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--radius', type=float, default=5.)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--split-config')
    parser.add_argument('--validation-every', type=int, default=5)
    parser.add_argument('--exploration-start', type=float, default=.3)
    parser.add_argument('--exploration-end', type=float, default=.05)
    parser.add_argument('--exploration-decay-epochs', type=int, default=50)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--compare-original', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='Read inputs and run a tiny backend probe; write no run files')
    parser.add_argument('--no-video', action='store_false', dest='render')
    train(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
