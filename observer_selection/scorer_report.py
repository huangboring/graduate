"""Summarize VSAS training/validation and frozen camera-transfer experiments."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(root):
    root = Path(root)
    run = root/'vsas' if (root/'vsas/experiment.json').exists() else root
    contract = json.loads((run/'experiment.json').read_text(encoding='utf-8'))
    history = json.loads((run/'learning_curve.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 3, figsize=(14,4), layout='constrained')
    epochs = [r['epoch'] for r in history]
    axes[0].plot(epochs, [r['mpjpe_mm'] for r in history], label='Training replay')
    validation = [r for r in history if r.get('validation_mpjpe_mm') is not None]
    if validation:
        axes[0].plot([r['epoch'] for r in validation], [r['validation_mpjpe_mm'] for r in validation], label='Validation')
    axes[1].plot(epochs, [r['mean_requests'] for r in history])
    axes[2].plot(epochs, [r.get('rank_loss') for r in history])
    for ax, title, ylabel in zip(axes, ['Reconstruction error','Selected external views','Pairwise ranking loss'],
                                 ['MPJPE (mm)','Views / frame','BCE']):
        ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle('VSAS | '+contract['scope'], fontsize=10)
    fig.savefig(root/'comparison.png', dpi=180)
    plt.close(fig)
    rows = []
    for path in sorted(run.glob('epoch_*/metrics.json')):
        for split, file in [('training_replay',path), ('camera_transfer',path.parent/'transfer34/camera_transfer.json')]:
            if file.exists():
                for method, values in json.loads(file.read_text(encoding='utf-8'))['methods'].items():
                    rows.append({'epoch':int(path.parent.name.split('_')[1]), 'split':split,
                                 'method':method, **values})
    if rows:
        with (root/'comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print(f'Wrote {root}/comparison.png', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    report(**vars(parser.parse_args()))
