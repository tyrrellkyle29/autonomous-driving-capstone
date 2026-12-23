"""Create a public-facing aggregate model performance figure from saved evidence."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / 'reports'
    frozen = json.loads((reports / 'stage-05-final-selection.json').read_text())
    test = json.loads((reports / 'stage-06-test-results.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), layout='constrained')
    ax = axes[0]
    epochs = frozen['training_history']
    ax.plot([r['epoch'] for r in epochs[:5]], [100*r['map_50_95'] for r in epochs[:5]], marker='o', color='#285f97', label='320×320')
    ax.plot([r['epoch'] for r in epochs[4:]], [100*r['map_50_95'] for r in epochs[4:]], marker='o', linestyle='--', color='#d47827', label='512×512 experiment')
    ax.scatter(5, 100*epochs[4]['map_50_95'], s=110, facecolors='none', edgecolors='#188b78', linewidth=2, zorder=4)
    ax.annotate('Selected epoch 5', (5, 100*epochs[4]['map_50_95']), xytext=(3.25, 13.8), arrowprops={'arrowstyle':'->','color':'#188b78'}, fontsize=9)
    ax.set_ylim(0, 16)
    ax.set_xticks(range(1, 8))
    ax.set_xlabel('Full-data training epoch')
    ax.set_ylabel('Validation mAP50–95 (%)')
    ax.set_title('Training and resolution experiment', loc='left', fontweight='bold')
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    ax = axes[1]
    names = ['Precision', 'Recall', 'F1']
    val = frozen['validation_operating_point']
    heldout = test['full_test_operating_point']
    v = [100*val[k] for k in ('precision','recall','f1')]
    t = [100*heldout[k] for k in ('precision','recall','f1')]
    bars1 = ax.bar([i-.19 for i in range(3)], v, .38, color='#285f97', label='Validation')
    bars2 = ax.bar([i+.19 for i in range(3)], t, .38, color='#188b78', label='Held-out test')
    ax.bar_label(bars1, fmt='%.1f', fontsize=9, padding=3)
    ax.bar_label(bars2, fmt='%.1f', fontsize=9, padding=3)
    ax.set_xticks(range(3), names)
    ax.set_ylim(0, 74)
    ax.set_ylabel('Percent')
    ax.set_title('Final checkpoint at score 0.35, IoU 0.50', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    target = reports / 'figures' / 'stage-08-model-performance.png'
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=170, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f'Portfolio chart saved: {target}')


if __name__ == '__main__':
    main()
