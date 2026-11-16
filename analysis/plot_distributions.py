import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
DATA = os.path.join('data', 'benchmark', 'benchmark_scores.csv')
CUTS = {'tm_score': ([0.5, 0.7], 'TM-score'), 'target_rmsd_lrmsd': ([5, 10], 'Ligand RMSD (Å)'), 'irmsd': ([2, 4], 'Interface RMSD (Å)'), 'fnat': ([0.5, 0.8], 'f$_{nat}$'), 'dockq': ([0.23, 0.49, 0.8], 'DockQ')}
LOGAX = {'target_rmsd_lrmsd': (0.3, 260, (1, 2, 5, 10, 20, 50, 100)), 'irmsd': (0.2, 120, (0.5, 1, 2, 5, 10, 20, 50, 100))}
YLAB = '# of structures'
SINGLES = [('tm_score', 'TM_score'), ('target_rmsd_lrmsd', 'ligand_RMSD'), ('irmsd', 'interface_RMSD'), ('fnat', 'fnat'), ('dockq', 'DockQ')]

def _rules(ax, v, cuts, top):
    for c in cuts:
        ax.plot([c, c], [0, top], color='black', lw=1.0, ls=(0, (1.8, 2.2)), zorder=5)
    ax.plot([np.nanmedian(v)] * 2, [0, top], color='black', lw=1.6, zorder=6)

def panel(ax, D, metric, ylab=YLAB, nbins=40):
    cuts, xlab = CUTS[metric]
    v = D[metric].dropna()
    if metric in LOGAX:
        lo, hi, ticks = LOGAX[metric]
        edges = np.logspace(np.log10(lo), np.log10(hi), nbins)
        h, _ = np.histogram(v, bins=edges)
        ax.bar(edges[:-1], h, width=np.diff(edges), align='edge', color=CL['fill'], lw=0)
        ax.set_xscale('log')
        ax.set_xlim(lo, hi)
        ax.set_xticks(list(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    else:
        edges = np.linspace(0, 1, nbins + 1)
        h, _ = np.histogram(v, bins=edges)
        ax.bar(edges[:-1], h, width=edges[1] - edges[0], align='edge', color=CL['fill'], lw=0)
        ax.set_xlim(0, 1)
    top = h.max() * 1.08
    ax.set_ylim(0, top)
    _rules(ax, v, cuts, top)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))

def cumulative(ax, D):
    for col, lab, c, ls in [('tm_score', 'TM-score', CL['dark'], '-'), ('dockq', 'DockQ', CL['warm'], (0, (4, 2))), ('fnat', 'f$_{nat}$', CL['plum'], (0, (1.6, 1.6)))]:
        x = np.sort(D[col].dropna().values)
        ax.plot(x, 100 * (1 - np.arange(len(x)) / len(x)), color=c, lw=1.9, ls=ls, label=lab)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 101)
    ax.set_xlabel('Score threshold')
    ax.set_ylabel('% at or above')
    ax.legend(loc='upper right', handlelength=1.5, labelspacing=0.3, borderpad=0.15)

def build(axes, D):
    for ax, m in zip(axes[:5], CUTS):
        panel(ax, D, m)
    cumulative(axes[5], D)

def caption_numbers(D):
    out = [('n', f'{len(D)}'), ('n_uniprot', f'{D["uniprot"].nunique()}')]
    t = D['tm_score']
    out += [('tm_score.median', f'{t.median():.3f}'), ('tm_score.pct_ge_0.5', f'{100 * (t >= 0.5).mean():.1f}'), ('tm_score.pct_ge_0.7', f'{100 * (t >= 0.7).mean():.1f}')]
    for col, nm, cuts in [('target_rmsd_lrmsd', 'Ligand RMSD', (5, 10)), ('irmsd', 'Interface RMSD', (2, 4))]:
        v = D[col].dropna()
        out += [(f'{col}.median', f'{v.median():.2f}')] + [(f'{col}.pct_lt_{c}', f'{100 * (v < c).mean():.1f}') for c in cuts] + [(f'{col}.n', f'{len(v)}')]
    v = D['fnat'].dropna()
    out += [('fnat.median', f'{v.median():.3f}'), ('fnat.pct_ge_0.5', f'{100 * (v >= 0.5).mean():.1f}'), ('fnat.pct_ge_0.8', f'{100 * (v >= 0.8).mean():.1f}'), ('fnat.n', f'{len(v)}')]
    v = D['dockq'].dropna()
    out += [('dockq.median', f'{v.median():.3f}')] + [(f'dockq.pct_gt_{c}', f'{100 * (v > c).mean():.1f}') for c in (0.23, 0.49, 0.8)] + [('dockq.n', f'{len(v)}')]
    return out

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=DATA)
    p.add_argument('--out', default=os.path.join('reproduced', 'figures', 'benchmark_d0floor'))
    p.add_argument('--exclude', default='d0floor', choices=['d0floor', 'strict', 'none'])
    a = p.parse_args(argv)
    set_outdir(a.out)
    D = load(a.data, exclude=a.exclude)
    D = D[~D['excluded']].copy()
    fig, A = plt.subplots(3, 2, figsize=(7.2, 7.6))
    fig.subplots_adjust(wspace=0.3, hspace=0.48, top=0.97, left=0.1, right=0.985)
    axes = [A[0, 0], A[0, 1], A[1, 0], A[1, 1], A[2, 0], A[2, 1]]
    build(axes, D)
    for ax in (axes[1], axes[3]):
        ax.set_ylabel('')
    for i, ax in enumerate(axes):
        panel_label(ax, 'abcdef'[i], dx=-0.19 if i % 2 == 0 else -0.14, dy=1.12)
    save(fig, 'Dist_2col')
    fig, A = plt.subplots(2, 3, figsize=(9.4, 5.0))
    fig.subplots_adjust(wspace=0.3, hspace=0.46, top=0.96, left=0.07, right=0.985)
    axes = [A[0, 0], A[0, 1], A[0, 2], A[1, 0], A[1, 1], A[1, 2]]
    build(axes, D)
    for ax in (axes[1], axes[2], axes[4], axes[5]):
        ax.set_ylabel('')
    for i, ax in enumerate(axes):
        panel_label(ax, 'abcdef'[i], dx=-0.21 if i % 3 == 0 else -0.15, dy=1.14)
    save(fig, 'Dist_wide')
    for m, short in SINGLES:
        fig, ax = plt.subplots(figsize=(4.3, 3.0))
        panel(ax, D, m)
        save(fig, f'Dist_{short}')
    for k, v in caption_numbers(D):
        print('caption.%s.%s=%s' % (a.exclude, k, v))
    return 0
if __name__ == '__main__':
    sys.exit(main())
