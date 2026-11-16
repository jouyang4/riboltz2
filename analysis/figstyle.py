import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, FuncFormatter
from scipy import stats
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'xtick.labelsize': 8.6, 'ytick.labelsize': 8.6, 'legend.fontsize': 8.4, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlepad': 4, 'axes.labelpad': 2.5, 'lines.solid_capstyle': 'round', 'mathtext.default': 'regular'})
CL = dict(fill='#7BB8DE', dark='#115A6E', mid='#4E8F9F', pale='#C7DCE1', warm='#D98E29', plum='#7A3F63', rust='#A8521F', grey='#6E7781', lgrey='#C8CDD3', ink='#1A1D21')
OUTDIR = os.path.join('reproduced', 'figures')
EXCLUDE = ('d0floor', 'strict', 'none')

def set_outdir(path):
    global OUTDIR
    OUTDIR = path
    os.makedirs(OUTDIR, exist_ok=True)

def save(fig, name, formats=('pdf', 'png')):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(OUTDIR, f'{name}.{ext}'))
    plt.close(fig)
    print('wrote=%s' % os.path.join(OUTDIR, name))

def panel_label(ax, s, dx=-0.16, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10.5, fontweight='bold', va='top', ha='left', color=CL['ink'])

def load(path, exclude='d0floor'):
    f = pd.read_csv(path)
    f['d0floor'] = f['L_ref_target'] <= 30
    f['lowmap'] = f['template_mapping_warning'].astype(str).str.startswith('LOW_RECEPTOR')
    if exclude == 'none':
        f['excluded'] = False
    elif exclude == 'strict':
        f['excluded'] = f['d0floor'] | f['lowmap'] | f['dockq'].isna()
    else:
        f['excluded'] = f['d0floor']
    f['cov'] = f['L_ref_target'] / f['pred_target_len']
    f['burial'] = f['tmpl_bb'] / f['L_ref_target']
    f['l_ref'] = f['L_ref_target']
    f['target_rmsd'] = f['target_rmsd_lrmsd']
    f['protein_id'] = f['uniprot']
    f['struct_id'] = f['pdb']
    return f

def binned_mean(x, y, bins, nboot=2000, minn=8, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.digitize(x, bins) - 1
    out = []
    for i in range(len(bins) - 1):
        m = idx == i
        if m.sum() >= minn:
            yy = y[m]
            bs = rng.choice(yy, size=(nboot, len(yy)), replace=True).mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append((np.median(x[m]), yy.mean(), lo, hi, m.sum(), (yy >= 0.5).mean()))
    return np.array(out) if out else np.zeros((0, 6))

def fisher_ci(r, n):
    z = np.arctanh(r)
    s = 1 / np.sqrt(n - 3)
    return (np.tanh(z - 1.96 * s), np.tanh(z + 1.96 * s))
