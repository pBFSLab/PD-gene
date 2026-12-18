"""Shared helpers: paths, statistics, plotting, IO and spatial null models."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import seaborn as sns
import nibabel as nib
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
from scipy.io import savemat, loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

COLORS = {'FC': '#712274', 'CT': '#375637', 'SA': '#bb8632'}

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42,
                     'savefig.dpi': 180})


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def calculate_corr_pearson(vec1, vec2):
    r, p = stats.pearsonr(vec1, vec2)
    return r, p


def calculate_corr_spearman(vec1, vec2):
    r, p = stats.spearmanr(vec1, vec2)
    return r, p


def _residualize(v, covars):
    X = np.column_stack([np.ones(len(v))] + [np.asarray(c, float) for c in covars])
    beta, *_ = np.linalg.lstsq(X, np.asarray(v, float), rcond=None)
    return np.asarray(v, float) - X @ beta


def calculate_partial_corr_pearson(vec1, vec2, vec_covar):
    """Partial Pearson correlation controlling for one or more covariates."""
    covars = vec_covar if isinstance(vec_covar, (list, tuple)) else [vec_covar]
    r, p = stats.pearsonr(_residualize(vec1, covars), _residualize(vec2, covars))
    return r, p


def calculate_partial_corr_spearman(vec1, vec2, vec_covar):
    """Partial Spearman correlation controlling for one or more covariates."""
    covars = vec_covar if isinstance(vec_covar, (list, tuple)) else [vec_covar]
    r, p = stats.spearmanr(_residualize(vec1, covars), _residualize(vec2, covars))
    return r, p


def calculate_ttest_indipendent(vec1, vec2):
    t, p = stats.ttest_ind(vec1, vec2)
    return t, p


def calculate_ttest_paired(vec1, vec2):
    t, p = stats.ttest_rel(vec1, vec2)
    return t, p


def calculate_ranksums_twotial(vec1, vec2):
    t, p = stats.ranksums(vec1, vec2)
    return t, p


def FDR_correction(p_list):
    return bh(np.asarray(p_list, float))


def bh(p):
    """Benjamini-Hochberg adjusted P values."""
    p = np.asarray(p)
    order = np.argsort(p)
    q = np.empty_like(p, dtype=float)
    q[order] = np.minimum(1, np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    return q


def sig3(v):
    """Round to three significant digits."""
    return float(f'{float(v):.3g}')


# ---------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------
def bar_plot(data, x, y, y_min, y_max, figsize, MultipleLocator_y, save_path,
             png_name, order_list=None):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, edgecolor='black', errorbar='se',
                order=order_list, color='#9e9ac8')
    TK = plt.gca()
    TK.spines['bottom'].set_linewidth(1.5)
    TK.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    TK.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=10)
    plt.xticks(fontsize=10, rotation=-90)
    plt.tick_params(bottom=False, width=1.5, length=3)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    plt.savefig(Path(save_path) / f'bar_{png_name}.png', bbox_inches='tight', dpi=200)
    plt.close()


def _savefig(save_path, name, dpi=200):
    plt.savefig(Path(save_path) / name, bbox_inches='tight', dpi=dpi)
    plt.close()


def regress_plot(xx, yy, x_min, x_max, y_min, y_max, MultipleLocator_x, MultipleLocator_y,
                 work_dir, png_name):
    plt.figure(figsize=(5, 5))
    sns.regplot(x=xx, y=yy, color='black', fit_reg=True, ci=95)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(2.5)
    ax.spines['left'].set_linewidth(2.5)
    plt.ylim(y_min, y_max)
    plt.xlim(x_min, x_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    ax.xaxis.set_major_locator(MultipleLocator(MultipleLocator_x))
    plt.yticks(fontsize=22)
    plt.xticks(fontsize=22)
    plt.tick_params(width=2.5, length=8, labelsize=22)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(work_dir, f'scatter_{png_name}.png')


def regress_plot_color(xx, yy, x_min, x_max, y_min, y_max, MultipleLocator_x, MultipleLocator_y,
                       work_dir, png_name):
    plt.figure(figsize=(5, 5))
    sns.regplot(x=xx, y=yy, color='black', fit_reg=True, ci=95, scatter=False)
    sns.scatterplot(x=xx, y=yy, hue=yy)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(2.5)
    ax.spines['left'].set_linewidth(2.5)
    plt.ylim(y_min, y_max)
    plt.xlim(x_min, x_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    ax.xaxis.set_major_locator(MultipleLocator(MultipleLocator_x))
    plt.yticks(fontsize=22)
    plt.xticks(fontsize=22)
    plt.tick_params(width=2.5, length=8, labelsize=22)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(work_dir, f'scatter_{png_name}.png')


def regress_plot_color_custom(xx, yy, x_min, x_max, y_min, y_max, MultipleLocator_x,
                              MultipleLocator_y, work_dir, png_name):
    plt.figure(figsize=(5, 5))
    sns.regplot(x=xx, y=yy, color='black', fit_reg=True, ci=95, scatter=False)
    sns.scatterplot(x=list(xx)[:10], y=list(yy)[:10], color='orange')
    sns.scatterplot(x=list(xx)[10:], y=list(yy)[10:], color='green')
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(2.5)
    ax.spines['left'].set_linewidth(2.5)
    plt.ylim(y_min, y_max)
    plt.xlim(x_min, x_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    ax.xaxis.set_major_locator(MultipleLocator(MultipleLocator_x))
    plt.yticks(fontsize=22)
    plt.xticks(fontsize=22)
    plt.tick_params(width=2.5, length=8, labelsize=22)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(work_dir, f'scatter_{png_name}.png')


def volin_plot(data, x, y, y_min, y_max, figsize, MultipleLocator_y, save_path, png_name):
    plt.figure(figsize=figsize)
    sns.stripplot(x=x, y=y, data=data, jitter=True, color='black', size=3)
    sns.violinplot(x=x, y=y, data=data)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=8)
    plt.xticks(fontsize=8, rotation=-60)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=8)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'volin_{png_name}.png')


def volin_plot_hue(data, x, y, hue, y_min, y_max, figsize, MultipleLocator_y, save_path,
                   png_name):
    plt.figure(figsize=figsize)
    sns.boxplot(x=x, y=y, data=data, hue=hue)
    sns.stripplot(x=x, y=y, data=data, jitter=True, color='black', size=3)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=8)
    plt.xticks(fontsize=8, rotation=-60)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=8)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'volin_{png_name}.png')


def box_plot(data, x, y, y_min, y_max, figsize, MultipleLocator_y, save_path, png_name):
    plt.figure(figsize=figsize)
    sns.boxplot(data=data, x=x, y=y)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=10)
    plt.xticks(fontsize=10, rotation=-60)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=10)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'strip_{png_name}.png')


def bar_strip_plot(data, df, x, y, y_min, y_max, figsize, MultipleLocator_y, save_path,
                   png_name):
    plt.figure(figsize=figsize)
    ax = sns.barplot(data=data, x=x, y=y, edgecolor='black', errorbar='se', alpha=0.9)
    sns.stripplot(data=data, x=x, y=y, edgecolor='black', color='grey', jitter=False)
    for idx in df.index:
        ax.plot([0, 1], df.loc[idx, ['OFF', 'ON']], color='black', linewidth=0.5,
                linestyle='--', zorder=-1)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_strip_plot_debug(data, df, x, y, y_min, y_max, figsize, MultipleLocator_y, save_path,
                         png_name):
    plt.figure(figsize=figsize)
    ax = sns.barplot(data=data, x=x, y=y, edgecolor='black', errorbar='se', alpha=0.9)
    sns.stripplot(data=data, x=x, y=y, edgecolor='black', color='grey', jitter=False)
    for idx in df.index:
        ax.plot([0, 1], df.loc[idx, ['Pre', 'Post']], color='black', linewidth=0.5,
                linestyle='--', zorder=-1)
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_plot_horizontal(data, x, y, x_min, x_max, figsize, MultipleLocator_x, save_path,
                        png_name):
    data = data.sort_values(by=x, ascending=False)
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, edgecolor='black', errorbar='se')
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.xlim(x_min, x_max)
    ax.xaxis.set_major_locator(MultipleLocator(MultipleLocator_x))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12)
    plt.tick_params(bottom=True, left=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_plot_group(data, x, y, hue, y_min, y_max, figsize, MultipleLocator_y, save_path,
                   png_name):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, hue=hue, edgecolor='black', errorbar='se')
    plt.legend(loc='upper right', frameon=False, fontsize=8)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12, rotation=-30)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def _stars(p):
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    if p < 0.1:
        return '+'
    return None


def bar_plot_group_with_stats(data, x, y, hue, y_min, y_max, figsize, MultipleLocator_y,
                              save_path, png_name):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, hue=hue, edgecolor='black', errorbar='se')
    groups = data[hue].unique()
    for i, roi in enumerate(data[x].unique()):
        g1 = data[(data[hue] == groups[0]) & (data[x] == roi)][y].values
        g2 = data[(data[hue] == groups[1]) & (data[x] == roi)][y].values
        t_stat, p_value = calculate_ttest_indipendent(g1, g2)
        print(f'{png_name},roi: {roi}, t:{t_stat}, p:{p_value}')
        star = _stars(p_value)
        if star:
            plt.text(i, max(g1.mean(), g2.mean()), star, ha='center', va='bottom', color='#FF0000')
    plt.legend(loc='upper right', frameon=False, fontsize=8)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12, rotation=-90)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_plot_group_with_stats_MannWhitneyU(data, x, y, hue, y_min, y_max, figsize,
                                           MultipleLocator_y, save_path, png_name):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, hue=hue, edgecolor='black', errorbar='se')
    groups = data[hue].unique()
    for i, roi in enumerate(data[x].unique()):
        g1 = data[(data[hue] == groups[0]) & (data[x] == roi)][y].values
        g2 = data[(data[hue] == groups[1]) & (data[x] == roi)][y].values
        p_value = stats.mannwhitneyu(g1, g2).pvalue
        star = _stars(p_value)
        if star:
            plt.text(i, max(g1.mean(), g2.mean()), star, ha='center', va='bottom', color='#FF0000')
    plt.legend(loc='upper right', frameon=False, fontsize=8)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12, rotation=-90)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_plot_group_with_order(data, x, y, hue, y_min, y_max, figsize, MultipleLocator_y,
                              save_path, png_name, x_order=None, hue_order=None):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, order=x_order, hue=hue, hue_order=hue_order,
                edgecolor='black', errorbar='se')
    plt.legend(loc='upper right', frameon=False, fontsize=8)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12, rotation=-30)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_plot_group_with_order_with_stats(data, x, y, hue, y_min, y_max, figsize,
                                         MultipleLocator_y, save_path, png_name, x_order=None,
                                         hue_order=None):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, order=x_order, hue=hue, hue_order=hue_order,
                edgecolor='black', errorbar='se')
    groups = data[hue].unique()
    rois = x_order if x_order is not None else list(data[x].unique())
    for i, roi in enumerate(rois):
        g1 = data[(data[hue] == groups[0]) & (data[x] == roi)][y].values
        g2 = data[(data[hue] == groups[1]) & (data[x] == roi)][y].values
        t_stat, p_value = calculate_ttest_indipendent(g1, g2)
        star = _stars(p_value)
        if star:
            plt.text(i, max(g1.mean(), g2.mean()), star, ha='center', va='bottom', color='#FF0000')
    plt.legend(loc='upper right', frameon=False, fontsize=8)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12, rotation=-30)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def bar_plot_group_with_order_with_stats_MannWhitneyU(data, x, y, hue, y_min, y_max, figsize,
                                                      MultipleLocator_y, save_path, png_name,
                                                      x_order=None, hue_order=None):
    plt.figure(figsize=figsize)
    sns.barplot(data=data, x=x, y=y, order=x_order, hue=hue, hue_order=hue_order,
                edgecolor='black', errorbar='se')
    groups = data[hue].unique()
    rois = x_order if x_order is not None else list(data[x].unique())
    for i, roi in enumerate(rois):
        g1 = data[(data[hue] == groups[0]) & (data[x] == roi)][y].values
        g2 = data[(data[hue] == groups[1]) & (data[x] == roi)][y].values
        p_value = stats.mannwhitneyu(g1, g2).pvalue
        star = _stars(p_value)
        if star:
            plt.text(i, max(g1.mean(), g2.mean()), star, ha='center', va='bottom', color='#FF0000')
    plt.legend(loc='upper right', frameon=False, fontsize=8)
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(1.5)
    ax.spines['left'].set_linewidth(1.5)
    plt.rc('font', family='Arial')
    plt.ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(MultipleLocator_y))
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12, rotation=-30)
    plt.tick_params(bottom=False, width=1.5, length=3, labelsize=12)
    plt.xlabel(' ')
    plt.ylabel(' ')
    sns.despine()
    plt.tight_layout()
    _savefig(save_path, f'bar_{png_name}.png')


def corr_heatmap(data, min_val, max_val, corr_method, alpha=0.05):
    corr = data.corr(method=corr_method)
    sns.heatmap(corr, vmin=min_val, vmax=max_val, cmap='coolwarm', annot=True)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if i == j:
                continue
            if corr_method == 'pearson':
                _, p_val = calculate_corr_pearson(data.iloc[:, i], data.iloc[:, j])
            else:
                _, p_val = calculate_corr_spearman(data.iloc[:, i], data.iloc[:, j])
            plt.text(j + 0.5, i + 0.3, "*" if p_val < alpha else "ns",
                     ha='center', va='center', fontsize=10)
    return corr


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def corr_heatma_v2(data, min_val, max_val, corr_method, alpha=0.05):
    corr = data.corr(method=corr_method)
    sns.heatmap(corr, vmin=min_val, vmax=max_val, cmap='coolwarm', annot=True)
    for i in range(len(corr)):
        for j in range(len(corr)):
            if i == j:
                continue
            if corr_method == 'pearson':
                _, p_val = calculate_corr_pearson(data.iloc[:, i], data.iloc[:, j])
            else:
                _, p_val = calculate_corr_spearman(data.iloc[:, i], data.iloc[:, j])
            plt.text(j + 0.5, i + 0.3, '*' if p_val < alpha else 'ns',
                     ha='center', va='center', fontsize=10)
    return corr


def calculate_partial_corr_custom(vec1, vec2, vec_covar, method='pearson'):
    covars = vec_covar if isinstance(vec_covar, (list, tuple)) else [vec_covar]
    r1 = _residualize(vec1, covars)
    r2 = _residualize(vec2, covars)
    if method == 'spearman':
        r, p = calculate_corr_spearman(r1, r2)
    else:
        r, p = calculate_corr_pearson(r1, r2)
    print('custom correlation', r, p)
    return r, p, r1, r2


def read_txt(txt_file):
    with open(txt_file, "r", encoding='utf-8') as f:
        return f.read()


def read_txt_line(txt_file):
    with open(txt_file, "r", encoding='utf-8') as f:
        return [line.strip('\n') for line in f.readlines()]


def load_surface_roi(roi_file):
    return nib.freesurfer.read_morph_data(roi_file) == 1


def save_array_to_mat(arr, name, file_path):
    savemat(file_path, {name: arr})


def load_mat_to_array(file_path, variable_name):
    return loadmat(file_path)[variable_name]


def save_array_to_mat_v2(arr1, name1, arr2, name2, file_path):
    savemat(file_path, {name1: arr1, name2: arr2})


def load_mat_to_array_v2(file_path, variable_name1, variable_name2):
    mat_data = loadmat(file_path)
    return mat_data[variable_name1], mat_data[variable_name2]


# ---------------------------------------------------------------------------
# spatial null models
# ---------------------------------------------------------------------------
def null_panel(null, observed, null_mean, xlabel, color, bins=40):
    """Histogram of a null distribution with the observed value marked."""
    fig = plt.figure(figsize=(1.6, .8))
    ax = fig.add_axes([.18, .32, .78, .56])
    ax.hist(null, bins=bins, color='#cfcfcf', edgecolor='#8a8a8a', linewidth=.3)
    ax.axvline(null_mean, color='#555555', ls='--', lw=.8)
    ax.axvline(observed, color=color, lw=1.0)
    ax.set_xlabel(xlabel, fontsize=6)
    ax.set_yticks([])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return ax


def mask_mean_test(values, mask, null):
    """Mean of a parcel map inside a mask, tested against spin indices or surrogate maps."""
    v = np.asarray(values, float); m = np.asarray(mask, bool)
    observed = float(v[m].mean())
    null = np.asarray(null)
    if np.issubdtype(null.dtype, np.integer):
        null_values = v[null[m, :]].mean(0)
    else:
        null_values = null[:, m].mean(1)
    p = (np.sum(null_values >= observed) + 1) / (len(null_values) + 1)
    return {'observed': observed, 'null': null_values,
            'null_mean': float(null_values.mean()), 'Pspin': float(p)}


def spin_matrix(sphere, annot, n_rotate=10000, seed=1234):
    """Spin index for the left-hemisphere parcels (n_parcels x n_rotate).

    sphere : fsaverage6 left sphere surface (FreeSurfer)
    annot  : Schaefer 2018 500-parcel 7-network annotation on fsaverage6
    """
    verts, _ = nib.freesurfer.read_geometry(sphere)
    labels, _, _ = nib.freesurfer.read_annot(annot)
    ids = np.unique(labels)
    ids = ids[ids != 0]
    coords = np.array([verts[labels == i].mean(0) for i in ids])
    coords = coords / np.linalg.norm(coords, axis=1, keepdims=True)

    np.random.seed(seed)
    spins = np.zeros((len(ids), n_rotate), dtype=int)
    for i in range(n_rotate):
        rot = Rotation.random(random_state=seed + i).as_matrix()
        _, col = linear_sum_assignment(cdist(coords @ rot.T, coords))
        spins[:, i] = col
    return spins


def surrogate_maps(values, dist, n=10000):
    """BrainSMASH surrogate maps of one cortical map (n_surrogates x n_parcels)."""
    if isinstance(dist, (str, Path)):
        dist = pd.read_csv(dist).iloc[:, 1:].to_numpy(float)
    dist = np.asarray(dist, float)
    dist = dist[:len(values), :len(values)]
    from brainsmash.mapgen.base import Base
    return Base(np.asarray(values, float), dist)(n=n)


def null_maps(method='spin', **kwargs):
    """Spatial null maps; method is 'spin' (rotation index) or 'brainsmash' (surrogate maps)."""
    if method == 'spin':
        return spin_matrix(**kwargs)
    if method == 'brainsmash':
        return surrogate_maps(**kwargs)
    raise ValueError("method must be 'spin' or 'brainsmash'")

def chisq_2x2(a, b, c, d):
    """Chi-square test on a 2x2 table (counts a b / c d) with Cramer's V."""
    tab = np.array([[a, b], [c, d]], float)
    chi2, p, _, _ = stats.chi2_contingency(tab, correction=False)
    n = tab.sum()
    return {'chi2': chi2, 'p': p, 'cramers_v': float(np.sqrt(chi2 / n))}


def permutation_enrichment(hits, universe, pathway, n_perm=10000, seed=42):
    """Gene-resampling permutation test for pathway enrichment of a gene list."""
    rng = np.random.default_rng(seed)
    u = np.asarray(universe, dtype=object)
    hit = np.isin(u, np.asarray(hits, dtype=object))
    path = np.isin(u, np.asarray(pathway, dtype=object))
    n, m, N = int(hit.sum()), int(path.sum()), len(u)
    k = int((hit & path).sum())
    expected = n * m / N if N else np.nan
    null = np.array([path[rng.choice(N, n, replace=False)].sum() for _ in range(n_perm)])
    p = (np.sum(null >= k) + 1) / (n_perm + 1)
    tab = chisq_2x2(k, n - k, m - k, N - m - n + k)
    return {'list_size': n, 'pathway_size': m, 'overlap': k, 'expected': expected,
            'fold': k / expected if expected else np.nan, 'P_perm': p,
            'z': (k - null.mean()) / null.std(), **tab}

