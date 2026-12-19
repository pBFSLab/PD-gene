# -*- coding: utf-8 -*-
# @Author  : yilinyin
# @Time    : 2026/12/17
# @Func    : stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import *

if __name__ == '__main__':
    MAPS_DIR = ROOT / 'resources' / 'maps'
    SPINS_NPY = OUT / 'full_250_spins.npy'
    MASKS = {'Primary': '/path/to/primary_cortex_mask.npy',
             'Association': '/path/to/association_cortex_mask.npy',
             'PDRP': '/path/to/mask_final.npy'}
    GENE_NAMES = '/path/to/gene_names.txt'   # AHBA: https://human.brain-map.org; preprocess with https://github.com/BMHLab/AHBAprocessing
    DIST_CSV = '/path/to/distROI_testSym.csv'
    PLS_DIR = '/path/to/pls'                  # PLS: https://doi.org/10.1038/s41467-021-21943-5
    save_dir = OUT
    # 1. mask null test
    NULL_METHOD = 'spin'      # 'spin' or 'brainsmash'
    if NULL_METHOD == 'spin' and not SPINS_NPY.exists():
        spins = null_maps('spin', sphere='/path/to/fsaverage6/surf/lh.sphere',
                          annot='/path/to/lh.Schaefer2018_500Parcels_7Networks_order.annot')
        np.save(SPINS_NPY, spins)
    spins = np.load(SPINS_NPY).astype(int) if NULL_METHOD == 'spin' else None

    stats_data = []
    for mask_name, mask_file in MASKS.items():
        mask = np.load(mask_file).astype(bool)
        for mod in ('FC', 'CT', 'SA'):
            y = pd.read_csv(f'{MAPS_DIR}/PD_{mod}_250.txt', header=None).iloc[:, 0].to_numpy(float)
            nulls = spins if NULL_METHOD == 'spin' else null_maps('brainsmash', values=y, dist=DIST_CSV)
            res = mask_mean_test(y, mask, nulls)
            stats_data.append([mask_name, mod, int(mask.sum()),
                               f"{res['observed']:.4f}", f"{res['null_mean']:.4f}", f"{res['Pspin']:.4f}"])
            ax = null_panel(res['null'], res['observed'], res['null_mean'], f'{mod} vs {mask_name}', COLORS[mod])
            ax.figure.savefig(f'{save_dir}/{mask_name}_{mod}_null.png', dpi=600, bbox_inches='tight')
            plt.close(ax.figure)
    stats_info = pd.DataFrame(data=stats_data,
                              columns=['mask', 'modality', 'n_parcels', 'observed', 'null_mean', 'Pspin'])
    stats_info.to_csv(f'{save_dir}/mask_spin_statistics.csv', index=False)
    print(stats_info)
    # 2. PLS1+ / PLS1- gene lists (FDR < 0.05)
    genes = pd.read_csv(GENE_NAMES, header=None)[0].tolist()
    rows, loadings = [], {}
    for mod in ('FC', 'CT', 'SA'):
        br = pd.read_csv(f'{PLS_DIR}/{mod}_bootstrap_ratio.csv.gz')
        br = br.set_index('gene')['bootstrap_ratio'].reindex(genes)
        loadings[mod] = br
        q = pd.Series(bh(2 * stats.norm.sf(np.abs(br.to_numpy()))), index=genes)
        for name, series in (('positive', br[(q < 0.05) & (br > 0)].sort_values(ascending=False)),
                             ('negative', br[(q < 0.05) & (br < 0)].sort_values())):
            rows.append(pd.DataFrame({'modality': mod, 'direction': name,
                                      'gene': series.index, 'loading': series.to_numpy()}))
    gene_lists = pd.concat(rows, ignore_index=True)
    gene_lists.to_csv(f'{save_dir}/gene_lists.csv', index=False)
    pd.DataFrame(loadings).to_csv(f'{save_dir}/pls1_loadings.csv')
    counts = gene_lists.groupby(['modality', 'direction']).size().reset_index(name='n')
    bar_plot(counts, 'modality', 'n', 0, counts['n'].max() * 1.2, (2, 2), 500, save_dir, 'gene_lists')
    print(counts)
    # 3. pairwise Wilcoxon on |PLS1 loading|
    loadings = pd.read_csv(f'{save_dir}/pls1_loadings.csv', index_col=0)
    stats_data = []
    for pair in (('FC', 'CT'), ('FC', 'SA'), ('CT', 'SA')):
        x, y = (loadings[pair[0]].abs().to_numpy(), loadings[pair[1]].abs().to_numpy())
        t, p = stats.wilcoxon(x, y)
        stats_data.append([f'{pair[0]} vs {pair[1]}',
                           f'{np.median(x):.3g}', f'{np.median(y):.3g}',
                           f'{np.median(x - y):.2g}', f'{t:.0f}', f'{p:.3g}'])
    stats_info = pd.DataFrame(data=stats_data,
                              columns=['comparison', 'median_x', 'median_y',
                                       'median_difference', 'V', 'P'])
    stats_info['FDR'] = FDR_correction(stats_info['P'].astype(float))
    stats_info.to_csv(f'{save_dir}/loadings_paired_wilcoxon.csv', index=False)
    print(stats_info)
    # 4. permutation test for the PD pathway (hsa05012)
    from urllib.request import urlopen

    pathway_file = OUT / 'hsa05012_symbols.txt'
    if not pathway_file.exists():
        link = urlopen('https://rest.kegg.jp/link/hsa/hsa05012').read().decode().splitlines()
        kegg = urlopen('https://rest.kegg.jp/list/hsa').read().decode().splitlines()
        id2sym = {}
        for line in kegg:
            fields = line.split('\t')
            if len(fields) >= 4:
                id2sym[fields[0].split(':')[-1]] = fields[3].split(';')[0].split(',')[0].strip()
        entrez = [l.split('\t')[1].split(':')[-1] for l in link if '\t' in l]
        pathway_file.write_text('\n'.join(id2sym[e] for e in entrez if e in id2sym))
    pathway = pathway_file.read_text().splitlines()

    stats_data = []
    for mod in ('FC', 'CT', 'SA'):
        for direction in ('positive', 'negative'):
            genes_list = gene_lists[(gene_lists.modality == mod) &
                                    (gene_lists.direction == direction)].gene.tolist()
            res = permutation_enrichment(genes_list, genes, pathway)
            stats_data.append([mod, direction, res['list_size'], res['pathway_size'],
                               res['overlap'], f"{res['expected']:.1f}", f"{res['fold']:.2f}",
                               f"{res['P_perm']:.4f}", f"{res['chi2']:.2f}",
                               f"{res['p']:.4g}", f"{res['cramers_v']:.3f}"])
    stats_info = pd.DataFrame(data=stats_data,
                              columns=['modality', 'direction', 'list_size', 'pathway_size',
                                       'overlap', 'expected', 'fold', 'P_perm', 'chi2', 'P', 'cramers_v'])
    stats_info.to_csv(f'{save_dir}/enrichment_permutation.csv', index=False)
    print(stats_info)
