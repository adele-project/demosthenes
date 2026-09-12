
import os
import glob
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.metrics import precision_recall_fscore_support
from openpyxl.utils import get_column_letter
from openpyxl.styles import Alignment

def process_single_run(file_path, candidates_df):
    """Carica ed elabora una singola run."""
    df_raw = pd.read_json(file_path, lines=True)
    
    meta_cols = ["doc_id", "src_id", "tgt_id", "link_type", "src_tag_type", 
                 "tgt_tag_type", "src_text", "tgt_text", "positional_gap"]
    df = df_raw.merge(candidates_df[meta_cols], on=["doc_id", "src_id", "tgt_id"], how="left")
    if 'error' in df.columns:
        df = df[df['error'].isna()].copy()
    
    if len(df) == 0:
        return None, None, None, None, None

    # Tre colonne identificative richieste
    run_id = os.path.basename(file_path)
    model_name = file_path.split('.jsonl')[0].split('_')[-1]
    variant = file_path.split('_')[1] + '_' + file_path.split('wchain_')[1].split('_promptv')[0]
    if 'prompt' in variant:
        variant = file_path.split('_')[1] + '_' + file_path.split('_shot')[0].split('_')[-1] + '_shot'

    # Self-merge per direzione
    rev_df = df[['doc_id', 'src_id', 'tgt_id', 'label', 'pred_label']].rename(
        columns={'src_id': 'tgt_id', 'tgt_id': 'src_id', 'label': 'rev_label', 'pred_label': 'rev_pred_label'}
    )
    df_merged = df.merge(rev_df, on=['doc_id', 'src_id', 'tgt_id'], how='left')
    df_merged['rev_label'] = df_merged['rev_label'].fillna(0).astype(int)
    df_merged['rev_pred_label'] = df_merged['rev_pred_label'].fillna(0).astype(int)

    # 1. Metriche Standard (Dirette)
    p_std, r_std, f1_std, _ = precision_recall_fscore_support(
        df_merged['label'], df_merged['pred_label'], average='binary', pos_label=1, zero_division=0
    )
    # Macro F1 (media semplice tra classe 0 e classe 1)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        df_merged['label'], df_merged['pred_label'], average='macro', zero_division=0
    )

    # 2. Metriche Bidirectional (Coppie uniche non orientate)
    df_merged['label_bidir'] = ((df_merged['label'] == 1) | (df_merged['rev_label'] == 1)).astype(int)
    df_merged['pred_label_bidir'] = ((df_merged['pred_label'] == 1) | (df_merged['rev_pred_label'] == 1)).astype(int)
    pairs = df_merged[df_merged['src_id'] < df_merged['tgt_id']]
    p_bidir, r_bidir, f1_bidir, _ = precision_recall_fscore_support(
        pairs['label_bidir'], pairs['pred_label_bidir'], average='binary', pos_label=1, zero_division=0
    )

    # 3. Chiusura Transitiva completa su SUP
    transitive_records = []
    for doc_id, doc_group in df_merged.groupby('doc_id'):
        sup_edges = doc_group[(doc_group['label'] == 1) & (doc_group['link_type'] == 'SUP')]
        G = nx.DiGraph()
        G.add_edges_from(zip(sup_edges['src_id'], sup_edges['tgt_id']))
        TC = nx.transitive_closure(G)
        for u, v in TC.edges():
            transitive_records.append((doc_id, u, v, 1))

    trans_df = pd.DataFrame(transitive_records, columns=['doc_id', 'src_id', 'tgt_id', 'is_sup_transitive']).drop_duplicates()
    df_merged = df_merged.merge(trans_df, on=['doc_id', 'src_id', 'tgt_id'], how='left')
    df_merged['is_sup_transitive'] = df_merged['is_sup_transitive'].fillna(0).astype(int)
    df_merged['label_trans_sup'] = ((df_merged['label'] == 1) | (df_merged['is_sup_transitive'] == 1)).astype(int)

    p_trans, r_trans, f1_trans, _ = precision_recall_fscore_support(
        df_merged['label_trans_sup'], df_merged['pred_label'], average='binary', pos_label=1, zero_division=0
    )

    # 4. FP e Shortest Paths (con fix per evitare NodeNotFound)
    tot_negatives = (df_merged['label'] == 0).sum()
    tot_fp = ((df_merged['label'] == 0) & (df_merged['pred_label'] == 1)).sum()
    fp_len_2 = 0
    fp_len_3plus = 0

    for doc_id, doc_group in df_merged.groupby('doc_id'):
        true_edges = doc_group[doc_group['label'] == 1]
        G = nx.DiGraph(zip(true_edges['src_id'], true_edges['tgt_id']))
        for _, row in doc_group[doc_group['label'] == 0].iterrows():
            if row['pred_label'] == 1:
                u, v = row['src_id'], row['tgt_id']
                if u in G and v in G and nx.has_path(G, u, v):
                    length = nx.shortest_path_length(G, u, v)
                    if length == 2:
                        fp_len_2 += 1
                    elif length >= 3:
                        fp_len_3plus += 1

    # 5. FN, Inversioni e Scorciatoie
    tot_positives = (df_merged['label'] == 1).sum()
    tot_fn = ((df_merged['label'] == 1) & (df_merged['pred_label'] == 0)).sum()
    fn_inverted = ((df_merged['label'] == 1) & (df_merged['pred_label'] == 0) & (df_merged['rev_pred_label'] == 1)).sum()

    fn_df = df_merged[(df_merged['label'] == 1) & (df_merged['pred_label'] == 0)]
    shortcut_count = 0
    for doc_id, group in fn_df.groupby('doc_id'):
        full_doc = df_merged[df_merged['doc_id'] == doc_id]
        pred_edges = set(zip(full_doc[full_doc['pred_label'] == 1]['src_id'], 
                             full_doc[full_doc['pred_label'] == 1]['tgt_id']))
        for _, row in group.iterrows():
            u, v = row['src_id'], row['tgt_id']
            successors_of_v = set(full_doc[(full_doc['label'] == 1) & (full_doc['src_id'] == v)]['tgt_id'])
            if any((u, w) in pred_edges for w in successors_of_v):
                shortcut_count += 1

    # Tassi di errore generali
    fp_rate_gen = (tot_fp / tot_negatives * 100) if tot_negatives > 0 else 0
    fn_rate_gen = (tot_fn / tot_positives * 100) if tot_positives > 0 else 0

    # FOGLIO 1: Model_Overview
    overview_row = {
        'model': model_name,
        'variant': variant,
        'total_samples': len(df_merged),
        'precision': round(p_std * 100, 2),
        'recall': round(r_std * 100, 2),
        'f1': round(f1_std * 100, 2),
        'macro_f1': round(f1_macro * 100, 2),
        'bidir_precision': round(p_bidir * 100, 2),
        'bidir_recall': round(r_bidir * 100, 2),
        'bidir_f1': round(f1_bidir * 100, 2),
        'trans_sup_precision': round(p_trans * 100, 2),
        'trans_sup_recall': round(r_trans * 100, 2),
        'trans_sup_f1': round(f1_trans * 100, 2),
        'fp_transitive_path_%_on_fp': round(((fp_len_2 + fp_len_3plus) / tot_fp * 100), 2) if tot_fp > 0 else 0,
        'fn_inverted_dir_%_on_fn': round((fn_inverted / tot_fn * 100), 2) if tot_fn > 0 else 0,
        'fn_shortcuts_%_on_fn': round((shortcut_count / tot_fn * 100), 2) if tot_fn > 0 else 0
    }

    # FOGLIO 2: Error_Breakdown
    error_row = {
        'model': model_name,
        'variant': variant,
        'total_true_links': tot_positives,
        'total_pred_links': (df_merged['pred_label'] == 1).sum(),
        'true_positives': ((df_merged['label'] == 1) & (df_merged['pred_label'] == 1)).sum(),
        'false_positives': tot_fp,
        'fp_pure_hallucination': tot_fp - (fp_len_2 + fp_len_3plus),
        'fp_path_len_2': fp_len_2,
        'fp_path_len_3plus': fp_len_3plus,
        'false_negatives': tot_fn,
        'fn_direction_inverted': fn_inverted,
        'fn_shortcuts': shortcut_count,
        'fn_completely_lost': tot_fn - fn_inverted - shortcut_count
    }

    # FOGLIO 3: Positional_Gap
    df_merged['abs_gap'] = df_merged['positional_gap'].abs()
    bins = [0, 1, 2, 5, 10, np.inf]
    labels = ['1 (Adiacenti)', '2', '3-5', '6-10', '>10 (Lungo raggio)']
    df_merged['gap_bin'] = pd.cut(df_merged['abs_gap'], bins=bins, labels=labels, right=True)

    pos_rows = []
    for g_bin, g_data in df_merged.groupby('gap_bin', observed=False):
        tp_b = ((g_data['label'] == 1) & (g_data['pred_label'] == 1)).sum()
        fp_b = ((g_data['label'] == 0) & (g_data['pred_label'] == 1)).sum()
        fn_b = ((g_data['label'] == 1) & (g_data['pred_label'] == 0)).sum()
        p = (tp_b / (tp_b + fp_b) * 100) if (tp_b + fp_b) > 0 else 0
        r = (tp_b / (tp_b + fn_b) * 100) if (tp_b + fn_b) > 0 else 0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0
        pos_rows.append({
            'model': model_name, 'variant': variant,
            'segment_type': 'Distance_Bin', 'segment': str(g_bin),
            'true_links': (g_data['label'] == 1).sum(), 'false_negatives': fn_b, 'false_positives': fp_b,
            'precision_%': round(p, 2), 'recall_%': round(r, 2), 'f1_%': round(f1, 2)
        })

    df_merged['flow_dir'] = np.where(df_merged['positional_gap'] > 0, 'Forward (gap > 0)',
                            np.where(df_merged['positional_gap'] < 0, 'Backward (gap < 0)', 'Same'))
    for f_dir, f_data in df_merged[df_merged['label'] == 1].groupby('flow_dir'):
        fn_dir = (f_data['pred_label'] == 0).sum()
        rec_dir = (f_data['pred_label'] == 1).mean() * 100
        pos_rows.append({
            'model': model_name, 'variant': variant,
            'segment_type': 'Textual_Direction', 'segment': f_dir,
            'true_links': len(f_data), 'false_negatives': fn_dir, 'false_positives': np.nan,
            'precision_%': np.nan, 'recall_%': round(rec_dir, 2), 'f1_%': np.nan
        })

    # FOGLIO 4: By_LinkType
    link_rows = []
    for l_type, l_data in df_merged[df_merged['label'] == 1].groupby('link_type'):
        fn_t = (l_data['pred_label'] == 0).sum()
        fn_inv_t = ((l_data['pred_label'] == 0) & (l_data['rev_pred_label'] == 1)).sum()
        link_rows.append({
            'model': model_name, 'variant': variant,
            'link_type': l_type, 'total_true': len(l_data),
            'false_negatives': fn_t, 'recall_%': round((l_data['pred_label'] == 1).mean() * 100, 2),
            'fn_inverted_dir': fn_inv_t,
            'pct_fn_inverted_of_type': round((fn_inv_t / fn_t * 100), 2) if fn_t > 0 else 0
        })

    eval_cols = ['doc_id', 'src_id', 'tgt_id', 'label', 'pred_label', 'rev_pred_label', 
                 'link_type', 'src_text', 'tgt_text', 'positional_gap']
    clean_df = df_merged[eval_cols].copy()
    clean_df['run_id'] = run_id
    clean_df['model'] = model_name
    clean_df['variant'] = variant
    parts = os.path.splitext(run_id)[0].split('_')
    clean_df['short_model'] = f"{parts[1]}_{parts[-1]}"

    # -------------------------------------------------------------------------
    # SEGMENTAZIONE PER COMPONENT TYPE (prem / conc) con Baseline di confronto
    # -------------------------------------------------------------------------
    comp_subsets = {
        'Tutte le coppie (Overall Benchmark)': df_merged,
        'prem -> prem': df_merged[
            (df_merged['src_tag_type'] == 'prem') & 
            (df_merged['tgt_tag_type'] == 'prem')
        ],
        'prem -> prem (Solo SUP)': df_merged[
            (df_merged['src_tag_type'] == 'prem') & 
            (df_merged['tgt_tag_type'] == 'prem') & 
            ((df_merged['label'] == 0) | (df_merged['link_type'] == 'SUP'))
        ],
        'Link con conc': df_merged[
            (df_merged['src_tag_type'] == 'conc') | 
            (df_merged['tgt_tag_type'] == 'conc')
        ]
    }

    comp_rows = []
    for comp_name, comp_df in comp_subsets.items():
        if len(comp_df) == 0:
            continue
        p_c, r_c, f1_c, _ = precision_recall_fscore_support(
            comp_df['label'], comp_df['pred_label'], average='binary', pos_label=1, zero_division=0
        )
        
        # Calcolo mirato degli errori per segmento
        fp_c = int(((comp_df['label'] == 0) & (comp_df['pred_label'] == 1)).sum())
        fn_c = int(((comp_df['label'] == 1) & (comp_df['pred_label'] == 0)).sum())

        comp_rows.append({
            'model': model_name,
            'variant': variant,
            'component_segment': comp_name,
            'total_samples': len(comp_df),
            'false_positives': fp_c,
            'false_negatives': fn_c,
            'precision_%': round(p_c * 100, 2),
            'recall_%': round(r_c * 100, 2),
            'f1_%': round(f1_c * 100, 2)
        })

    return overview_row, error_row, pos_rows, link_rows, comp_rows, clean_df

def add_empty_row_between_models(rows_list):
    """Inserisce una riga vuota tra gruppi di modelli e varianti diversi."""
    if not rows_list:
        return pd.DataFrame()
    
    df_raw = pd.DataFrame(rows_list)
    spaced_chunks = []
    
    # Estrae le coppie uniche (model, variant) preservando l'ordine
    unique_groups = df_raw[['model', 'variant']].drop_duplicates().values.tolist()
    
    for idx, (m, v) in enumerate(unique_groups):
        chunk = df_raw[(df_raw['model'] == m) & (df_raw['variant'] == v)]
        spaced_chunks.append(chunk)
        if idx < len(unique_groups) - 1:
            # Inserisce la riga vuota
            empty_row = pd.DataFrame([{col: "" for col in df_raw.columns}])
            spaced_chunks.append(empty_row)
            
    return pd.concat(spaced_chunks, ignore_index=True)

# 1. Carica candidati
candidates = pd.read_parquet('./data/candidates_test_wchain.parquet')

# 2. Scansione file
result_files = sorted(glob.glob('./results/complete/*.jsonl'))

overview_list, error_list, pos_list, link_list, comp_list, all_preds = [], [], [], [], [], []

for f in result_files:
    print(f"Elaborazione: {f}")
    ov, err, pos, lnk, comp, clean_df = process_single_run(f, candidates)
    if ov is not None:
        overview_list.append(ov)
        error_list.append(err)
        pos_list.extend(pos)
        link_list.extend(lnk)
        comp_list.extend(comp)
        all_preds.append(clean_df)

df_all = pd.concat(all_preds, ignore_index=True)
total_models = len(overview_list)

# Dataframe strutturati
df_overview = pd.DataFrame(overview_list)
df_errors = pd.DataFrame(error_list)
df_pos = add_empty_row_between_models(pos_list)
df_link = add_empty_row_between_models(link_list)
df_comp = add_empty_row_between_models(comp_list)

# -------------------------------------------------------------------------
# TABELLE DI REVISIONE PER GLI ANNOTATORI
# -------------------------------------------------------------------------
pair_grouped = df_all.groupby(['doc_id', 'src_id', 'tgt_id']).agg(
    label=('label', 'first'),
    link_type=('link_type', 'first'),
    positional_gap=('positional_gap', 'first'),
    src_text=('src_text', 'first'),
    tgt_text=('tgt_text', 'first'),
    n_models_pred_1=('pred_label', 'sum'),
    n_models_inverted=('rev_pred_label', lambda rev: ((df_all.loc[rev.index, 'pred_label'] == 0) & (rev == 1)).sum()),
    models_pred_1=('short_model', lambda r: ", ".join(df_all.loc[r.index][df_all.loc[r.index, 'pred_label'] == 1]['short_model'])),
    models_pred_0=('short_model', lambda r: ", ".join(df_all.loc[r.index][df_all.loc[r.index, 'pred_label'] == 0]['short_model']))
).reset_index()

# Colonna note annotatore collocata rigorosamente alla fine
pair_grouped['Note_Annotatore'] = ""

consensus_threshold = max(2, int(np.ceil(total_models * 0.5)))
consensus_fp = pair_grouped[(pair_grouped['label'] == 0) & (pair_grouped['n_models_pred_1'] >= consensus_threshold)].copy()
consensus_fp['tipo_errore'] = 'Consensus FP'

consensus_fn = pair_grouped[(pair_grouped['label'] == 1) & (pair_grouped['n_models_pred_1'] == 0)].copy()
consensus_fn['tipo_errore'] = 'All Models Missed (FN)'

annotators_consensus = pd.concat([consensus_fp, consensus_fn]).sort_values(
    by=['tipo_errore', 'n_models_pred_1'], ascending=[True, False]
)

annotators_inverted = pair_grouped[
    (pair_grouped['label'] == 1) & (pair_grouped['n_models_inverted'] >= 5)
].sort_values(by='n_models_inverted', ascending=False)

annotators_rare_fn = pair_grouped[
    (pair_grouped['label'] == 1) & 
    (pair_grouped['link_type'].isin(['ATT', 'INH', 'SFF'])) & 
    (pair_grouped['n_models_pred_1'] < total_models)
].sort_values(by=['link_type', 'n_models_pred_1'])

annotators_adjacent_fp = pair_grouped[
    (pair_grouped['label'] == 0) & 
    (pair_grouped['positional_gap'].abs() == 1) & 
    (pair_grouped['n_models_pred_1'] >= consensus_threshold)
].sort_values(by='n_models_pred_1', ascending=False)

# -------------------------------------------------------------------------
# SALVATAGGIO E FORMATTAZIONE OPENPYXL
# -------------------------------------------------------------------------
output_file = './excel/comprehensive_link_detection_report.xlsx'
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# Salvataggio nel blocco ExcelWriter:
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    df_overview.to_excel(writer, sheet_name='Model_Overview', index=False)
    df_errors.to_excel(writer, sheet_name='Error_Breakdown', index=False)
    df_comp.to_excel(writer, sheet_name='By_ComponentType', index=False)  
    df_pos.to_excel(writer, sheet_name='Positional_Gap', index=False)
    df_link.to_excel(writer, sheet_name='By_LinkType', index=False)
    annotators_consensus.to_excel(writer, sheet_name='Annotators_Consensus', index=False)
    annotators_inverted.to_excel(writer, sheet_name='Annotators_Inverted', index=False)
    annotators_rare_fn.to_excel(writer, sheet_name='Annotators_Rare_FN', index=False)

    # Styling dei fogli
    wb = writer.book
    text_cols_wrap = {'src_text', 'tgt_text', 'models_pred_1', 'models_pred_0', 'Note_Annotatore'}
    
    for ws in wb.worksheets:
        ws.freeze_panes = 'A2'  # Blocca l'intestazione
        
        for col_idx, col in enumerate(ws.iter_cols(values_only=False), 1):
            header = ws.cell(row=1, column=col_idx).value
            col_letter = get_column_letter(col_idx)
            
            if header in ['src_text', 'tgt_text']:
                ws.column_dimensions[col_letter].width = 50
                for cell in col[1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical='top')
            elif header in ['models_pred_1', 'models_pred_0']:
                ws.column_dimensions[col_letter].width = 35
                for cell in col[1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical='top')
            elif header == 'Note_Annotatore':
                ws.column_dimensions[col_letter].width = 30
                for cell in col[1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical='top')
            else:
                # Auto-fit basato sul valore più lungo, con limite a 40
                max_len = 0
                for cell in col:
                    val_str = str(cell.value or '')
                    if '\n' in val_str:
                        val_str = max(val_str.split('\n'), key=len)
                    max_len = max(max_len, len(val_str))
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 11), 40)
                for cell in col[1:]:
                    cell.alignment = Alignment(vertical='top')

print(f"\nReport completato ed esportato in: {output_file}")