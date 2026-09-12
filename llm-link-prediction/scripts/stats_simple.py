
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
        return None
    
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


    # 4. FP e Shortest Paths (con fix per evitare NodeNotFound)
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
    #'prompt_tokens', 'completion_tokens', 'thoughts_tokens'
    if 'f1' in file_path:
        input_tokens = df['prompt_tokens'].sum()
        output_tokens = df['completion_tokens'].sum() + df['thoughts_tokens'].sum()
    elif 'f2' in file_path:
        input_tokens = df.drop_duplicates(subset=['doc_id', 'src_id'])['prompt_tokens'].sum()
        output_tokens = df.drop_duplicates(subset=['doc_id', 'src_id'])['completion_tokens'].sum() + df.drop_duplicates(subset=['doc_id', 'src_id'])['thoughts_tokens'].sum()
    else:
        input_tokens = df.drop_duplicates(subset=['chain_id'])['prompt_tokens'].sum()
        output_tokens = df.drop_duplicates(subset=['chain_id'])['completion_tokens'].sum() + df.drop_duplicates(subset=['chain_id'])['thoughts_tokens'].sum()

    # FOGLIO 1: Model_Overview
    overview_row = {
        'model': model_name,
        'variant': variant,
        'total_samples': len(df_merged),
        'precision': round(p_std * 100, 2),
        'recall': round(r_std * 100, 2),
        'f1': round(f1_std * 100, 2),
        'macro_f1': round(f1_macro * 100, 2),
        'fp_transitive_path_%_on_fp': round(((fp_len_2 + fp_len_3plus) / tot_fp * 100), 2) if tot_fp > 0 else 0,
        'fn_inverted_dir_%_on_fn': round((fn_inverted / tot_fn * 100), 2) if tot_fn > 0 else 0,
        'input_tokens': input_tokens,
        'output_tokens': output_tokens
    }

    return overview_row



# 1. Carica candidati
candidates = pd.read_parquet('./data/candidates_test_wchain.parquet')

# 2. Scansione file
result_files = sorted(glob.glob('./results/llm /*.jsonl'))

overview_list = []

for f in result_files:
    print(f"Elaborazione: {f}")
    ov = process_single_run(f, candidates)
    if ov is not None:
        overview_list.append(ov)


total_models = len(overview_list)

# Dataframe strutturati
df_overview = pd.DataFrame(overview_list)


# -------------------------------------------------------------------------
# SALVATAGGIO E FORMATTAZIONE OPENPYXL
# -------------------------------------------------------------------------
output_file = './excel/comprehensive_link_detection_report.xlsx'
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# Salvataggio nel blocco ExcelWriter:
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    df_overview.to_excel(writer, sheet_name='Model_Overview', index=False)
   
    # Styling dei fogli
    wb = writer.book
    
    for ws in wb.worksheets:
        ws.freeze_panes = 'A2'  # Blocca l'intestazione
        
        for col_idx, col in enumerate(ws.iter_cols(values_only=False), 1):
            header = ws.cell(row=1, column=col_idx).value
            col_letter = get_column_letter(col_idx)
            
            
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