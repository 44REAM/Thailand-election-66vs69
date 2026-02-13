import pandas as pd
from pathlib import Path

# --- Configuration ---
FILE_2023 = Path("ECT report 66.xlsx")
FILE_2026 = Path("constituency_details_augmented.csv")

# Standardized Column Lists
COLS_CANDIDATE = ['province_id', 'prov_id', 'cons_id', 'party_no', 'candidate_no', 'party_name', 'mp_app_vote', 'mp_app_vote_percent']
COLS_PARTY_LIST = ['province_id', 'prov_id', 'cons_id', 'party_no', 'party_name', 'party_list_vote', 'party_list_vote_percent']

# --- Process 2023 Data (ECT 66) ---
with pd.ExcelFile(FILE_2023) as xls:
    raw_cand66 = pd.read_excel(xls, sheet_name='result_constituencies_Candidate')

    raw_party66 = pd.read_excel(xls, sheet_name='result_constituencies_PartyList')
    raw_province = pd.read_excel(xls, sheet_name='info_province')

    info_party = pd.read_excel(xls, sheet_name='info_party_overview')
    info_party.loc[info_party['name'] == 'เพื่อไทรวมพลัง', 'name'] = "ไทรวมพลัง"

# Create province mapping: prov_id -> province_id
province_map = raw_province.set_index('prov_id')['province_id'].to_dict()

# Process Candidate 2023
candidate66 = (
    raw_cand66
    .merge(info_party, left_on='party_id', right_on='id', how='left')
    .assign(
        prov_id=lambda x: x['cons_id'].str.split('_').str[0],
        candidate_no=lambda x: x['mp_app_id'].str.split('_').str[-1]
    )
    .assign(province_id=lambda x: x['prov_id'].map(province_map))
    .rename(columns={'name': 'party_name'})
    [COLS_CANDIDATE]  # Select and order columns immediately
)

# Process Party List 2023
party66 = (
    raw_party66
    .merge(info_party, left_on='party_id', right_on='id', how='left')
    .assign(
        prov_id=lambda x: x['cons_id'].str.split('_').str[0]
    )
    .assign(province_id=lambda x: x['prov_id'].map(province_map))
    .rename(columns={'name': 'party_name'})
    [COLS_PARTY_LIST]
)

# --- Process 2026 Data (Constituency 69) ---
df_26 = pd.read_csv(FILE_2026)

# Data Cleaning
df_26.loc[df_26['party_name'] == 'ประชาชน', 'party_name'] = "ก้าวไกล"

# Create masks for separation
is_party_list = df_26['candidate_ballot_no'].isna()

# Process Candidate 2026
candidate69 = (
    df_26[~is_party_list].copy()
    .rename(columns={
        'votes': 'mp_app_vote',
        'party_ballot_no': 'party_no',
        'candidate_ballot_no': 'candidate_no',
        'vote_pct': 'mp_app_vote_percent'
    })
    # Ensure candidate_no format matches 2023 (removes .0 from floats if present)
    .assign(candidate_no=lambda x: x['candidate_no'].astype(int).astype(str))
    .assign(province_id=lambda x: x['prov_id'].map(province_map))
    [COLS_CANDIDATE]
)

# Process Party List 2026
party69 = (
    df_26[is_party_list].copy()
    .rename(columns={
        'votes': 'party_list_vote',
        'party_ballot_no': 'party_no',
        'vote_pct': 'party_list_vote_percent'
    })
    .assign(province_id=lambda x: x['prov_id'].map(province_map))
    [COLS_PARTY_LIST]
)

# --- Result Check (Optional) ---
print(f"2023 Candidate Shape: {candidate66.shape}")
print(f"2026 Candidate Shape: {candidate69.shape}")

# save as parquet
candidate66.to_parquet("candidate66.parquet")
party66.to_parquet("party66.parquet")
candidate69.to_parquet("candidate69.parquet")
party69.to_parquet("party69.parquet")