import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import plotly.graph_objects as go
import plotly.express as px
import seaborn as sns
from pathlib import Path
import warnings
from scipy import stats
import json

warnings.filterwarnings('ignore')

# Import data from analysis.py
@st.cache_data
def load_data():
    candidate66 = pd.read_parquet("candidate66.parquet")
    party66 = pd.read_parquet("party66.parquet")
    candidate69 = pd.read_parquet("candidate69.parquet")
    party69 = pd.read_parquet("party69.parquet")
    return candidate66, party66, candidate69, party69

candidate66, party66, candidate69, party69 = load_data()

# Page configuration
st.set_page_config(
    page_title="Thailand Election Analysis 2023 vs 2026",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* FORCE DARK THEME STRUCTURE */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    header[data-testid="stHeader"] {
        background-color: #0E1117 !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #262730;
    }
    
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #262730;
        padding: 15px;
        border-radius: 10px;
    }
    .stMetric label {
        color: #FAFAFA !important;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #FAFAFA !important;
    }
    h1 {
        color: #1f77b4;
        padding-bottom: 20px;
        border-bottom: 3px solid #1f77b4;
    }
    h2, h3 {
        color: #FAFAFA !important;
        margin-top: 30px;
    }
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    /* Ensure markdown text is visible */
    [data-testid="stMarkdownContainer"] p {
        font-size: 1rem;
        color: #FAFAFA;
    }
    /* Tab text visibility */
    .stTabs [data-baseweb="tab-list"] button {
        color: #FAFAFA;
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #1f77b4;
    }
    </style>
    """, unsafe_allow_html=True)

# Party Color Configuration (Consistent across all visualizations)
PARTY_COLORS = {
    'ก้าวไกล': '#FF6600',  # Orange
    'เพื่อไทย': '#DC2626',  # Red
    'ภูมิใจไทย': '#2563EB',  # Dark Blue 2563EB
    'พลังประชารัฐ': '#008000',  # dark green
    'ประชาธิปัตย์': '#1DA1F2',  # light blue
    'รวมไทยสร้างชาติ': '#00008B',  # darker blue
    'ประชาชาติ': '#FFD700',  # yellow
    'กล้าธรรม': '#50C878',  # Green
    'ไทรวมพลัง': '#FF00FF',  # pink
    'เศรษฐกิจ': '#FFD700',  # dark yellow
    'ไทยสร้างไทย': '#FF00FF',  # purple
    'ไม่มีข้อมูล': '#9CA3AF',  # Gray
    'Other': '#808080'  # Medium Gray for grouped parties
}

# Function to get party color with fallback
def get_party_color(party_name, alpha=1.0):
    """Get consistent color for a party with optional alpha"""
    base_color = PARTY_COLORS.get(party_name, '#6B7280')  # Default gray
    if alpha < 1.0:
        # Convert hex to rgba
        import matplotlib.colors as mcolors
        rgb = mcolors.hex2color(base_color)
        return f'rgba({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)}, {alpha})'
    return base_color

# Set visualization style
plt.style.use('dark_background')
sns.set_palette("husl")
plt.rcParams['font.family'] = 'Leelawadee UI'
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@st.cache_data
def identify_winners(df, vote_col, year, vote_type):
    """Identify the winning party in each district"""
    winners = (df.groupby(['prov_id', 'cons_id', 'party_name'])[vote_col]
               .sum()
               .reset_index()
               .sort_values(['prov_id', 'cons_id', vote_col], ascending=[True, True, False])
               .groupby(['prov_id', 'cons_id'])
               .first()
               .reset_index())
    
    winners['district_id'] = winners['prov_id'] + '_' + winners['cons_id']
    winners['year'] = year
    winners['vote_type'] = vote_type
    winners['winning_votes'] = winners[vote_col]
    
    total_votes = df.groupby(['prov_id', 'cons_id'])[vote_col].sum().reset_index()
    total_votes['district_id'] = total_votes['prov_id'] + '_' + total_votes['cons_id']
    total_votes = total_votes.rename(columns={vote_col: 'total_votes'})
    
    winners = winners.merge(total_votes[['district_id', 'total_votes']], on='district_id', how='left')
    winners['vote_share'] = (winners['winning_votes'] / winners['total_votes']) * 100
    
    return winners[['district_id', 'prov_id', 'cons_id', 'party_name', 'winning_votes', 'total_votes', 'vote_share', 'year', 'vote_type']]

@st.cache_data
def calculate_transitions(winners_old, winners_new):
    """Calculate transitions between years"""
    transitions = winners_old.merge(
        winners_new,
        on=['district_id', 'prov_id', 'cons_id'],
        how='outer',
        suffixes=('_2023', '_2026')
    )
    transitions['party_name_2023'] = transitions['party_name_2023'].fillna('ไม่มีข้อมูล')
    transitions['party_name_2026'] = transitions['party_name_2026'].fillna('ไม่มีข้อมูล')
    transitions['transition'] = transitions['party_name_2023'] + ' → ' + transitions['party_name_2026']
    
    transitions['transition_type'] = 'Held'
    transitions.loc[transitions['party_name_2023'] != transitions['party_name_2026'], 'transition_type'] = 'Changed'
    transitions.loc[transitions['party_name_2023'] == 'ไม่มีข้อมูล', 'transition_type'] = 'New District'
    transitions.loc[transitions['party_name_2026'] == 'ไม่มีข้อมูล', 'transition_type'] = 'Removed District'
    
    transition_summary = transitions.groupby(['party_name_2023', 'party_name_2026']).size().reset_index(name='count')
    
    return transitions, transition_summary

@st.cache_data
def filter_transitions(transition_summary, selected_parties):
    """Filter transition summary and group unselected parties as 'Other'"""
    if not selected_parties:
        return transition_summary
    
    filtered_summary = transition_summary.copy()
    
    # Replace unselected parties with 'Other'
    filtered_summary['party_name_2023'] = filtered_summary['party_name_2023'].apply(
        lambda x: x if x in selected_parties or x == 'ไม่มีข้อมูล' else 'Other'
    )
    filtered_summary['party_name_2026'] = filtered_summary['party_name_2026'].apply(
        lambda x: x if x in selected_parties or x == 'ไม่มีข้อมูล' else 'Other'
    )
    
    # Aggregate counts for 'Other' category
    filtered_summary = filtered_summary.groupby(['party_name_2023', 'party_name_2026'])['count'].sum().reset_index()
    
    return filtered_summary

@st.cache_data
def create_sankey_diagram(transition_summary, title):
    """Create interactive Sankey diagram using Plotly"""
    transition_summary = transition_summary[transition_summary['count'] > 0].copy()
    
    # Get unique parties from both years separately
    all_parties_2023 = sorted(list(transition_summary['party_name_2023'].unique()))
    all_parties_2026 = sorted(list(transition_summary['party_name_2026'].unique()))
    
    # Create separate mappings for 2023 and 2026
    party_to_idx_2023 = {party: idx for idx, party in enumerate(all_parties_2023)}
    party_to_idx_2026 = {party: idx + len(all_parties_2023) for idx, party in enumerate(all_parties_2026)}
    
    # Create labels with year suffixes
    labels = [f"{party} (2023)" for party in all_parties_2023] + [f"{party} (2026)" for party in all_parties_2026]
    
    # Map source and target
    source = [party_to_idx_2023[row['party_name_2023']] for _, row in transition_summary.iterrows()]
    target = [party_to_idx_2026[row['party_name_2026']] for _, row in transition_summary.iterrows()]
    value = transition_summary['count'].tolist()
    
    # Assign colors to nodes - handle each year separately
    node_colors = []
    for party in all_parties_2023:
        node_colors.append(get_party_color(party, alpha=1.0))
    for party in all_parties_2026:
        node_colors.append(get_party_color(party, alpha=1.0))
    
    # Assign colors to links based on source party
    link_colors = []
    for _, row in transition_summary.iterrows():
        source_party = row['party_name_2023']
        link_colors.append(get_party_color(source_party, alpha=0.5))
    
    # Create Sankey diagram
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels,
            color=node_colors
        ),
        link=dict(
            source=source,
            target=target,
            value=value,
            color=link_colors
        )
    )])
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, family='Leelawadee UI')),
        font=dict(size=12, family='Leelawadee UI'),
        height=800
    )
    
    return fig

@st.cache_data
def prepare_vote_comparison():
    """Prepare vote comparison data"""
    cand66_agg = candidate66.groupby('party_name')['mp_app_vote'].sum().reset_index()
    cand66_agg.columns = ['party_name', 'candidate_vote_2023']
    
    cand69_agg = candidate69.groupby('party_name')['mp_app_vote'].sum().reset_index()
    cand69_agg.columns = ['party_name', 'candidate_vote_2026']
    
    party66_agg = party66.groupby('party_name')['party_list_vote'].sum().reset_index()
    party66_agg.columns = ['party_name', 'party_vote_2023']
    
    party69_agg = party69.groupby('party_name')['party_list_vote'].sum().reset_index()
    party69_agg.columns = ['party_name', 'party_vote_2026']
    
    vote_comparison = (cand66_agg
                       .merge(cand69_agg, on='party_name', how='outer')
                       .merge(party66_agg, on='party_name', how='outer')
                       .merge(party69_agg, on='party_name', how='outer')
                       .fillna(0))
    
    vote_comparison['candidate_change'] = (vote_comparison['candidate_vote_2026'] - 
                                           vote_comparison['candidate_vote_2023'])
    vote_comparison['party_change'] = (vote_comparison['party_vote_2026'] - 
                                       vote_comparison['party_vote_2023'])
    vote_comparison['candidate_pct_change'] = (
        (vote_comparison['candidate_change'] / vote_comparison['candidate_vote_2023'].replace(0, np.nan)) * 100
    )
    vote_comparison['party_pct_change'] = (
        (vote_comparison['party_change'] / vote_comparison['party_vote_2023'].replace(0, np.nan)) * 100
    )
    
    vote_comparison['total_2023'] = (vote_comparison['candidate_vote_2023'] + 
                                     vote_comparison['party_vote_2023'])
    vote_comparison['total_2026'] = (vote_comparison['candidate_vote_2026'] + 
                                     vote_comparison['party_vote_2026'])
    
    vote_comparison = vote_comparison.sort_values('total_2026', ascending=False)
    
    return vote_comparison

@st.cache_data
def prepare_split_data(candidate_df, party_df, year):
    """
    Merges candidate and party datasets and calculates the Candidate-to-Party Vote Ratio.
    """
    # Group by constituency to handle multiple candidates per party (rare but possible)
    cand_agg = candidate_df.groupby(['prov_id', 'cons_id', 'party_name'])['mp_app_vote'].sum().reset_index()
    party_agg = party_df.groupby(['prov_id', 'cons_id', 'party_name'])['party_list_vote'].sum().reset_index()
    
    # INNER join: Only analyze where the party actually fielded a candidate
    merged = cand_agg.merge(party_agg, on=['prov_id', 'cons_id', 'party_name'], how='inner')
    
    # Calculate Vote Ratio (Candidate / Party)
    # Add epsilon (1e-9) to prevent DivisionByZero errors
    merged['vote_ratio'] = merged['mp_app_vote'] / (merged['party_list_vote'] + 1e-9)
    
    # Log-Ratio (Optional, good for statistical regression)
    merged['log_ratio'] = np.log(merged['vote_ratio'])
    
    merged['year'] = year
    return merged

@st.cache_data
def calculate_advanced_metrics(split_df):
    """
    Calculate correlation and ratio metrics for major parties.
    """
    metrics = []
    
    # Filter for major parties (> 20 districts) to reduce noise
    party_counts = split_df['party_name'].value_counts()
    major_parties = party_counts[party_counts > 20].index
    
    for party in major_parties:
        d = split_df[split_df['party_name'] == party]
        
        # Pearson Correlation (r): 1.0 = Straight Ticket, < 0.8 = Split Ticket
        corr, _ = stats.pearsonr(d['mp_app_vote'], d['party_list_vote'])
        
        # Mean Ratio: 1.0 = Parity. >1.0 = Candidate Premium. <1.0 = Party Brand Dominance.
        avg_ratio = d['vote_ratio'].mean()
        
        metrics.append({
            'party_name': party,
            'constituencies_fielded': len(d),
            'correlation_r': corr,
            'avg_ratio': avg_ratio,
            'std_ratio': d['vote_ratio'].std()  # Useful for error bars if needed
        })
        
    return pd.DataFrame(metrics).sort_values('constituencies_fielded', ascending=False)

@st.cache_data
def calculate_jsd(p, q):
    """
    Calculate Jensen-Shannon Divergence between two probability distributions.
    
    Args:
        p, q: Probability distributions (must sum to 1)
    
    Returns:
        JSD value (0 = identical, higher = more different)
    """
    # Ensure they are numpy arrays
    p = np.array(p)
    q = np.array(q)
    
    # Ensure no zeros (add small epsilon for numerical stability)
    epsilon = 1e-10
    p = p + epsilon
    q = q + epsilon
    
    # Renormalize
    p = p / p.sum()
    q = q / q.sum()
    
    # Calculate middle distribution
    m = 0.5 * (p + q)
    
    # Calculate KL divergences
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    
    # JSD is average of the two KL divergences
    jsd = 0.5 * (kl_pm + kl_qm)
    
    return jsd

@st.cache_data
def calculate_province_swing(party66_df, party69_df, candidate66_df, candidate69_df, vote_type='party'):
    """
    Calculate JSD for each province by comparing party vote distributions
    between 2023 and 2026.
    
    Args:
        vote_type: 'party', 'candidate', 'combined', or 'party_candidate'
            - 'party': Use party list votes only
            - 'candidate': Use candidate votes only
            - 'combined': Sum party and candidate votes for each party
            - 'party_candidate': Treat party and candidate votes as separate dimensions
    
    Returns:
        DataFrame with columns: province_id, jsd_value, total_votes_2023, total_votes_2026
    """
    if vote_type == 'party':
        # Use party list votes only
        province_2023 = party66_df.groupby(['province_id', 'party_name'])['party_list_vote'].sum().reset_index()
        province_2023.columns = ['province_id', 'party_name', 'votes']
        
        province_2026 = party69_df.groupby(['province_id', 'party_name'])['party_list_vote'].sum().reset_index()
        province_2026.columns = ['province_id', 'party_name', 'votes']
        
    elif vote_type == 'candidate':
        # Use candidate votes only
        province_2023 = candidate66_df.groupby(['province_id', 'party_name'])['mp_app_vote'].sum().reset_index()
        province_2023.columns = ['province_id', 'party_name', 'votes']
        
        province_2026 = candidate69_df.groupby(['province_id', 'party_name'])['mp_app_vote'].sum().reset_index()
        province_2026.columns = ['province_id', 'party_name', 'votes']
        
    elif vote_type == 'combined':
        # Combine party and candidate votes
        party_2023 = party66_df.groupby(['province_id', 'party_name'])['party_list_vote'].sum().reset_index()
        cand_2023 = candidate66_df.groupby(['province_id', 'party_name'])['mp_app_vote'].sum().reset_index()
        
        province_2023 = party_2023.merge(cand_2023, on=['province_id', 'party_name'], how='outer').fillna(0)
        province_2023['votes'] = province_2023['party_list_vote'] + province_2023['mp_app_vote']
        province_2023 = province_2023[['province_id', 'party_name', 'votes']]
        
        party_2026 = party69_df.groupby(['province_id', 'party_name'])['party_list_vote'].sum().reset_index()
        cand_2026 = candidate69_df.groupby(['province_id', 'party_name'])['mp_app_vote'].sum().reset_index()
        
        province_2026 = party_2026.merge(cand_2026, on=['province_id', 'party_name'], how='outer').fillna(0)
        province_2026['votes'] = province_2026['party_list_vote'] + province_2026['mp_app_vote']
        province_2026 = province_2026[['province_id', 'party_name', 'votes']]
        
    elif vote_type == 'party_candidate':
        # Treat party and candidate votes as separate elements (double the dimensions)
        party_2023 = party66_df.groupby(['province_id', 'party_name'])['party_list_vote'].sum().reset_index()
        party_2023['element'] = party_2023['party_name'] + '_party'
        party_2023 = party_2023.rename(columns={'party_list_vote': 'votes'})
        
        cand_2023 = candidate66_df.groupby(['province_id', 'party_name'])['mp_app_vote'].sum().reset_index()
        cand_2023['element'] = cand_2023['party_name'] + '_candidate'
        cand_2023 = cand_2023.rename(columns={'mp_app_vote': 'votes'})
        
        province_2023 = pd.concat([party_2023[['province_id', 'element', 'votes']], 
                                   cand_2023[['province_id', 'element', 'votes']]], ignore_index=True)
        province_2023.columns = ['province_id', 'party_name', 'votes']
        
        party_2026 = party69_df.groupby(['province_id', 'party_name'])['party_list_vote'].sum().reset_index()
        party_2026['element'] = party_2026['party_name'] + '_party'
        party_2026 = party_2026.rename(columns={'party_list_vote': 'votes'})
        
        cand_2026 = candidate69_df.groupby(['province_id', 'party_name'])['mp_app_vote'].sum().reset_index()
        cand_2026['element'] = cand_2026['party_name'] + '_candidate'
        cand_2026 = cand_2026.rename(columns={'mp_app_vote': 'votes'})
        
        province_2026 = pd.concat([party_2026[['province_id', 'element', 'votes']], 
                                   cand_2026[['province_id', 'element', 'votes']]], ignore_index=True)
        province_2026.columns = ['province_id', 'party_name', 'votes']
    
    # Get all unique provinces
    all_provinces = sorted(list(set(province_2023['province_id'].unique()) | set(province_2026['province_id'].unique())))
    
    results = []
    
    for province_id in all_provinces:
        # Get votes for this province in both years
        prov_2023 = province_2023[province_2023['province_id'] == province_id].copy()
        prov_2026 = province_2026[province_2026['province_id'] == province_id].copy()
        
        # Get all parties/elements that appear in either year
        all_parties = sorted(list(set(prov_2023['party_name'].unique()) | set(prov_2026['party_name'].unique())))
        
        # Create vote vectors for both years (aligned by party)
        votes_2023 = []
        votes_2026 = []
        
        for party in all_parties:
            vote_23 = prov_2023[prov_2023['party_name'] == party]['votes'].sum()
            vote_26 = prov_2026[prov_2026['party_name'] == party]['votes'].sum()
            votes_2023.append(vote_23)
            votes_2026.append(vote_26)
        
        votes_2023 = np.array(votes_2023)
        votes_2026 = np.array(votes_2026)
        
        # Calculate total votes
        total_2023 = votes_2023.sum()
        total_2026 = votes_2026.sum()
        
        # Convert to probabilities
        if total_2023 > 0 and total_2026 > 0:
            prob_2023 = votes_2023 / total_2023
            prob_2026 = votes_2026 / total_2026
            
            # Calculate JSD
            jsd = calculate_jsd(prob_2023, prob_2026)
        else:
            jsd = 0.0
        
        results.append({
            'province_id': province_id,
            'jsd_value': jsd,
            'total_votes_2023': total_2023,
            'total_votes_2026': total_2026
        })
    
    return pd.DataFrame(results)

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Title and introduction
    st.title("🗳️ Thailand Election Analysis: 2023 vs 2026")
    st.markdown("### Comprehensive Analysis of Electoral Patterns and Party Performance")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Analysis Section:",
        ["📊 Overview", "🔄 Winner Transitions", "📈 Vote Changes", "🎯 Split-Ticket Analysis", "🔢 Excess Votes", "📉 Spillover Correlation", "🌊 Swing Vote Analysis"]
    )
    
    # ========================================================================
    # PAGE 1: OVERVIEW
    # ========================================================================
    if page == "📊 Overview":
        st.header("ภาพรวมข้อมูล")
        
        # Calculate summary statistics
        total_cand_votes_2023 = candidate66['mp_app_vote'].sum()
        total_cand_votes_2026 = candidate69['mp_app_vote'].sum()
        total_party_votes_2023 = party66['party_list_vote'].sum()
        total_party_votes_2026 = party69['party_list_vote'].sum()
        
        num_parties_2023 = candidate66['party_name'].nunique()
        num_parties_2026 = candidate69['party_name'].nunique()
        
        # District analysis
        districts_2023 = set(candidate66['prov_id'] + '_' + candidate66['cons_id'])
        districts_2026 = set(candidate69['prov_id'] + '_' + candidate69['cons_id'])
        
        num_districts_2023 = len(districts_2023)
        num_districts_2026 = len(districts_2026)
        
        # Find unique districts
        districts_only_2023 = districts_2023 - districts_2026
        districts_only_2026 = districts_2026 - districts_2023
        districts_common = districts_2023 & districts_2026
        
        # Display key election metrics
        st.subheader("สถิติการเลือกตั้ง")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("คะแนนผู้สมัคร ส.ส. (2023)", f"{total_cand_votes_2023:,.0f}", 
                     help="คะแนนรวมของผู้สมัคร ส.ส. เขตเลือกตั้ง ปี 2023")
            st.metric("คะแนนผู้สมัคร ส.ส. (2026)", f"{total_cand_votes_2026:,.0f}",
                     delta=f"{((total_cand_votes_2026 - total_cand_votes_2023) / total_cand_votes_2023 * 100):+.1f}%",
                     help="คะแนนรวมของผู้สมัคร ส.ส. เขตเลือกตั้ง ปี 2026")
        
        with col2:
            st.metric("คะแนนบัญชีรายชื่อ (2023)", f"{total_party_votes_2023:,.0f}", 
                     help="คะแนนรวมของพรรคการเมือง (บัญชีรายชื่อ) ปี 2023")
            st.metric("คะแนนบัญชีรายชื่อ (2026)", f"{total_party_votes_2026:,.0f}",
                     delta=f"{((total_party_votes_2026 - total_party_votes_2023) / total_party_votes_2023 * 100):+.1f}%",
                     help="คะแนนรวมของพรรคการเมือง (บัญชีรายชื่อ) ปี 2026")
        
        with col3:
            st.metric("จำนวนพรรคที่ลงสมัคร (2023)", f"{num_parties_2023}",
                     help="จำนวนพรรคที่มีผู้สมัครในการเลือกตั้ง ปี 2023")
            st.metric("จำนวนพรรคที่ลงสมัคร (2026)", f"{num_parties_2026}",
                     delta=f"{num_parties_2026 - num_parties_2023:+d}",
                     help="จำนวนพรรคที่มีผู้สมัครในการเลือกตั้ง ปี 2026")
        
        with col4:
            st.metric("จำนวนเขตเลือกตั้ง (2023)", f"{num_districts_2023}",
                     help="จำนวนเขตเลือกตั้งทั้งหมด ปี 2023")
            st.metric("จำนวนเขตเลือกตั้ง (2026)", f"{num_districts_2026}",
                     delta=f"{num_districts_2026 - num_districts_2023:+d}",
                     help="จำนวนเขตเลือกตั้งทั้งหมด ปี 2026")
        
        # District change details
        if len(districts_only_2023) > 0 or len(districts_only_2026) > 0:
            st.markdown("---")
            st.subheader("🗺️ การเปลี่ยนแปลงเขตเลือกตั้ง")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("เขตที่มีทั้ง 2 ปี", f"{len(districts_common)}", 
                         help="เขตเลือกตั้งที่มีทั้งในปี 2023 และ 2026")
            
            with col2:
                st.metric("เขตที่ถูกลบ (มีเฉพาะ 2023)", f"{len(districts_only_2023)}", 
                         help="เขตที่มีในปี 2023 แต่ไม่มีในปี 2026")
                if len(districts_only_2023) > 0:
                    with st.expander("ดูรายละเอียดเขตที่ถูกลบ"):
                        st.write(sorted(list(districts_only_2023)))
            
            with col3:
                st.metric("เขตที่เพิ่มขึ้น (มีเฉพาะ 2026)", f"{len(districts_only_2026)}", 
                         help="เขตที่มีในปี 2026 แต่ไม่มีในปี 2023")
                if len(districts_only_2026) > 0:
                    with st.expander("ดูรายละเอียดเขตที่เพิ่มขึ้น"):
                        st.write(sorted(list(districts_only_2026)))
        
        st.markdown("---")
        
        # Party-level summary
        st.subheader("📊 สรุปผลการแข่งขันของแต่ละพรรค")
        
        # Calculate party-level aggregates
        party_summary_2023 = pd.DataFrame({
            'party_name': candidate66['party_name'].unique()
        })
        
        party_summary_2023 = party_summary_2023.merge(
            candidate66.groupby('party_name')['mp_app_vote'].sum().reset_index().rename(columns={'mp_app_vote': 'candidate_votes'}),
            on='party_name', how='left'
        ).merge(
            party66.groupby('party_name')['party_list_vote'].sum().reset_index().rename(columns={'party_list_vote': 'party_votes'}),
            on='party_name', how='left'
        ).fillna(0)
        
        party_summary_2023['total_votes'] = party_summary_2023['candidate_votes'] + party_summary_2023['party_votes']
        party_summary_2023['year'] = '2023'
        
        party_summary_2026 = pd.DataFrame({
            'party_name': candidate69['party_name'].unique()
        })
        
        party_summary_2026 = party_summary_2026.merge(
            candidate69.groupby('party_name')['mp_app_vote'].sum().reset_index().rename(columns={'mp_app_vote': 'candidate_votes'}),
            on='party_name', how='left'
        ).merge(
            party69.groupby('party_name')['party_list_vote'].sum().reset_index().rename(columns={'party_list_vote': 'party_votes'}),
            on='party_name', how='left'
        ).fillna(0)
        
        party_summary_2026['total_votes'] = party_summary_2026['candidate_votes'] + party_summary_2026['party_votes']
        party_summary_2026['year'] = '2026'
        
        # Show top parties
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**10 พรรคที่ได้คะแนนสูงสุด (2023)**")
            top_parties_2023 = party_summary_2023.sort_values('total_votes', ascending=False).head(10)
            st.dataframe(
                top_parties_2023[['party_name', 'candidate_votes', 'party_votes', 'total_votes']].style.format({
                    'candidate_votes': '{:,.0f}',
                    'party_votes': '{:,.0f}',
                    'total_votes': '{:,.0f}'
                }),
                use_container_width=True,
                hide_index=True
            )
        
        with col2:
            st.markdown("**10 พรรคที่ได้คะแนนสูงสุด (2026)**")
            top_parties_2026 = party_summary_2026.sort_values('total_votes', ascending=False).head(10)
            st.dataframe(
                top_parties_2026[['party_name', 'candidate_votes', 'party_votes', 'total_votes']].style.format({
                    'candidate_votes': '{:,.0f}',
                    'party_votes': '{:,.0f}',
                    'total_votes': '{:,.0f}'
                }),
                use_container_width=True,
                hide_index=True
            )
        
    # ========================================================================
    # PAGE 2: WINNER TRANSITIONS
    # ========================================================================
    elif page == "🔄 Winner Transitions":
        st.header("การเปลี่ยนแปลงผู้ชนะในแต่ละเขต")
        
        with st.spinner("Analyzing winner transitions..."):
            # Identify winners
            winners_cand_2023 = identify_winners(candidate66, 'mp_app_vote', 2023, 'candidate')
            winners_cand_2026 = identify_winners(candidate69, 'mp_app_vote', 2026, 'candidate')
            winners_party_2023 = identify_winners(party66, 'party_list_vote', 2023, 'party_list')
            winners_party_2026 = identify_winners(party69, 'party_list_vote', 2026, 'party_list')
            
            # Calculate transitions
            transitions_cand, transition_summary_cand = calculate_transitions(winners_cand_2023, winners_cand_2026)
            transitions_party, transition_summary_party = calculate_transitions(winners_party_2023, winners_party_2026)
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("ส.ส. เขต: รักษาเขต", (transitions_cand['transition_type'] == 'Held').sum())
        with col2:
            st.metric("ส.ส. เขต: เปลี่ยนมือ", (transitions_cand['transition_type'] == 'Changed').sum())
        with col3:
            st.metric("บัญชีรายชื่อ: รักษาเขต", (transitions_party['transition_type'] == 'Held').sum())
        with col4:
            st.metric("บัญชีรายชื่อ: เปลี่ยนมือ", (transitions_party['transition_type'] == 'Changed').sum())
        
        st.markdown("---")
        
        # Party filter
        all_parties_in_transitions = sorted(list(set(
            list(transition_summary_cand['party_name_2023'].unique()) +
            list(transition_summary_cand['party_name_2026'].unique()) +
            list(transition_summary_party['party_name_2023'].unique()) +
            list(transition_summary_party['party_name_2026'].unique())
        )))
        # Remove 'ไม่มีข้อมูล' from selection options (it will always be shown)
        all_parties_in_transitions = [p for p in all_parties_in_transitions if p != 'ไม่มีข้อมูล']
        
        selected_parties_transitions = st.multiselect(
            "เลือกพรรคที่ต้องการแสดง (พรรคที่ไม่เลือก จะถูกรวมเป็น 'Other'):",
            options=all_parties_in_transitions,
            default=['ก้าวไกล', 'เพื่อไทย', 'ภูมิใจไทย', 'พลังประชารัฐ', 'ประชาธิปัตย์', 'กล้าธรรม'] if all(p in all_parties_in_transitions for p in ['ก้าวไกล', 'เพื่อไทย', 'ภูมิใจไทย', 'พลังประชารัฐ', 'ประชาธิปัตย์', 'กล้าธรรม']) else all_parties_in_transitions[:6]
        )
        
        # Filter transitions
        filtered_transition_summary_cand = filter_transitions(transition_summary_cand, selected_parties_transitions)
        filtered_transition_summary_party = filter_transitions(transition_summary_party, selected_parties_transitions)
        
        # Sankey diagrams
        tab1, tab2 = st.tabs(["🎯 Candidate Winners", "📋 Party List Winners"])
        
        with tab1:
            st.subheader("การเปลี่ยนแปลงผู้ชนะเขตเลือกตั้ง: แบบแบ่งเขต (2023 → 2026)")
            sankey_cand = create_sankey_diagram(
                filtered_transition_summary_cand,
                "การเปลี่ยนแปลงผู้ชนะเขตเลือกตั้ง: แบบแบ่งเขต (2023 → 2026)"
            )
            st.plotly_chart(sankey_cand, use_container_width=True)
            
            st.markdown("""
**วิธีอ่านแผนภาพ:** แสดงการไหลของเขตเลือกตั้งจากพรรคหนึ่งไปอีกพรรคหนึ่ง 
ความหนาของเส้น = จำนวนเขตที่เปลี่ยนมือ
            """)
            
            with st.expander("ดูรายละเอียดข้อมูล"):
                st.dataframe(transitions_cand, use_container_width=True)
        
        with tab2:
            st.subheader("การเปลี่ยนแปลงผู้ชนะเขตเลือกตั้ง: บัญชีรายชื่อ (2023 → 2026)")
            sankey_party = create_sankey_diagram(
                filtered_transition_summary_party,
                "การเปลี่ยนแปลงผู้ชนะเขตเลือกตั้ง: บัญชีรายชื่อ (2023 → 2026)"
            )
            st.plotly_chart(sankey_party, use_container_width=True)
            
            st.markdown("""
**วิธีอ่านแผนภาพ:** แสดงการไหลของเขตเลือกตั้งจากพรรคหนึ่งไปอีกพรรคหนึ่ง 
ความหนาของเส้น = จำนวนเขตที่เปลี่ยนมือ
            """)
            
            with st.expander("ดูรายละเอียดข้อมูล"):
                st.dataframe(transitions_party, use_container_width=True)
    
    # ========================================================================
    # PAGE 3: VOTE CHANGES
    # ========================================================================
    elif page == "📈 Vote Changes":
        st.header("การเปลี่ยนแปลงคะแนนแต่ละพรรค")
        
        with st.spinner("Calculating vote changes..."):
            vote_comparison = prepare_vote_comparison()
        
        # Top N selector
        top_n = st.slider("เลือกจำนวนพรรคที่ต้องการแสดง", 5, 20, 10, key='vote_changes_top_n')
        top_parties = vote_comparison.head(top_n)
        
        # Interactive visualizations using Plotly
        tab1, tab2, tab3 = st.tabs(["📊 Vote Comparison", "📈 Percentage Changes", "📋 Data Table"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("คะแนนผู้สมัคร ส.ส.")
                # Create color arrays for each party (same color for both years)
                colors = [get_party_color(party, alpha=1.0) for party in top_parties['party_name']]
                
                fig = go.Figure(data=[
                    go.Bar(name='2023', x=top_parties['party_name'], y=top_parties['candidate_vote_2023'], 
                           marker=dict(color=colors, pattern=dict(shape='/', solidity=0.3))),
                    go.Bar(name='2026', x=top_parties['party_name'], y=top_parties['candidate_vote_2026'], 
                           marker=dict(color=colors))
                ])
                fig.update_layout(
                    barmode='group',
                    xaxis_tickangle=-45,
                    height=500,
                    font=dict(family='Leelawadee UI')
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("คะแนนบัญชีรายชื่อ")
                # Create color arrays for each party (same color for both years)
                colors = [get_party_color(party, alpha=1.0) for party in top_parties['party_name']]
                
                fig = go.Figure(data=[
                    go.Bar(name='2023', x=top_parties['party_name'], y=top_parties['party_vote_2023'], 
                           marker=dict(color=colors, pattern=dict(shape='/', solidity=0.3))),
                    go.Bar(name='2026', x=top_parties['party_name'], y=top_parties['party_vote_2026'], 
                           marker=dict(color=colors))
                ])
                fig.update_layout(
                    barmode='group',
                    xaxis_tickangle=-45,
                    height=500,
                    font=dict(family='Leelawadee UI')
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("**วิธีคำนวณ:** รวมคะแนนบัญชีรายชื่อของแต่ละพรรค (ลายทาง = 2023, ทึบ = 2026)")
        
        with tab2:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("% การเปลี่ยนแปลง: คะแนน ส.ส.")
                # Use party colors with conditional opacity based on change direction
                colors = [get_party_color(party, alpha=0.8 if change > 0 else 0.5) 
                         for party, change in zip(top_parties['party_name'], top_parties['candidate_pct_change'])]
                fig = go.Figure(go.Bar(
                    x=top_parties['candidate_pct_change'],
                    y=top_parties['party_name'],
                    orientation='h',
                    marker_color=colors
                ))
                fig.update_layout(
                    xaxis_title="Percentage Change (%)",
                    height=500,
                    font=dict(family='Leelawadee UI')
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("% การเปลี่ยนแปลง: บัญชีรายชื่อ")
                # Use party colors with conditional opacity based on change direction
                colors = [get_party_color(party, alpha=0.8 if change > 0 else 0.5) 
                         for party, change in zip(top_parties['party_name'], top_parties['party_pct_change'])]
                fig = go.Figure(go.Bar(
                    x=top_parties['party_pct_change'],
                    y=top_parties['party_name'],
                    orientation='h',
                    marker_color=colors
                ))
                fig.update_layout(
                    xaxis_title="Percentage Change (%)",
                    height=500,
                    font=dict(family='Leelawadee UI')
                )
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("ตารางเปรียบเทียบคะแนนทั้งหมด")
            st.dataframe(
                vote_comparison[['party_name', 'candidate_vote_2023', 'candidate_vote_2026', 
                                'candidate_pct_change', 'party_vote_2023', 'party_vote_2026', 
                                'party_pct_change', 'total_2023', 'total_2026']].style.format({
                    'candidate_vote_2023': '{:,.0f}',
                    'candidate_vote_2026': '{:,.0f}',
                    'candidate_pct_change': '{:.2f}%',
                    'party_vote_2023': '{:,.0f}',
                    'party_vote_2026': '{:,.0f}',
                    'party_pct_change': '{:.2f}%',
                    'total_2023': '{:,.0f}',
                    'total_2026': '{:,.0f}'
                }),
                use_container_width=True
            )
    
    # ========================================================================
    # PAGE 4: SPLIT-TICKET ANALYSIS
    # ========================================================================
    elif page == "🎯 Split-Ticket Analysis":
        st.header("การวิเคราะห์การแบ่งบัตร (Split-Ticket Voting)")
        st.markdown("วิเคราะห์รูปแบบการเลือกคนละพรรคระหว่างผู้สมัคร ส.ส. เขต และบัญชีรายชื่อ")
        
        with st.spinner("Analyzing split-ticket voting patterns..."):
            # Merge data by constituency
            def analyze_split_ticket(candidate_df, party_df, year):
                cand_by_cons = candidate_df.groupby(['prov_id', 'cons_id', 'party_name'])['mp_app_vote'].sum().reset_index()
                party_by_cons = party_df.groupby(['prov_id', 'cons_id', 'party_name'])['party_list_vote'].sum().reset_index()
                merged = cand_by_cons.merge(party_by_cons, on=['prov_id', 'cons_id', 'party_name'], how='outer').fillna(0)
                merged['vote_difference'] = merged['mp_app_vote'] - merged['party_list_vote']
                merged['vote_ratio'] = merged['mp_app_vote'] / merged['party_list_vote'].replace(0, np.nan)
                merged['year'] = year
                return merged
            
            split_2023 = analyze_split_ticket(candidate66, party66, 2023)
            split_2026 = analyze_split_ticket(candidate69, party69, 2026)

            # Identify winners for filtering heatmap
            winners_2023 = identify_winners(candidate66, 'mp_app_vote', 2023, 'candidate')
            winners_2026 = identify_winners(candidate69, 'mp_app_vote', 2026, 'candidate')
            
            # Create filtered datasets for heatmap (only where the party won the district)
            split_2023_winners = split_2023.merge(
                winners_2023[['prov_id', 'cons_id', 'party_name']], 
                on=['prov_id', 'cons_id', 'party_name'], 
                how='inner'
            )
            
            split_2026_winners = split_2026.merge(
                winners_2026[['prov_id', 'cons_id', 'party_name']], 
                on=['prov_id', 'cons_id', 'party_name'], 
                how='inner'
            )
        
        # Select top parties
        top_parties_split = st.multiselect(
            "เลือกพรรคที่ต้องการวิเคราะห์:",
            options=sorted(split_2026['party_name'].unique()),
            default=['ก้าวไกล', 'เพื่อไทย', 'ภูมิใจไทย', 'พลังประชารัฐ', 'ประชาธิปัตย์', 'กล้าธรรม']
        )
        
        if top_parties_split:
            # Create tabs for different visualizations
            tab1, tab2, tab3 = st.tabs([
                "แผนภาพการกระจาย (Scatter Plot)", 
                "แผนภาพความร้อน (Heatmap)", 
                "📊 วิเคราะห์ความสัมพันธ์"
            ])
            
            with tab1:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("รูปแบบการแบ่งบัตร 2023")
                    fig = go.Figure()
                    for party in top_parties_split:
                        party_data = split_2023[split_2023['party_name'] == party]
                        party_color = get_party_color(party, alpha=0.7)
                        fig.add_trace(go.Scatter(
                            x=party_data['party_list_vote'],
                            y=party_data['mp_app_vote'],
                            mode='markers',
                            name=party,
                            marker=dict(size=8, opacity=0.7, color=party_color)
                        ))
                    
                    # Add diagonal line
                    max_val = max(split_2023['party_list_vote'].max(), split_2023['mp_app_vote'].max())
                    fig.add_trace(go.Scatter(
                        x=[0, max_val],
                        y=[0, max_val],
                        mode='lines',
                        name='เส้นคะแนนเท่ากัน',
                        line=dict(color='red', dash='dash', width=2)
                    ))
                    
                    fig.update_layout(
                        xaxis_title="คะแนนบัญชีรายชื่อ",
                        yaxis_title="คะแนนผู้สมัคร ส.ส.",
                        height=500,
                        font=dict(family='Leelawadee UI')
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("**วิธีอ่าน:** จุดที่อยู่เหนือเส้นแดง = ผู้สมัครได้คะแนนมากกว่าพรรค, ใต้เส้น = พรรคได้คะแนนมากกว่า")
                
                with col2:
                    st.subheader("รูปแบบการแบ่งบัตร 2026")
                    fig = go.Figure()
                    for party in top_parties_split:
                        party_data = split_2026[split_2026['party_name'] == party]
                        party_color = get_party_color(party, alpha=0.7)
                        fig.add_trace(go.Scatter(
                            x=party_data['party_list_vote'],
                            y=party_data['mp_app_vote'],
                            mode='markers',
                            name=party,
                            marker=dict(size=8, opacity=0.7, color=party_color)
                        ))
                    
                    # Add diagonal line
                    max_val = max(split_2026['party_list_vote'].max(), split_2026['mp_app_vote'].max())
                    fig.add_trace(go.Scatter(
                        x=[0, max_val],
                        y=[0, max_val],
                        mode='lines',
                        name='เส้นคะแนนเท่ากัน',
                        line=dict(color='red', dash='dash', width=2)
                    ))
                    
                    fig.update_layout(
                        xaxis_title="คะแนนบัญชีรายชื่อ",
                        yaxis_title="คะแนนผู้สมัคร ส.ส.",
                        height=500,
                        font=dict(family='Leelawadee UI')
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("**วิธีอ่าน:** จุดที่อยู่เหนือเส้นแดง = ผู้สมัครได้คะแนนมากกว่าพรรค, ใต้เส้น = พรรคได้คะแนนมากกว่า")

            with tab2:
                st.markdown("แผนภาพความร้อนแสดงรูปแบบการแบ่งบัตร จับคู่ระหว่างพรรคที่ชนะ ส.ส. เขต และบัญชีรายชื่อ")
                
                # Create cross-tabulation: Candidate party (y) vs Party List party (x)
                # This requires merging candidate and party list data at the district level
                def create_split_vote_heatmap(candidate_df, party_df, year, selected_parties):
                    # Get winner by candidate vote for each district
                    cand_winners = candidate_df.groupby(['prov_id', 'cons_id', 'party_name'])['mp_app_vote'].sum().reset_index()
                    cand_winners = cand_winners.sort_values(['prov_id', 'cons_id', 'mp_app_vote'], ascending=[True, True, False])
                    cand_winners = cand_winners.groupby(['prov_id', 'cons_id']).first().reset_index()
                    cand_winners = cand_winners.rename(columns={'party_name': 'candidate_party', 'mp_app_vote': 'cand_votes'})
                    
                    # Get winner by party list vote for each district
                    party_winners = party_df.groupby(['prov_id', 'cons_id', 'party_name'])['party_list_vote'].sum().reset_index()
                    party_winners = party_winners.sort_values(['prov_id', 'cons_id', 'party_list_vote'], ascending=[True, True, False])
                    party_winners = party_winners.groupby(['prov_id', 'cons_id']).first().reset_index()
                    party_winners = party_winners.rename(columns={'party_name': 'partylist_party', 'party_list_vote': 'party_votes'})
                    
                    # Merge to get both winners per district
                    merged = cand_winners.merge(party_winners, on=['prov_id', 'cons_id'], how='inner')
                    
                    # Filter to selected parties
                    if selected_parties:
                        merged = merged[
                            merged['candidate_party'].isin(selected_parties) | 
                            merged['partylist_party'].isin(selected_parties)
                        ]
                    
                    # Create cross-tabulation: count districts for each party combination
                    crosstab = pd.crosstab(
                        merged['candidate_party'],
                        merged['partylist_party'],
                        margins=False
                    )
                    
                    # Ensure all selected parties appear on both axes, even with 0 counts
                    if selected_parties:
                        sorted_parties = sorted(selected_parties)
                        crosstab = crosstab.reindex(index=sorted_parties, columns=sorted_parties, fill_value=0)
                    
                    return crosstab
                
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("แผนภาพความร้อน 2023")
                    crosstab_2023 = create_split_vote_heatmap(candidate66, party66, 2023, top_parties_split)
                    
                    if not crosstab_2023.empty:
                        fig = px.imshow(
                            crosstab_2023,
                            labels=dict(x="บัญชีรายชื่อ (Party List)", y="ส.ส. เขต (Candidate)", color="จำนวนเขต (Districts)"),
                            x=crosstab_2023.columns,
                            y=crosstab_2023.index,
                            color_continuous_scale="YlOrRd",
                            text_auto=True,
                            aspect="auto"
                        )
                        fig.update_layout(
                            height=500,
                            font=dict(family='Leelawadee UI'),
                            xaxis_title="บัญชีรายชื่อ (Party List)",
                            yaxis_title="ส.ส. เขต (Candidate)"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.caption("**วิธีคำนวณ:** นับจำนวนเขตที่พรรคชนะ ส.ส. เขต (แกน Y) และบัญชีรายชื่อ (แกน X) สีเข้ม = คะแนนมาก")
                    else:
                        st.warning("ไม่มีข้อมูลสำหรับปี 2023")

                with col2:
                    st.subheader("แผนภาพความร้อน 2026")
                    crosstab_2026 = create_split_vote_heatmap(candidate69, party69, 2026, top_parties_split)
                    
                    if not crosstab_2026.empty:
                        fig = px.imshow(
                            crosstab_2026,
                            labels=dict(x="บัญชีรายชื่อ (Party List)", y="ส.ส. เขต (Candidate)", color="จำนวนเขต (Districts)"),
                            x=crosstab_2026.columns,
                            y=crosstab_2026.index,
                            color_continuous_scale="YlOrRd",
                            text_auto=True,
                            aspect="auto"
                        )
                        fig.update_layout(
                            height=500,
                            font=dict(family='Leelawadee UI'),
                            xaxis_title="บัญชีรายชื่อ (Party List)",
                            yaxis_title="ส.ส. เขต (Candidate)"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.caption("**วิธีคำนวณ:** นับจำนวนเขตที่พรรคชนะ ส.ส. เขต (แกน Y) และบัญชีรายชื่อ (แกน X) สีเข้ม = คะแนนมาก")
                    else:
                        st.warning("ไม่มีข้อมูลสำหรับปี 2026")
            
            with tab3:
                st.subheader("📊 การเปลี่ยนแปลงรูปแบบการแบ่งบัตร (2023 vs 2026)")

                
                # Prepare data using the new helper functions
                with st.spinner("Calculating correlation metrics..."):
                    corr_split_2023 = prepare_split_data(candidate66, party66, 2023)
                    corr_split_2026 = prepare_split_data(candidate69, party69, 2026)
                    
                    metrics_2023 = calculate_advanced_metrics(corr_split_2023)
                    metrics_2026 = calculate_advanced_metrics(corr_split_2026)
                    
                    # Merge years for comparison
                    comparison = metrics_2023.merge(
                        metrics_2026, 
                        on='party_name', 
                        how='outer', 
                        suffixes=('_23', '_26')
                    )
                
                # Filter to parties in the user's selection if they overlap
                parties_to_plot = [p for p in top_parties_split if p in comparison['party_name'].values]
                
                if parties_to_plot:
                    fig = go.Figure()
                    
                    for party in parties_to_plot:
                        row = comparison[comparison['party_name'] == party].iloc[0]
                        party_color = get_party_color(party)
                        
                        has_23 = pd.notna(row['correlation_r_23']) and pd.notna(row['avg_ratio_23'])
                        has_26 = pd.notna(row['correlation_r_26']) and pd.notna(row['avg_ratio_26'])
                        
                        # Plot 2023 (Ghost Point) - Draw first
                        if has_23:
                            fig.add_trace(go.Scatter(
                                x=[row['correlation_r_23']],
                                y=[row['avg_ratio_23']],
                                mode='markers+text',
                                name=f"{party} (2023)",
                                marker=dict(size=12, color=party_color, opacity=0.3),
                                text=[f"{party} '23"],
                                textposition="top center",
                                textfont=dict(size=9, color=party_color),
                                showlegend=False
                            ))
                        
                        # Plot 2026 (Active Point) - Draw second
                        if has_26:
                            fig.add_trace(go.Scatter(
                                x=[row['correlation_r_26']],
                                y=[row['avg_ratio_26']],
                                mode='markers+text',
                                name=party,
                                marker=dict(size=15, color=party_color, opacity=1.0, 
                                          line=dict(width=2, color='black')),
                                text=[party],
                                textposition="top center",
                                textfont=dict(size=11, color=party_color),
                            ))
                        
                        # Draw Arrow (Evolution) - Draw last so it appears on top
                        if has_23 and has_26:
                            # Arrow line
                            fig.add_trace(go.Scatter(
                                x=[row['correlation_r_23'], row['correlation_r_26']],
                                y=[row['avg_ratio_23'], row['avg_ratio_26']],
                                mode='lines',
                                line=dict(color=party_color, width=2.5, dash='dot'),
                                showlegend=False,
                                hoverinfo='skip'
                            ))
                            
                            # Calculate arrow direction
                            dx = row['correlation_r_26'] - row['correlation_r_23']
                            dy = row['avg_ratio_26'] - row['avg_ratio_23']
                            angle = np.degrees(np.arctan2(dy, dx)) if dx != 0 else 0
                            
                            # Add larger arrowhead at the end point
                            fig.add_trace(go.Scatter(
                                x=[row['correlation_r_26']],
                                y=[row['avg_ratio_26']],
                                mode='markers',
                                marker=dict(
                                    symbol='triangle-right',
                                    size=14,
                                    color=party_color,
                                    angle=angle,
                                    line=dict(width=1, color='black')
                                ),
                                showlegend=False,
                                hoverinfo='skip'
                            ))
                    
                    # Add reference lines
                    # Parity line (ratio = 1.0)
                    fig.add_hline(y=1.0, line_dash="solid", line_color="black", 
                                 line_width=2, opacity=0.8,
                                 annotation_text="Parity Line (Candidate = Party)", 
                                 annotation_position="right")
                    
                    # Unity threshold (correlation = 0.9)
                    fig.add_vline(x=0.9, line_dash="dash", line_color="red", 
                                 opacity=0.5,
                                 annotation_text="Unity Threshold (r=0.9)", 
                                 annotation_position="top")
                    
                    fig.update_layout(
                        xaxis_title="Correlation Coefficient (r)<br>← High Split Voting | Straight Ticket Voting →",
                        yaxis_title="Candidate / Party Vote Ratio",
                        yaxis_type="log",
                        height=700,
                        font=dict(family='Leelawadee UI', size=12),
                        title="Evolution of Split-Ticket Voting (2023 vs 2026)",
                        showlegend=True,
                        legend=dict(
                            yanchor="top",
                            y=0.99,
                            xanchor="left",
                            x=0.01
                        ),
                        hovermode='closest'
                    )
                    
                    # Fix y-axis ticks for better display (no upper limit)
                    fig.update_yaxes(
                        range=[np.log10(0.4), None],  # Set lower limit only, auto upper limit
                        tickvals=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0],
                        ticktext=['0.5x<br>(Party>>Cand)', '0.75x', '1.0x<br>(Parity)', 
                                 '1.25x', '1.5x', '2.0x<br>(Cand>>Party)', '3.0x', '4.0x', '5.0x'],
                        gridcolor='rgba(128, 128, 128, 0.2)'
                    )
                    
                    # Fix x-axis range
                    fig.update_xaxes(
                        range=[0.4, 1.05],
                        gridcolor='rgba(128, 128, 128, 0.2)'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Add interpretive notes
                    st.markdown("""
                    **วิธีอ่านกราฟ:**
                    - **แกน X (Correlation)**: ค่าสูง (→1.0) = ผู้คนเลือกพรรคเดียวกันทั้ง ส.ส. และบัญชีรายชื่อ
                    - **แกน Y (อัตราส่วน)**: อัตราส่วน > 1.0 = ผู้สมัครได้คะแนนมากกว่าพรรค
                    - **ลูกศร**: แสดงการเปลี่ยนแปลงจากปี 2023 (จุดจาง) ไป 2026 (จุดชัด)
                    """)
                else:
                    st.warning("กรุณาเลือกพรรคที่ต้องการวิเคราะห์")
        else:
            st.info("กรุณาเลือกอย่างน้อย 1 พรรคเพื่อดูการวิเคราะห์")
    
    # ========================================================================
    # PAGE 5: BALLOT NUMBER SPILLING EFFECT
    # ========================================================================
    elif page == "🔢 Excess Votes":

        
        with st.spinner("Performing statistical analysis of spillover patterns..."):
            
            # 1. Calculate National Average Vote Share for each Party (Expected Baseline)
            def get_national_vote_shares(party_df):
                """Calculate national vote share for each party as baseline expectation"""
                total_national_votes = party_df['party_list_vote'].sum()
                party_stats = party_df.groupby('party_name')['party_list_vote'].sum().reset_index()
                party_stats['national_share'] = party_stats['party_list_vote'] / total_national_votes
                return party_stats.set_index('party_name')['national_share']

            national_share_2023 = get_national_vote_shares(party66)
            national_share_2026 = get_national_vote_shares(party69)

            # 2. Enhanced Analysis Function with Statistical Testing
            def analyze_spillover_effect_advanced(candidate_df, party_df, national_shares, year):
                """
                Analyze spillover effect with percentage-based metrics and statistical testing
                
                Returns:
                    DataFrame with spillover metrics including:
                    - spillover_rate_pct: excess votes as % of candidate votes (KEY METRIC)
                    - excess_vote_share: excess votes as % of total district votes
                    - statistical significance indicators
                """
                # Prepare Candidate Data (Source of Spillover)
                cand_cols = ['prov_id', 'cons_id', 'candidate_no', 'party_name', 'mp_app_vote']
                candidates = candidate_df[cand_cols].copy()
                
                # Robust cleaning: handle both integer and float-string formats (1, 1.0)
                candidates['candidate_no'] = candidates['candidate_no'].astype(str).str.replace(r'\.0$', '', regex=True)
                
                # Calculate Candidate Rank in District
                candidates['c_rank'] = candidates.groupby(['prov_id', 'cons_id'])['mp_app_vote'].rank(method='first', ascending=False)
                
                candidates = candidates.rename(columns={
                    'party_name': 'candidate_party',
                    'mp_app_vote': 'candidate_votes'
                })
                
                # Prepare Party List Data (Recipient of Spillover)
                party_cols = ['prov_id', 'cons_id', 'party_no', 'party_name', 'party_list_vote']
                partylists = party_df[party_cols].copy()
                
                # Robust cleaning
                partylists['party_no'] = partylists['party_no'].astype(str).str.replace(r'\.0$', '', regex=True)
                
                partylists = partylists.rename(columns={
                    'party_name': 'spillover_party',
                    'party_list_vote': 'spillover_party_votes'
                })
                
                # Merge: Find Party List that has same Number as Candidate
                merged = candidates.merge(
                    partylists,
                    left_on=['prov_id', 'cons_id', 'candidate_no'],
                    right_on=['prov_id', 'cons_id', 'party_no'],
                    how='inner'
                )
                
                # Filter: Different Parties Only (actual spillover)
                merged = merged[merged['candidate_party'] != merged['spillover_party']]
                
                # Filter: Spillover Party Votes must be LOWER than Candidate Votes
                # (to ensure we're looking at smaller parties benefiting from popular candidates)
                merged = merged[merged['spillover_party_votes'] < merged['candidate_votes']]
                
                # Filter: Exclude Top 10 Major Parties from being "Spillover Recipients"
                # (Focus on small parties receiving accidental votes, not major party dynamics)
                top_10_parties = national_shares.sort_values(ascending=False).head(5).index
                merged = merged[~merged['spillover_party'].isin(top_10_parties)]
                
                # Calculate District-Level Statistics
                district_votes = party_df.groupby(['prov_id', 'cons_id'])['party_list_vote'].sum().reset_index()
                district_votes = district_votes.rename(columns={'party_list_vote': 'total_district_votes'})
                
                merged = merged.merge(district_votes, on=['prov_id', 'cons_id'], how='left')
                
                # Calculate Expected Votes for Spillover Party based on National Share
                merged['spillover_party_national_share'] = merged['spillover_party'].map(national_shares).fillna(0)
                merged['expected_votes'] = merged['total_district_votes'] * merged['spillover_party_national_share']
                
                # === KEY METRICS (Percentage-Based) ===
                
                # 1. Spillover Rate: Excess votes as % of candidate votes
                #    This is the PRIMARY metric - measures spillover magnitude relative to source
                merged['excess_votes'] = merged['spillover_party_votes'] - merged['expected_votes']
                merged['spillover_rate_pct'] = (merged['excess_votes'] / merged['candidate_votes']) * 100
                
                # 2. Excess Vote Share: Excess votes as % of total district votes
                #    Measures spillover magnitude relative to district size
                merged['excess_vote_share_pct'] = (merged['excess_votes'] / merged['total_district_votes']) * 100
                
                # 3. Candidate Vote Share: For correlation analysis
                merged['candidate_vote_share_pct'] = (merged['candidate_votes'] / merged['total_district_votes']) * 100
                
                # 4. Actual vs Expected Ratio: Multiplier effect
                merged['actual_expected_ratio'] = merged['spillover_party_votes'] / (merged['expected_votes'] + 1e-9)
                
                merged['year'] = year
                return merged

            # Analyze both years
            spillover_2023 = analyze_spillover_effect_advanced(candidate66, party66, national_share_2023, 2023)
            spillover_2026 = analyze_spillover_effect_advanced(candidate69, party69, national_share_2026, 2026)
            
            # Filter for Top 4 Candidates in each district (Focus on popular candidates for clearer signal)
            spillover_2023_top = spillover_2023#[spillover_2023['c_rank'] <= 4].copy()
            spillover_2026_top = spillover_2026#[spillover_2026['c_rank'] <= 4].copy()

        # ========================================================================
        # VISUALIZATIONS AND DESCRIPTIVE ANALYSIS
        # ========================================================================

        st.header("📊 ผลกระทบจากเลขมงคล: การวิเคราะห์คะแนนส่วนเกิน")
        
        # --- Aggregate by Spillover Party (Lucky Party Recipients) ---
        def aggregate_by_spillover_party(df):
            """Aggregate spillover metrics by spillover party (the lucky recipients)"""
            if len(df) == 0:
                return pd.DataFrame()
            
            # Filter positive spillover only
            df_pos = df[df['excess_votes'] > 0].copy()
            
            if len(df_pos) == 0:
                return pd.DataFrame()
            
            # Get lucky numbers for each party
            lucky_numbers = df_pos.groupby('spillover_party')['candidate_no'].apply(
                lambda x: ', '.join(sorted(set(x.astype(str))))
            ).reset_index()
            lucky_numbers.columns = ['spillover_party', 'lucky_numbers']
            
            # Get party's own ballot numbers
            party_numbers = df_pos.groupby('spillover_party')['party_no'].apply(
                lambda x: ', '.join(sorted(set(x.astype(str))))
            ).reset_index()
            party_numbers.columns = ['spillover_party', 'party_ballot_numbers']
            
            party_stats = df_pos.groupby('spillover_party').agg({
                'excess_votes': 'sum',
                'excess_vote_share_pct': ['mean', 'median', 'std', 'count'],
                'total_district_votes': 'sum'
            }).reset_index()
            
            # Flatten column names
            party_stats.columns = ['spillover_party', 'total_excess_votes',
                                   'mean_excess_share', 'median_excess_share', 
                                   'std_excess_share', 'num_cases', 'total_district_votes']
            
            # Merge lucky numbers and party ballot numbers
            party_stats = party_stats.merge(lucky_numbers, on='spillover_party', how='left')
            party_stats = party_stats.merge(party_numbers, on='spillover_party', how='left')
            
            # Calculate aggregate excess share: total excess votes / total district votes
            party_stats['aggregate_excess_share_pct'] = (party_stats['total_excess_votes'] / 
                                                          party_stats['total_district_votes']) * 100
            
            # Calculate 95% CI for mean excess share
            party_stats['ci_95_lower'] = party_stats.apply(
                lambda row: row['mean_excess_share'] - 1.96 * (row['std_excess_share'] / np.sqrt(row['num_cases']))
                if row['num_cases'] > 1 else row['mean_excess_share'],
                axis=1
            )
            party_stats['ci_95_upper'] = party_stats.apply(
                lambda row: row['mean_excess_share'] + 1.96 * (row['std_excess_share'] / np.sqrt(row['num_cases']))
                if row['num_cases'] > 1 else row['mean_excess_share'],
                axis=1
            )
            
            return party_stats.sort_values('aggregate_excess_share_pct', ascending=False)
        
        # --- Aggregate by Candidate Party (Contribution to Spillover) ---
        def aggregate_by_candidate_party(df):
            """Aggregate by candidate party to show contribution to excess share"""
            if len(df) == 0:
                return pd.DataFrame()
            
            # Filter positive spillover only
            df_pos = df[df['excess_votes'] > 0].copy()
            
            if len(df_pos) == 0:
                return pd.DataFrame()
            
            party_stats = df_pos.groupby('candidate_party').agg({
                'excess_votes': 'sum',
                'total_district_votes': 'sum',
                'excess_vote_share_pct': ['mean', 'std', 'count']
            }).reset_index()
            
            # Flatten column names
            party_stats.columns = ['candidate_party', 'total_excess_votes', 
                                   'total_district_votes', 'mean_excess_share', 'std_excess_share', 'num_cases']
            
            # Calculate aggregate contribution to excess share
            party_stats['contribution_to_excess_share_pct'] = (party_stats['total_excess_votes'] / 
                                                                party_stats['total_district_votes']) * 100
            
            return party_stats.sort_values('contribution_to_excess_share_pct', ascending=False)
        
        # Aggregate by spillover party (lucky parties)
        spillover_party_agg_2023 = aggregate_by_spillover_party(spillover_2023_top)
        spillover_party_agg_2026 = aggregate_by_spillover_party(spillover_2026_top)
        
        # Aggregate by candidate party (contributors)
        candidate_party_agg_2023 = aggregate_by_candidate_party(spillover_2023_top)
        candidate_party_agg_2026 = aggregate_by_candidate_party(spillover_2026_top)
        
        # Create two tabs for the analyses
        tab1, tab2 = st.tabs(["🍀 พรรคเลขมงคล", "📊 ผลกระทบของหมายเลข"])
        
        with tab1:
            # Table: Lucky Parties (Spillover Recipients)
            st.subheader("🍀 พรรคเลขมงคล")
            # merged['spillover_party_votes'] - merged['expected_votes']
            
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### พรรคเลขมงคล 2023")
                if not spillover_party_agg_2023.empty:
                    display_df_2023 = spillover_party_agg_2023[[
                        'spillover_party', 'num_cases', 
                        'mean_excess_share', 'ci_95_lower', 'ci_95_upper',
                        'lucky_numbers', 'party_ballot_numbers'
                    ]].copy()
                    
                    # Create combined mean with CI column
                    display_df_2023['mean_with_ci'] = display_df_2023.apply(
                        lambda row: f"{row['mean_excess_share']:.3f}({row['ci_95_lower']:.3f}-{row['ci_95_upper']:.3f})",
                        axis=1
                    )
                    
                    # Select final columns
                    display_df_2023_final = display_df_2023[[
                        'spillover_party', 'num_cases', 'mean_with_ci', 'lucky_numbers'
                    ]]
                    
                    st.dataframe(
                        display_df_2023_final.style.format({
                            'num_cases': '{:,.0f}'
                        }),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "spillover_party": "Lucky Party",
                            "num_cases": "N",
                            "mean_with_ci": "Mean Excess Share (95% CI)",
                            "lucky_numbers": "Lucky Numbers",
                            "party_ballot_numbers": "Party Ballot Number"
                        }
                    )
                else:
                    st.warning("ไม่มีข้อมูลสำหรับปี 2023")
            
            with col2:
                st.markdown("### พรรคเลขมงคล 2026")
                if not spillover_party_agg_2026.empty:
                    display_df_2026 = spillover_party_agg_2026[[
                        'spillover_party', 'num_cases',
                        'mean_excess_share', 'ci_95_lower', 'ci_95_upper',
                        'lucky_numbers', 'party_ballot_numbers'
                    ]].copy()
                    
                    # Create combined mean with CI column
                    display_df_2026['mean_with_ci'] = display_df_2026.apply(
                        lambda row: f"{row['mean_excess_share']:.3f} ({row['ci_95_lower']:.3f}-{row['ci_95_upper']:.3f})",
                        axis=1
                    )
                    
                    # Select final columns
                    display_df_2026_final = display_df_2026[[
                        'spillover_party', 'num_cases', 'mean_with_ci', 'lucky_numbers'
                    ]]
                    
                    st.dataframe(
                        display_df_2026_final.style.format({
                            'num_cases': '{:,.0f}'
                        }),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "spillover_party": "Lucky Party",
                            "num_cases": "N",
                            "mean_with_ci": "Mean Excess Share (95% CI) %",
                            "lucky_numbers": "Lucky Numbers",
                            "party_ballot_numbers": "Party Ballot Number"
                        }
                    )
                else:
                    st.warning("ไม่มีข้อมูลสำหรับปี 2026")
            st.markdown("""
            **โฟกัสที่ % คะแนนส่วนเกิน**:
            - คะแนนส่วนเกิน = คะแนนบัญชีรายชื่อของเขต - คะแนนคาดการณ์ 
            - (คะแนนคาดการณ์  = ผู้ลงทะเบียนทั้งหมดในเขตนั้น * อัตราส่วนคะแนนบัญชีรายชื่อของพรรคที่ได้ทั้งประเทศ)
            - **Mean Excess Share (%)**: ค่าเฉลี่ย (คะแนนส่วนเกิน / คะแนนรวมทั้งเขต) (พร้อม 95% CI)
            - **Lucky Numbers**: หมายเลข partylist พรรค
            - **N**: จำนวนเขตที่เกิดปรากฎการณ์

            """)

        
        with tab2:
            st.subheader("📊 ผลกระทบของหมายเลขต่อคะแนนเฉลี่ย (%)")
            
            
            # --- Logic: Calculate Average District Vote Share per Party Number ---
            
            def analyze_party_number_effect(df_party, top_10_parties, year_label):
                """
                Calculate average vote share for each party number.
                Excludes top 10 parties.
                """
                # Copied from original logic to ensure consistency
                # Calculate district totals
                district_totals = df_party.groupby(['prov_id', 'cons_id'])['party_list_vote'].sum().reset_index()
                district_totals = district_totals.rename(columns={'party_list_vote': 'total_district_votes'})
                
                # Merge totals
                df = df_party.merge(district_totals, on=['prov_id', 'cons_id'], how='left')
                
                # Calculate % score
                df['pct_score'] = (df['party_list_vote'] / df['total_district_votes']) * 100
                
                # Filter out Top 10
                df_filtered = df[~df['party_name'].isin(top_10_parties)].copy()
                
                # Clean ballot number
                df_filtered['party_no'] = df_filtered['party_no'].astype(str).str.replace(r'\.0$', '', regex=True)
                
                # Aggregate by party_no
                stats = df_filtered.groupby('party_no').agg({
                    'pct_score': 'mean',
                    'prov_id': 'count'  # Count number of districts
                }).reset_index()
                stats.columns = ['ballot_number', 'mean_pct_score', 'n_districts']
                
                # Filter out likely invalid numbers (e.g. '0', 'nan') if they exist, or keep logic simple
                # Assuming basic cleaning is enough.
                # Sort by ballot number numerically if possible
                try:
                    stats['ballot_number_int'] = pd.to_numeric(stats['ballot_number'], errors='coerce')
                    stats = stats.sort_values('ballot_number_int')
                except:
                    stats = stats.sort_values('ballot_number')
                
                return stats

            # Convert Index to list for clean filtering
            top_10_2023 = national_share_2023.sort_values(ascending=False).head(10).index.tolist()
            top_10_2026 = national_share_2026.sort_values(ascending=False).head(10).index.tolist()
            
            stats_2023 = analyze_party_number_effect(party66, top_10_2023, "2023")
            stats_2026 = analyze_party_number_effect(party69, top_10_2026, "2026")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 2023")
                if not stats_2023.empty:
                    # Show Top 15 numbers by Score or just all numbers?
                    # Usually "Impact of Number" implies X axis is number.
                    # Let's show all valid numbers.
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=stats_2023['ballot_number'],
                        y=stats_2023['mean_pct_score'],
                        text=stats_2023['n_districts'],
                        texttemplate='n=%{text}',
                        textposition='outside',
                        marker_color='steelblue',
                        hovertemplate='หมายเลข #%{x}<br>ค่าเฉลี่ย % คะแนน: %{y:.3f}%<br>จำนวนเขต: %{text}<extra></extra>'
                    ))
                    fig.update_layout(
                        title='ค่าเฉลี่ย % คะแนนดิบ ตามหมายเลขพรรค (2023)',
                        xaxis_title='หมายเลขพรรค',
                        yaxis_title='ค่าเฉลี่ย % คะแนน (Raw Score %)',
                        height=500,
                        font=dict(family='Leelawadee UI')
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("ไม่มีข้อมูล (2023)")
            
            with col2:
                st.markdown("### 2026")
                if not stats_2026.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=stats_2026['ballot_number'],
                        y=stats_2026['mean_pct_score'],
                        text=stats_2026['n_districts'],
                        texttemplate='n=%{text}',
                        textposition='outside',
                        marker_color='coral',
                        hovertemplate='หมายเลข #%{x}<br>ค่าเฉลี่ย % คะแนน: %{y:.3f}%<br>จำนวนเขต: %{text}<extra></extra>'
                    ))
                    fig.update_layout(
                        title='ค่าเฉลี่ย % คะแนนดิบ ตามหมายเลขพรรค (2026)',
                        xaxis_title='หมายเลขพรรค',
                        yaxis_title='ค่าเฉลี่ย % คะแนน (Raw Score %)',
                        height=500,
                        font=dict(family='Leelawadee UI')
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("ไม่มีข้อมูล (2026)")
            
            st.markdown("""
            แสดงความสัมพันธ์ระหว่างหมายเลขพรรคกับค่าเฉลี่ย % คะแนนดิบ (Party List Vote Share)
            
            **วิธีการคำนวณ**:
            1. คำนวณ % คะแนนของพรรคในแต่ละเขต (Percent Score)
            2. นำค่า % คะแนนมาหาค่าเฉลี่ยตามหมายเลขพรรค
            3. *ไม่รวมพรรค Top 10 ระดับประเทศ* เพื่อดูผลกระทบกับพรรคขนาดกลาง-เล็ก
            """)
    
    
    # ========================================================================
    # PAGE 6: SPILLOVER CORRELATION ANALYSIS
    # ========================================================================
    elif page == "📉 Spillover Correlation":
        st.header("ความสัมพันธ์ระหว่างคะแนนผู้สมัครกับคะแนนส่วนเกิน")
        st.markdown("""
        วิเคราะห์ความสัมพันธ์ระหว่างความนิยมของผู้สมัครกับคะแนนส่วนเกินที่พรรครายชื่อที่มีเลขเดียวกันได้รับ
        """)
        
        with st.spinner("Performing statistical analysis of spillover patterns..."):
            
            # 1. Calculate National Average Vote Share for each Party (Expected Baseline)
            def get_national_vote_shares(party_df):
                """Calculate national vote share for each party as baseline expectation"""
                total_national_votes = party_df['party_list_vote'].sum()
                party_stats = party_df.groupby('party_name')['party_list_vote'].sum().reset_index()
                party_stats['national_share'] = party_stats['party_list_vote'] / total_national_votes
                return party_stats.set_index('party_name')['national_share']

            national_share_2023 = get_national_vote_shares(party66)
            national_share_2026 = get_national_vote_shares(party69)

            # 2. Enhanced Analysis Function with Statistical Testing
            def analyze_spillover_effect_advanced(candidate_df, party_df, national_shares, year):
                """
                Analyze spillover effect with percentage-based metrics and statistical testing
                
                Returns:
                    DataFrame with spillover metrics including:
                    - spillover_rate_pct: excess votes as % of candidate votes (KEY METRIC)
                    - excess_vote_share: excess votes as % of total district votes
                    - statistical significance indicators
                """
                # Prepare Candidate Data (Source of Spillover)
                cand_cols = ['prov_id', 'cons_id', 'candidate_no', 'party_name', 'mp_app_vote']
                candidates = candidate_df[cand_cols].copy()
                
                # Robust cleaning: handle both integer and float-string formats (1, 1.0)
                candidates['candidate_no'] = candidates['candidate_no'].astype(str).str.replace(r'\.0$', '', regex=True)
                
                # Calculate Candidate Rank in District
                candidates['c_rank'] = candidates.groupby(['prov_id', 'cons_id'])['mp_app_vote'].rank(method='first', ascending=False)
                
                candidates = candidates.rename(columns={
                    'party_name': 'candidate_party',
                    'mp_app_vote': 'candidate_votes'
                })
                
                # Prepare Party List Data (Recipient of Spillover)
                party_cols = ['prov_id', 'cons_id', 'party_no', 'party_name', 'party_list_vote']
                partylists = party_df[party_cols].copy()
                
                # Robust cleaning
                partylists['party_no'] = partylists['party_no'].astype(str).str.replace(r'\.0$', '', regex=True)
                
                partylists = partylists.rename(columns={
                    'party_name': 'spillover_party',
                    'party_list_vote': 'spillover_party_votes'
                })
                
                # Merge: Find Party List that has same Number as Candidate
                merged = candidates.merge(
                    partylists,
                    left_on=['prov_id', 'cons_id', 'candidate_no'],
                    right_on=['prov_id', 'cons_id', 'party_no'],
                    how='inner'
                )
                
                # Filter: Different Parties Only (actual spillover)
                merged = merged[merged['candidate_party'] != merged['spillover_party']]
                
                # Filter: Spillover Party Votes must be LOWER than Candidate Votes
                # (to ensure we're looking at smaller parties benefiting from popular candidates)
                merged = merged[merged['spillover_party_votes'] < merged['candidate_votes']]
                
                # Filter: Exclude Top 10 Major Parties from being "Spillover Recipients"
                # (Focus on small parties receiving accidental votes, not major party dynamics)
                top_10_parties = national_shares.sort_values(ascending=False).head(10).index
                merged = merged[~merged['spillover_party'].isin(top_10_parties)]
                
                # Calculate District-Level Statistics
                district_votes = party_df.groupby(['prov_id', 'cons_id'])['party_list_vote'].sum().reset_index()
                district_votes = district_votes.rename(columns={'party_list_vote': 'total_district_votes'})
                
                merged = merged.merge(district_votes, on=['prov_id', 'cons_id'], how='left')
                
                # Calculate Expected Votes for Spillover Party based on National Share
                merged['spillover_party_national_share'] = merged['spillover_party'].map(national_shares).fillna(0)
                merged['expected_votes'] = merged['total_district_votes'] * merged['spillover_party_national_share']
                
                # === KEY METRICS (Percentage-Based) ===
                
                # 1. Spillover Rate: Excess votes as % of candidate votes
                #    This is the PRIMARY metric - measures spillover magnitude relative to source
                merged['excess_votes'] = merged['spillover_party_votes'] - merged['expected_votes']
                merged['spillover_rate_pct'] = (merged['excess_votes'] / merged['candidate_votes']) * 100
                
                # 2. Excess Vote Share: Excess votes as % of total district votes
                #    Measures spillover magnitude relative to district size
                merged['excess_vote_share_pct'] = (merged['excess_votes'] / merged['total_district_votes']) * 100
                
                # 3. Candidate Vote Share: For correlation analysis
                merged['candidate_vote_share_pct'] = (merged['candidate_votes'] / merged['total_district_votes']) * 100
                
                # 4. Actual vs Expected Ratio: Multiplier effect
                merged['actual_expected_ratio'] = merged['spillover_party_votes'] / (merged['expected_votes'] + 1e-9)
                
                merged['year'] = year
                return merged

            # Analyze both years
            spillover_2023 = analyze_spillover_effect_advanced(candidate66, party66, national_share_2023, 2023)
            spillover_2026 = analyze_spillover_effect_advanced(candidate69, party69, national_share_2026, 2026)
            
            # Filter for Top 4 Candidates in each district (Focus on popular candidates for clearer signal)
            spillover_2023_top = spillover_2023[spillover_2023['c_rank'] <= 4].copy()
            spillover_2026_top = spillover_2026[spillover_2026['c_rank'] <= 4].copy()
        
        # Add party filter for correlation analysis
        all_parties_spillover = sorted(list(set(
            spillover_2023_top['candidate_party'].unique().tolist() + 
            spillover_2026_top['candidate_party'].unique().tolist()
        )))
        
        selected_parties_spillover = st.multiselect(
            "เลือกพรรคที่ต้องการวิเคราะห์:",
            options=all_parties_spillover,
            default=['ก้าวไกล', 'เพื่อไทย', 'ภูมิใจไทย', 'พลังประชารัฐ', 'ประชาธิปัตย์', 'กล้าธรรม'],
            key="spillover_correlation_party_filter"
        )
        
        st.subheader("ความสัมพันธ์: % คะแนนผู้สมัคร vs. % คะแนนส่วนเกิน")
        st.markdown("""
        วิเคราะห์ความสัมพันธ์ระหว่างความนิยมของผู้สมัคร (สัดส่วนคะแนน %) กับคะแนนส่วนเกินที่พรรครายชื่อได้รับ
        
        - **แกน X**: % คะแนนของผู้สมัครในเขต
        - **แกน Y**: Excess Share
            - **Excess Share**: คะแนนส่วนเกิน / คะแนนรวมทั้งเขต
            - คะแนนส่วนเกิน = คะแนนบัญชีรายชื่อของเขต - คะแนนคาดการณ์ 
            - (คะแนนคาดการณ์  = ผู้ลงทะเบียนทั้งหมดในเขตนั้น * อัตราส่วนคะแนนบัญชีรายชื่อของพรรคที่ได้ทั้งประเทศ)
        """)
        
        col1, col2 = st.columns(2)
        
        def plot_spillover_correlation(df, year, selected_parties):
            """Create scatter plot with correlation statistics"""
            if len(df) == 0:
                return None
            
            # Filter positive spillover
            df_pos = df[df['excess_votes'] > 0].copy()
            
            # Apply party filter
            if selected_parties:
                df_pos = df_pos[df_pos['candidate_party'].isin(selected_parties)]
            
            if len(df_pos) == 0:
                return None

            fig = px.scatter(
                df_pos,
                x='candidate_vote_share_pct',
                y='excess_vote_share_pct',
                color='candidate_party',
                color_discrete_map=PARTY_COLORS,
                hover_data=['prov_id', 'cons_id', 'candidate_party', 'spillover_party', 
                           'candidate_no', 'spillover_rate_pct'],
                labels={
                    'candidate_vote_share_pct': 'Candidate Vote Share (%)',
                    'excess_vote_share_pct': 'Spillover Excess Vote Share (%)',
                    'candidate_party': 'Candidate Party'
                },
                opacity=0.6,
                trendline="ols"
            )
            
            # Add zero line
            fig.add_hline(
                y=0, 
                line_dash="dash", 
                line_color="black", 
                opacity=0.5,
                annotation_text="Expected (No Spillover)", 
                annotation_position="right"
            )
            
            fig.update_layout(
                title=f"Spillover Correlation Analysis ({year})",
                height=500,
                font=dict(family='Leelawadee UI'),
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="top",
                    y=1,
                    xanchor="left",
                    x=1.02,
                    bgcolor="rgba(255, 255, 255, 0.8)",
                    bordercolor="rgba(0, 0, 0, 0.2)",
                    borderwidth=1,
                    font=dict(color="black")
                )
            )
            
            return fig
        
        if selected_parties_spillover:
            
            with col1:
                # Filter data for party selection
                spillover_2023_filtered = spillover_2023_top[
                    spillover_2023_top['candidate_party'].isin(selected_parties_spillover)
                ]
                n_2023 = len(spillover_2023_filtered[spillover_2023_filtered['excess_votes'] > 0])
                st.markdown(f"### 2023 (n={n_2023:,})")
                fig_2023 = plot_spillover_correlation(spillover_2023_top, "2023", selected_parties_spillover)
                if fig_2023:
                    st.plotly_chart(fig_2023, use_container_width=True)
                else:
                    st.warning("Insufficient data for correlation analysis")
            
            with col2:
                # Filter data for party selection
                spillover_2026_filtered = spillover_2026_top[
                    spillover_2026_top['candidate_party'].isin(selected_parties_spillover)
                ]
                n_2026 = len(spillover_2026_filtered[spillover_2026_filtered['excess_votes'] > 0])
                st.markdown(f"### 2026 (n={n_2026:,})")
                fig_2026 = plot_spillover_correlation(spillover_2026_top, "2026", selected_parties_spillover)
                if fig_2026:
                    st.plotly_chart(fig_2026, use_container_width=True)
                else:
                    st.warning("ข้อมูลไม่พอสำหรับการวิเคราะห์")
        else:
            st.info("กรุณาเลือกอย่างน้อย 1 พรรค")

    # ========================================================================
    # PAGE 7: SWING VOTE ANALYSIS
    # ========================================================================
    elif page == "🌊 Swing Vote Analysis":
        st.header("🌊 การวิเคราะห์ Swing Vote (ความผันผวนของคะแนน)")
        st.markdown("""
        วิเคราะห์ความผันผวนของคะแนนเสียงระหว่างปี 2023 และ 2026 ด้วย **Jensen-Shannon Divergence (JSD)**
        """)
        
        # Vote type selector
        st.subheader("📊 เลือกประเภทคะแนนสำหรับการวิเคราะห์")
        vote_type = st.selectbox(
            "เลือกวิธีคำนวณ JSD:",
            options=['party_candidate', 'party', 'candidate', 'combined'],
            format_func=lambda x: {
                'party': '📋 คะแนนบัญชีรายชื่ออย่างเดียว',
                'candidate': '🎯 คะแนนผู้สมัคร ส.ส. อย่างเดียว',
                'combined': '🔄 รวมคะแนนทั้งสองแบบ',
                'party_candidate': '📊 แยกคะแนน ส.ส. และบัญชีรายชื่อ'
            }[x],
            help="เลือกประเภทคะแนนสำหรับคำนวณความผันผวน"
        )
        
        # Explanation based on selected vote type
        if vote_type == 'party':
            st.info("**คะแนนบัญชีรายชื่อ**: วิเคราะห์การเปลี่ยนแปลงของคะแนนบัญชีรายชื่อ")
        elif vote_type == 'candidate':
            st.info("**คะแนนผู้สมัคร**: วิเคราะห์การเปลี่ยนแปลงของคะแนนผู้สมัคร ส.ส. เขต")
        elif vote_type == 'combined':
            st.info("**รวมคะแนน**: รวมคะแนนทั้งสองแบบ (ผู้สมัคร + บัญชีรายชื่อ) ของแต่ละพรรค")
        elif vote_type == 'party_candidate':
            st.info("**คะแนนแยกแบบ**: ถือว่าคะแนนผู้สมัครกับบัญชีรายชื่อเป็นคนละมิติ (เช่น ['PTP_ผู้สมัคร', 'PTP_บัญชีรายชื่อ'])")

        
        with st.spinner("Calculating province-level swing metrics..."):
            # Calculate JSD for each province with selected vote type
            province_swing = calculate_province_swing(party66, party69, candidate66, candidate69, vote_type=vote_type)
            
            # Load GeoJSON
            geojson_path = Path(__file__).parent / 'provinces.geojson'
            with open(geojson_path, 'r', encoding='utf-8') as f:
                provinces_geojson = json.load(f)
            
            # Create mapping from province_id to pro_code and pro_th (Thai name)
            province_swing['pro_code'] = province_swing['province_id'].astype(str)
            
            # Extract province Thai names from GeoJSON
            province_name_map = {}
            for feature in provinces_geojson['features']:
                pro_code = feature['properties']['pro_code']
                pro_th = feature['properties']['pro_th']
                province_name_map[pro_code] = pro_th
            
            # Add Thai names to province_swing
            province_swing['province_name'] = province_swing['pro_code'].map(province_name_map)
        

        # Choropleth Map
        st.subheader("🗺️ แผนที่ความผันผวนระดับจังหวัด")
        st.markdown("จังหวัดที่มีสีเข้ม = คะแนนผันผวนมาก")
        
        # Create choropleth map using Plotly
        fig = px.choropleth(
            province_swing,
            geojson=provinces_geojson,
            locations='pro_code',
            featureidkey='properties.pro_code',
            color='jsd_value',
            color_continuous_scale='YlOrRd',
            range_color=[0, province_swing['jsd_value'].max()],
            labels={'jsd_value': 'JSD Value'},
            hover_data={
                'pro_code': False,  # Hide province code
                'province_name': True,  # Show Thai province name
                'jsd_value': ':.4f',
                'total_votes_2023': ':,.0f',
                'total_votes_2026': ':,.0f'
            }
        )
        
        fig.update_geos(
            fitbounds="locations",
            visible=False,
            projection_type="mercator"
        )
        
        fig.update_layout(
            title="Province Swingness Map (JSD Metric)",
            height=700,
            margin={"r":0,"t":40,"l":0,"b":0},
            font=dict(family='Leelawadee UI', size=12)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Top Swing Provinces Table
        st.subheader("🔝 จังหวัดที่มีคะแนนผันผวนมาก/น้อยที่สุด")
        st.markdown("เรียงตาม JSD (ค่าสูงสุดก่อน)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 10 จังหวัดที่ผันผวนที่สุด")
            top_swing = province_swing.nlargest(10, 'jsd_value').copy()
            top_swing['vote_change'] = top_swing['total_votes_2026'] - top_swing['total_votes_2023']
            top_swing['vote_change_pct'] = (top_swing['vote_change'] / top_swing['total_votes_2023']) * 100
            
            display_top = top_swing[['province_name', 'jsd_value']].copy()
            
            st.dataframe(
                display_top.style.format({
                    'jsd_value': '{:.4f}'
                }),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "province_name": "Province",
                    "jsd_value": "JSD Value"
                }
            )
        
        with col2:
            st.markdown("### 10 จังหวัดที่เสถียรที่สุด")
            bottom_swing = province_swing.nsmallest(10, 'jsd_value').copy()
            bottom_swing['vote_change'] = bottom_swing['total_votes_2026'] - bottom_swing['total_votes_2023']
            bottom_swing['vote_change_pct'] = (bottom_swing['vote_change'] / bottom_swing['total_votes_2023']) * 100
            
            display_bottom = bottom_swing[['province_name', 'jsd_value']].copy()
            
            st.dataframe(
                display_bottom.style.format({
                    'jsd_value': '{:.4f}'
                }),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "province_name": "Province",
                    "jsd_value": "JSD Value"
                }
            )



if __name__ == "__main__":
    main()
