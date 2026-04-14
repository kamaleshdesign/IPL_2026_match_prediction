"""
IPL Match Winner Prediction — Improved Training Script v2
Key improvements over v1:
  1. Merges 2026 current season results into training data
  2. Home advantage feature
  3. Rolling recent form (last 5 matches per team)
  4. Actual toss data used (not assumed)
  5. Season recency weighting
"""

import pandas as pd
import numpy as np
import os
import warnings
import traceback
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not available, skipping.")

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    print("LightGBM not available, skipping.")

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

for folder in ['models/model', 'models/preprocess', 'models/mappings', 'models/stats']:
    os.makedirs(os.path.join(DATA_DIR, folder), exist_ok=True)

# ─── Team name normalisation ──────────────────────────────────────────────────
team_name_mapping = {
    'Delhi Daredevils':            'Delhi Capitals',
    'Kings XI Punjab':             'Punjab Kings',
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Rising Pune Supergiants':     'Rising Pune Supergiant',
    'Gujarat Lions':               'Gujarat Titans',
}
defunct_teams = ['Deccan Chargers', 'Kochi Tuskers Kerala', 'Rising Pune Supergiant', 'Pune Warriors']

# ─── Venue normalisation ──────────────────────────────────────────────────────
venue_mapping = {
    'M.Chinnaswamy Stadium':                                                     'M Chinnaswamy Stadium',
    'M Chinnaswamy Stadium, Bengaluru':                                          'M Chinnaswamy Stadium',
    'MA Chidambaram Stadium, Chepauk':                                           'MA Chidambaram Stadium',
    'MA Chidambaram Stadium, Chepauk, Chennai':                                  'MA Chidambaram Stadium',
    'Feroz Shah Kotla':                                                          'Arun Jaitley Stadium',
    'Arun Jaitley Stadium, Delhi':                                               'Arun Jaitley Stadium',
    'Rajiv Gandhi International Stadium, Uppal':                                 'Rajiv Gandhi International Stadium',
    'Rajiv Gandhi International Stadium, Uppal, Hyderabad':                     'Rajiv Gandhi International Stadium',
    'Wankhede Stadium, Mumbai':                                                  'Wankhede Stadium',
    'Eden Gardens, Kolkata':                                                     'Eden Gardens',
    'Sawai Mansingh Stadium, Jaipur':                                            'Sawai Mansingh Stadium',
    'Dr DY Patil Sports Academy, Mumbai':                                        'Dr DY Patil Sports Academy',
    'Brabourne Stadium, Mumbai':                                                 'Brabourne Stadium',
    'Punjab Cricket Association Stadium, Mohali':                                'IS Bindra Stadium',
    'Punjab Cricket Association IS Bindra Stadium, Mohali':                     'IS Bindra Stadium',
    'Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh':         'IS Bindra Stadium',
    'Punjab Cricket Association IS Bindra Stadium':                              'IS Bindra Stadium',
    'Sardar Patel Stadium, Motera':                                              'Narendra Modi Stadium',
    'Narendra Modi Stadium, Ahmedabad':                                          'Narendra Modi Stadium',
    'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow':   'Ekana Cricket Stadium',
    'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium, Visakhapatnam':      'ACA-VDCA Cricket Stadium',
    'Himachal Pradesh Cricket Association Stadium, Dharamsala':                 'HPCA Stadium',
    'HPCA Stadium':                                                              'HPCA Stadium',
    'Maharashtra Cricket Association Stadium, Pune':                            'MCA Stadium',
    'Maharashtra Cricket Association Stadium':                                   'MCA Stadium',
    'Sheikh Zayed Stadium':                                                      'Zayed Cricket Stadium, Abu Dhabi',
    'Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh':  'Maharaja Yadavindra Singh International Cricket Stadium',
    'Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur':       'Maharaja Yadavindra Singh International Cricket Stadium',
    'Barsapara Cricket Stadium, Guwahati':                                       'Barsapara Cricket Stadium',
    'Ekana Cricket Stadium, Lucknow':                                            'Ekana Cricket Stadium',
    'New PCA Cricket Stadium, Mullanpur':                                        'IS Bindra Stadium',
}

PITCH_ARCHETYPES = {
    'MA Chidambaram Stadium': 'Spin-Friendly',
    'Arun Jaitley Stadium': 'Spin-Friendly',
    'Ekana Cricket Stadium': 'Spin-Friendly',
    'Eden Gardens': 'Batting-Paradise',
    'M Chinnaswamy Stadium': 'Batting-Paradise',
    'Wankhede Stadium': 'Batting-Paradise',
    'Barsapara Cricket Stadium': 'Batting-Paradise',
    'Brabourne Stadium': 'Batting-Paradise',
    'MCA Stadium': 'Batting-Paradise',
    'Narendra Modi Stadium': 'Balanced',
    'Rajiv Gandhi International Stadium': 'Balanced',
    'Sawai Mansingh Stadium': 'Balanced',
    'ACA-VDCA Cricket Stadium': 'Balanced',
    'Maharaja Yadavindra Singh International Cricket Stadium': 'Pace-Friendly',
    'HPCA Stadium': 'Pace-Friendly',
    'IS Bindra Stadium': 'Pace-Friendly',
    'Dr DY Patil Sports Academy': 'Pace-Friendly',
}

HIGH_TOSS_IMPACT_VENUES = {
    'Dubai International Cricket Stadium', 'Sharjah Cricket Stadium',
    'Zayed Cricket Stadium, Abu Dhabi', 'Wankhede Stadium',
    'MA Chidambaram Stadium', 'Eden Gardens', 'Rajiv Gandhi International Stadium',
    'M Chinnaswamy Stadium', 'Brabourne Stadium', 'Dr DY Patil Sports Academy',
    'Narendra Modi Stadium', 'Ekana Cricket Stadium',
}

def clean_teams(df):
    for col in ['team1', 'team2', 'toss_winner', 'winner']:
        if col in df.columns:
            df[col] = df[col].replace(team_name_mapping)
    return df

def clean_venues(df):
    df['venue'] = df['venue'].replace(venue_mapping)
    return df

def remove_defunct(df):
    df = df[~df['team1'].isin(defunct_teams)]
    df = df[~df['team2'].isin(defunct_teams)]
    df = df[~df['winner'].isin(defunct_teams)]
    return df.dropna(subset=['winner']).reset_index(drop=True)

# ─── Load historical data ─────────────────────────────────────────────────────
hist_path = os.path.join(DATA_DIR, 'raw', 'ipl_matches_cricsheet.csv')
hist = pd.read_csv(hist_path)
hist = clean_teams(hist)
hist = clean_venues(hist)
hist = remove_defunct(hist)
hist['is_2026'] = 0
print(f"Historical matches (pre-2026): {len(hist)}")

# ─── Load & merge 2026 current season data ───────────────────────────────────
curr_path = os.path.join(DATA_DIR, 'external', 'ipl_current_season_cricsheet.csv')
curr = pd.read_csv(curr_path)
curr = clean_teams(curr)
curr = clean_venues(curr)
curr = remove_defunct(curr)
curr['is_2026'] = 1
print(f"2026 season matches: {len(curr)}")

# Align columns before concat
for col in hist.columns:
    if col not in curr.columns:
        curr[col] = np.nan
for col in curr.columns:
    if col not in hist.columns:
        hist[col] = np.nan

data = pd.concat([hist, curr], ignore_index=True)
data = data.drop(columns=['city'], errors='ignore')
print(f"Combined dataset: {len(data)} matches")

# ─── Canonical team ordering (alphabetical within each row) ──────────────────
# Track home team BEFORE swap
data['home_team'] = data['team1'].copy()   # team1 in CSV ≈ match host

swap_mask = data['team1'] > data['team2']
data.loc[swap_mask, ['team1', 'team2']] = data.loc[swap_mask, ['team2', 'team1']].values

# ─── Top venues ───────────────────────────────────────────────────────────────
top_venues = data['venue'].value_counts().nlargest(20).index
data['venue'] = data['venue'].apply(lambda x: x if x in top_venues else 'Other')

# ─── Toss features ───────────────────────────────────────────────────────────
data['toss_decision']       = data['toss_decision'].map({'bat': 0, 'field': 1}).fillna(0)
data['toss_win_team1']      = (data['toss_winner'] == data['team1']).astype(int)
data['team1_batting_first'] = (
    ((data['toss_winner'] == data['team1']) & (data['toss_decision'] == 0)) |
    ((data['toss_winner'] == data['team2']) & (data['toss_decision'] == 1))
).astype(int)
data['toss_matters']             = data['venue'].isin(HIGH_TOSS_IMPACT_VENUES).astype(int)
data['effective_toss_advantage'] = data['toss_win_team1'] * data['toss_matters']

# ─── Pitch Archetype Features ─────────────────────────────────────────────────
def add_pitch_features(df):
    pt = df['venue'].apply(lambda x: PITCH_ARCHETYPES.get(x, 'Balanced'))
    df['pitch_spin_friendly'] = (pt == 'Spin-Friendly').astype(int)
    df['pitch_bat_paradise']  = (pt == 'Batting-Paradise').astype(int)
    df['pitch_pace_friendly'] = (pt == 'Pace-Friendly').astype(int)
    return df

data = add_pitch_features(data)

# ─── Home advantage feature ───────────────────────────────────────────────────
data['team1_is_home'] = (data['home_team'] == data['team1']).astype(int)

# ─── Season recency weight (Exponential Decay) ───────────────────────────────
if 'season' in data.columns:
    data['season'] = pd.to_numeric(data['season'], errors='coerce').fillna(2020)
    max_season = data['season'].max()
    # Exponential decay to gently fade historical matches. 2026=1.0, 2025=0.67, 2024=0.45
    data['season_weight'] = np.exp(-(max_season - data['season']) * 0.4)
    # Emphasise current season patterns heavily
    data.loc[data['is_2026'] == 1, 'season_weight'] = 2.0
else:
    data['season_weight'] = 1
    data.loc[data['is_2026'] == 1, 'season_weight'] = 2.0

# ─── Train / test split BEFORE computing leak-prone stats ─────────────────────
# Keep all 2026 matches in train to maximise info
mask_2026    = data['is_2026'] == 1
non_2026_idx = data[~mask_2026].index.tolist()
train_non2026, test_non2026 = train_test_split(non_2026_idx, test_size=0.2, random_state=42)
train_idx    = list(train_non2026) + list(data[mask_2026].index)
test_idx     = list(test_non2026)

train_mask = data.index.isin(train_idx)
train_data = data[train_mask].copy()
print(f"\nTrain samples: {train_mask.sum()} | Test samples: {(~train_mask).sum()}")

# ─── Overall team win rate (training set only) ────────────────────────────────
total_wins    = train_data.groupby('winner').size()
total_matches = (train_data.groupby('team1').size()
                 .add(train_data.groupby('team2').size(), fill_value=0))
team_win_rate = (total_wins / total_matches).fillna(0)

data['strength_diff'] = (
    data['team1'].map(team_win_rate).fillna(0) -
    data['team2'].map(team_win_rate).fillna(0)
)

# ─── Rolling recent form: last 5 matches per team (chronological) ─────────────
if 'season' in data.columns:
    data_sorted = data.sort_values(['season', 'is_2026']).copy()
else:
    data_sorted = data.copy()

def compute_rolling_form(df, n=5):
    """For each match row, compute win-rate of team1 & team2 in their last n matches."""
    all_rows = []
    for _, match in df.iterrows():
        t1, t2 = match['team1'], match['team2']
        # Matches played by t1 before this one (use index position as proxy for order)
        t1_hist = df.loc[:match.name]
        t2_hist = df.loc[:match.name]

        t1_matches = t1_hist[((t1_hist['team1'] == t1) | (t1_hist['team2'] == t1))].iloc[:-1].tail(n)
        t2_matches = t2_hist[((t2_hist['team1'] == t2) | (t2_hist['team2'] == t2))].iloc[:-1].tail(n)

        t1_form = (t1_matches['winner'] == t1).mean() if len(t1_matches) > 0 else 0.5
        t2_form = (t2_matches['winner'] == t2).mean() if len(t2_matches) > 0 else 0.5
        all_rows.append({'idx': match.name, 'team1_recent_form': t1_form, 'team2_recent_form': t2_form})
    return pd.DataFrame(all_rows).set_index('idx')

print("Computing rolling form (last 5 matches per team)...")
form_df = compute_rolling_form(data_sorted)
data = data.join(form_df[['team1_recent_form', 'team2_recent_form']])
data['team1_recent_form'] = data['team1_recent_form'].fillna(0.5)
data['team2_recent_form'] = data['team2_recent_form'].fillna(0.5)
# Note: team1_form / team2_form will be set from actual 2026 W/L rates below

# ─── Elo ratings (computed BEFORE each match — zero data leakage) ─────────────
def compute_elo(df, k=40, initial=1500):
    """Dynamic Elo ratings. Records pre-match Elo so there is no target leakage."""
    elo     = {}
    records = []
    for idx, row in df.iterrows():
        t1, t2 = row['team1'], row['team2']
        r1 = elo.get(t1, initial)
        r2 = elo.get(t2, initial)
        e1 = 1 / (1 + 10 ** ((r2 - r1) / 400))
        e2 = 1 - e1
        # Record elo BEFORE the match outcome is known
        records.append({'idx': idx, 'team1_elo': r1, 'team2_elo': r2, 'elo_diff': r1 - r2})
        w  = row['winner']
        s1 = 1.0 if w == t1 else (0.0 if w == t2 else 0.5)   # 0.5 for NO_RESULT
        s2 = 1.0 - s1
        elo[t1] = r1 + k * (s1 - e1)
        elo[t2] = r2 + k * (s2 - e2)
    return pd.DataFrame(records).set_index('idx'), elo

print("Computing Elo ratings...")
elo_df, final_elo = compute_elo(data_sorted)
data = data.join(elo_df[['team1_elo', 'team2_elo', 'elo_diff']])
data['team1_elo'] = data['team1_elo'].fillna(1500)
data['team2_elo'] = data['team2_elo'].fillna(1500)
data['elo_diff']  = data['elo_diff'].fillna(0)
joblib.dump(final_elo, os.path.join(MODELS_DIR, 'stats', 'elo_ratings.pkl'))
top_elo = sorted(final_elo.items(), key=lambda x: -x[1])[:5]
print(f"\u2705 Elo saved. Top-5: { {k: round(v) for k, v in top_elo} }")

# ─── Head-to-head win rate ────────────────────────────────────────────────────
h2h_wins  = train_data.groupby(['team1', 'team2', 'winner']).size().unstack(fill_value=0)
h2h_total = train_data.groupby(['team1', 'team2']).size()

def get_h2h_win_rate(row):
    key = (row['team1'], row['team2'])
    if key in h2h_total.index and row['team1'] in h2h_wins.columns:
        wins  = h2h_wins.loc[key, row['team1']] if key in h2h_wins.index else 0
        total = h2h_total[key]
        return wins / total if total > 0 else 0.5
    return 0.5

data['h2h_win_rate_team1'] = data.apply(get_h2h_win_rate, axis=1)

# ─── Venue win rates ──────────────────────────────────────────────────────────
venue_wins  = train_data.groupby(['venue', 'winner']).size().unstack(fill_value=0)
venue_total = train_data.groupby('venue').size()

def get_venue_win_rate(team, venue):
    if venue in venue_total.index and team in venue_wins.columns:
        wins  = venue_wins.loc[venue, team] if venue in venue_wins.index else 0
        total = venue_total[venue]
        return wins / total if total > 0 else 0.5
    return 0.5

data['team1_venue_win_rate'] = data.apply(lambda r: get_venue_win_rate(r['team1'], r['venue']), axis=1)
data['team2_venue_win_rate'] = data.apply(lambda r: get_venue_win_rate(r['team2'], r['venue']), axis=1)

# ─── Context win probability ──────────────────────────────────────────────────
data['match_context'] = (
    data['team1'].astype(str) + '_' + data['team2'].astype(str) + '_' +
    data['venue'].astype(str) + '_' + data['toss_winner'].astype(str)
)
_train_ctx = train_data.assign(
    match_context=(
        train_data['team1'].astype(str) + '_' + train_data['team2'].astype(str) + '_' +
        train_data['venue'].astype(str) + '_' + train_data['toss_winner'].astype(str)
    )
)
ctx_wins    = _train_ctx.groupby(['match_context', 'winner']).size().unstack(fill_value=0)
ctx_matches = _train_ctx.groupby('match_context').size()

def get_context_win_rate(row, team_col):
    ctx, team = row['match_context'], row[team_col]
    if ctx in ctx_wins.index and team in ctx_wins.columns:
        return ctx_wins.loc[ctx, team] / ctx_matches[ctx]
    return 0.5

data['team1_context_win_prob'] = data.apply(lambda r: get_context_win_rate(r, 'team1'), axis=1)
data = data.drop(columns=['match_context'])

# ─── Save latest form per team (actual 2026 W/L rates) ───────────────────────
curr_raw = pd.read_csv(os.path.join(DATA_DIR, 'external', 'ipl_current_season_cricsheet.csv'))
curr_raw = clean_teams(curr_raw)
all_teams_2026 = sorted(set(curr_raw['team1'].tolist() + curr_raw['team2'].tolist()))
latest_form_dict = {}
for t in all_teams_2026:
    played = curr_raw[(curr_raw['team1']==t)|(curr_raw['team2']==t)]
    played = played[played['winner'] != 'NO_RESULT']   # exclude abandoned
    wins   = (played['winner']==t).sum()
    latest_form_dict[t] = wins / len(played) if len(played) > 0 else 0.5
latest_form = pd.Series(latest_form_dict)
# Fallback for any team not in 2026
for team in team_win_rate.index:
    if team not in latest_form:
        latest_form[team] = team_win_rate[team]

joblib.dump(latest_form, os.path.join(MODELS_DIR, 'stats', 'current_season_form.pkl'))
print(f"\n2026 actual form saved for {len(latest_form)} teams:")
for t, f in latest_form.sort_values(ascending=False).items():
    print(f"  {t:<45} {f:.3f}")

# ─── Points table features (NRR, win%, league rank) ──────────────────────────
pts_path = os.path.join(DATA_DIR, 'processed', 'points_table.csv')
pts_features = {}   # team -> {nrr, win_pct, pts_rank}
if os.path.exists(pts_path):
    pts_df = pd.read_csv(pts_path)
    # Normalise NRR (may contain unicode minus sign)
    pts_df['nrr'] = pts_df['nrr'].astype(str).str.replace('\u2212', '-').astype(float)
    pts_df['matches'] = pd.to_numeric(pts_df['matches'], errors='coerce').fillna(1)
    pts_df['wins']    = pd.to_numeric(pts_df['wins'],    errors='coerce').fillna(0)
    pts_df['win_pct'] = pts_df['wins'] / pts_df['matches']
    n_teams = len(pts_df)
    for _, pr in pts_df.iterrows():
        pts_features[pr['team']] = {
            'nrr':      float(pr['nrr']),
            'win_pct':  float(pr['win_pct']),
            'pts_rank': 1.0 - (float(pr['position']) - 1) / max(n_teams - 1, 1),  # 1=top, 0=bottom
        }
    print(f"\n✅ Points table features loaded for {len(pts_features)} teams.")
else:
    print("⚠️  points_table.csv not found — skipping points features.")

joblib.dump(pts_features, os.path.join(MODELS_DIR, 'stats', 'points_features.pkl'))

# Add points features to dataset
def get_pts(team, field, default=0.0):
    return pts_features.get(team, {}).get(field, default)

data['team1_nrr']      = data['team1'].map(lambda t: get_pts(decode.get(t, t) if isinstance(t, int) else t, 'nrr',      0.0))
data['team2_nrr']      = data['team2'].map(lambda t: get_pts(decode.get(t, t) if isinstance(t, int) else t, 'nrr',      0.0))
data['team1_win_pct']  = data['team1'].map(lambda t: get_pts(decode.get(t, t) if isinstance(t, int) else t, 'win_pct',  0.5))
data['team2_win_pct']  = data['team2'].map(lambda t: get_pts(decode.get(t, t) if isinstance(t, int) else t, 'win_pct',  0.5))
data['team1_pts_rank'] = data['team1'].map(lambda t: get_pts(decode.get(t, t) if isinstance(t, int) else t, 'pts_rank', 0.5))
data['team2_pts_rank'] = data['team2'].map(lambda t: get_pts(decode.get(t, t) if isinstance(t, int) else t, 'pts_rank', 0.5))
data['nrr_diff']       = data['team1_nrr']  - data['team2_nrr']
data['pts_rank_diff']  = data['team1_pts_rank'] - data['team2_pts_rank']

# ─── Toss preference per venue (historical: bat or field?) ───────────────────
toss_pref = train_data.groupby('venue')['toss_decision'].mean()   # 0=bat,1=field
# 1 = almost always field, 0 = almost always bat
# Save for use in predict_winners.py
joblib.dump(toss_pref, os.path.join(MODELS_DIR, 'stats', 'venue_toss_preference.pkl'))
print(f"\n✅ Venue toss preference saved for {len(toss_pref)} venues.")

# ─── 2026 form on the full dataset ───────────────────────────────────────────
data['team1_form'] = data['team1_recent_form'].fillna(0.5)
data['team2_form'] = data['team2_recent_form'].fillna(0.5)
data['form_diff']  = data['team1_form'] - data['team2_form']
data['pts_diff']   = data['team1_win_pct'] - data['team2_win_pct']

# ─── Encode teams ─────────────────────────────────────────────────────────────
team_categories = sorted(set(data['team1'].tolist() + data['team2'].tolist()))
encode = {team: idx for idx, team in enumerate(team_categories)}

for col in ['team1', 'team2', 'toss_winner']:
    data[col] = data[col].map(encode).fillna(-1).astype(int)

data['winner_encoded'] = data['winner'].map(encode)
data = data[data['winner_encoded'] >= 0].copy()
# Convert target to binary: 1 if team1 wins, 0 if team2 wins (or others)
data['target']      = (data['winner_encoded'] == data['team1']).astype(int)
data['is_2026_flag'] = data['is_2026'].fillna(0).astype(int)   # preserve before drop
data = data.drop(columns=['winner', 'winner_encoded', 'home_team', 'is_2026',
                           'team1_recent_form', 'team2_recent_form',
                           'team1_nrr', 'team2_nrr',
                           'team1_win_pct', 'team2_win_pct',
                           'team1_pts_rank', 'team2_pts_rank'], errors='ignore')

# Encode venue (kept for backwards compatibility but not passed to X)
label_encoders = {}
le = LabelEncoder()
data['venue'] = le.fit_transform(data['venue'].astype(str))
label_encoders['venue'] = le

# Drop non-feature columns
drop_cols = ['win_by_runs', 'win_by_wickets', 'date', 'season',
             'season_weight']
data = data.drop(columns=[c for c in drop_cols if c in data.columns], errors='ignore')
data = data.dropna().reset_index(drop=True)

print(f"\nFinal dataset shape: {data.shape}")

# ─── Features / target ────────────────────────────────────────────────────────
# Exclude categorical IDs and raw labels entirely so the model relies purely on stats
exclude_from_features = ['target', 'is_2026_flag', 'team1', 'team2', 'venue', 'toss_winner']
X = data.drop(columns=[c for c in exclude_from_features if c in data.columns], errors='ignore')
y = data['target'].astype(int)
print(f"Features ({len(X.columns)}): {list(X.columns)}")

# Rebuild train/test split on the clean zero-based index
# Keep all 2026 rows in train; split non-2026 rows 80/20
non2026_mask = ~data.index.isin([])   # all rows
# Use is_2026 column if it survived, otherwise assume everything is historical
if 'is_2026_flag' in data.columns:
    is_2026_rows  = data[data['is_2026_flag'] == 1].index.tolist()
    non2026_rows  = data[data['is_2026_flag'] == 0].index.tolist()
else:
    # Fall back: last N rows are 2026 (curr had 16 rows)
    n_curr = min(16, len(data))
    is_2026_rows  = list(range(len(data) - n_curr, len(data)))
    non2026_rows  = list(range(len(data) - n_curr))

from sklearn.model_selection import train_test_split as _tts
if len(non2026_rows) > 1:
    tr_non2026, te_non2026 = _tts(non2026_rows, test_size=0.2, random_state=42)
else:
    tr_non2026, te_non2026 = non2026_rows, []

train_rows = sorted(tr_non2026 + is_2026_rows)
test_rows  = sorted(te_non2026)

X_train, y_train = X.iloc[train_rows], y.iloc[train_rows]
X_test,  y_test  = X.iloc[test_rows],  y.iloc[test_rows]

print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")

# ─── Model training with RandomizedSearchCV ───────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

algorithms = {
    'Logistic Regression': {
        "model":  Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(solver='saga', max_iter=5000))]),
        "params": {"clf__penalty": ['l1', 'l2'], "clf__C": [0.01, 0.1, 1, 10]},
    },
    'Random Forest': {
        "model":  Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(random_state=42))]),
        "params": {"clf__n_estimators": [200, 300, 400], "clf__max_features": ["sqrt", "log2"],
                   "clf__max_depth": [None, 10, 20], "clf__min_samples_split": [2, 5]},
    },
    'Gradient Boost': {
        "model":  Pipeline([('scaler', StandardScaler()), ('clf', GradientBoostingClassifier(random_state=42))]),
        "params": {"clf__learning_rate": [0.05, 0.1, 0.2], "clf__n_estimators": [100, 200, 300],
                   "clf__max_depth": [3, 5], "clf__subsample": [0.8, 1.0]},
    },
}
if HAS_XGB:
    algorithms['XGBoost'] = {
        "model":  Pipeline([('scaler', StandardScaler()),
                            ('clf', XGBClassifier(eval_metric='mlogloss', use_label_encoder=False, random_state=42))]),
        "params": {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [3, 5, 7],
                   "clf__learning_rate": [0.01, 0.05, 0.1], "clf__subsample": [0.7, 0.8, 1.0],
                   "clf__colsample_bytree": [0.7, 0.9, 1.0]},
    }
if HAS_LGBM:
    algorithms['LightGBM'] = {
        "model":  Pipeline([('scaler', StandardScaler()),
                            ('clf', LGBMClassifier(random_state=42, verbose=-1))]),
        "params": {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [3, 5, 7, -1],
                   "clf__learning_rate": [0.01, 0.05, 0.1], "clf__num_leaves": [20, 31, 50],
                   "clf__subsample": [0.7, 0.8, 1.0]},
    }

# Sample weights for training (aligned to X_train rows)
train_weights = data.loc[X_train.index, 'season_weight'].values if 'season_weight' in data.columns else None

prediction_models = {}
for name, cfg in algorithms.items():
    print(f"\nTraining: {name} ...")
    try:
        rscv = RandomizedSearchCV(cfg["model"], cfg["params"], cv=cv,
                                  n_iter=20, n_jobs=-1, random_state=42, scoring='accuracy', verbose=0)
        # Pass sample weights so 2026 matches are heavily emphasised
        fit_params = {}
        if train_weights is not None:
            try:
                fit_params['clf__sample_weight'] = train_weights
                rscv.fit(X_train, y_train, **fit_params)
            except TypeError:
                # Some pipelines don't support sample_weight — fit without it
                rscv.fit(X_train, y_train)
        else:
            rscv.fit(X_train, y_train)
        prediction_models[name] = rscv
        print(f"  CV Score = {rscv.best_score_:.4f}")
    except Exception as e:
        print(f"  Error: {e}")
        traceback.print_exc()

# ─── Test results ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TEST SET RESULTS")
print("=" * 60)
results = []
for name, mdl in prediction_models.items():
    acc    = mdl.score(X_test, y_test)
    y_pred = mdl.predict(X_test)
    rpt    = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    results.append({"Model": name, "Test Acc": round(acc, 4),
                    "Precision": round(rpt["weighted avg"]["precision"], 4),
                    "F1": round(rpt["weighted avg"]["f1-score"], 4)})

res_df = pd.DataFrame(results).sort_values("Test Acc", ascending=False)
print(res_df.to_string(index=False))

best_name  = res_df.iloc[0]["Model"]
best_model = prediction_models[best_name]
print(f"\n✅ Best Model: {best_name}  |  Test Accuracy: {res_df.iloc[0]['Test Acc']:.4f}")

# Build top-3 ensemble (ranked by CV score)
sorted_mdls = sorted(prediction_models.items(), key=lambda x: -x[1].best_score_)
top3_list   = sorted_mdls[:min(3, len(sorted_mdls))]
print(f"🔀 Top-3 Ensemble: {[n for n, _ in top3_list]}")

# ─── Save artefacts ───────────────────────────────────────────────────────────
print("\nSaving artefacts...")
joblib.dump(best_model,              os.path.join(MODELS_DIR, 'winner_prediction_model.pkl'))
joblib.dump(best_model,              os.path.join(MODELS_DIR, 'model',      'best_model.pkl'))
joblib.dump(top3_list,               os.path.join(MODELS_DIR, 'model',      'top3_models.pkl'))
joblib.dump(encode,                  os.path.join(MODELS_DIR, 'preprocess', 'encode.pkl'))
joblib.dump(label_encoders,          os.path.join(MODELS_DIR, 'preprocess', 'label_encoders.pkl'))
joblib.dump(team_categories,         os.path.join(MODELS_DIR, 'preprocess', 'team_categories.pkl'))
joblib.dump(X.columns.tolist(),      os.path.join(MODELS_DIR, 'preprocess', 'feature_columns.pkl'))
joblib.dump(team_name_mapping,       os.path.join(MODELS_DIR, 'mappings',   'team_name_mapping.pkl'))
joblib.dump(venue_mapping,           os.path.join(MODELS_DIR, 'mappings',   'venue_mapping.pkl'))
joblib.dump(top_venues,              os.path.join(MODELS_DIR, 'mappings',   'top_venues.pkl'))
joblib.dump(HIGH_TOSS_IMPACT_VENUES, os.path.join(MODELS_DIR, 'mappings',   'high_toss_impact_venues.pkl'))
joblib.dump(team_win_rate,           os.path.join(MODELS_DIR, 'stats',      'team_win_rate.pkl'))
joblib.dump(ctx_wins,                os.path.join(MODELS_DIR, 'stats',      'context_wins.pkl'))
joblib.dump(ctx_matches,             os.path.join(MODELS_DIR, 'stats',      'context_matches.pkl'))
joblib.dump(h2h_wins,                os.path.join(MODELS_DIR, 'stats',      'h2h_wins.pkl'))
joblib.dump(h2h_total,               os.path.join(MODELS_DIR, 'stats',      'h2h_total.pkl'))
joblib.dump(venue_wins,              os.path.join(MODELS_DIR, 'stats',      'venue_wins.pkl'))
joblib.dump(venue_total,             os.path.join(MODELS_DIR, 'stats',      'venue_total.pkl'))
print("✅ Export complete!")