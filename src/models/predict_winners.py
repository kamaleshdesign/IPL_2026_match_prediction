"""
IPL 2026 Winner Predictions — Advanced Inference Script
v3: Elo ratings + toss-averaging (both scenarios) + top-3 ensemble.
"""

import pandas as pd
import numpy as np
import joblib
import os
import subprocess
import sys
import warnings
warnings.filterwarnings('ignore')

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# ─── Auto-fetch latest match results ──────────────────────────────────────────
print("🔄 Auto-fetching latest match results...")
try:
    result = subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, '..', 'data_collection', 'fetch_results.py')],
        capture_output=False, timeout=30
    )
    if result.returncode != 0:
        print("⚠️  Results fetch returned an error — using existing CSV data.")
except Exception as e:
    print(f"⚠️  Could not run fetch_results.py: {e} — using existing CSV data.")

# ─── Load model & artefacts ───────────────────────────────────────────────────
model         = joblib.load(os.path.join(MODELS_DIR, 'model',      'best_model.pkl'))
encode        = joblib.load(os.path.join(MODELS_DIR, 'preprocess', 'encode.pkl'))
label_encoders= joblib.load(os.path.join(MODELS_DIR, 'preprocess', 'label_encoders.pkl'))
feature_cols  = joblib.load(os.path.join(MODELS_DIR, 'preprocess', 'feature_columns.pkl'))

venue_mapping         = joblib.load(os.path.join(MODELS_DIR, 'mappings', 'venue_mapping.pkl'))
top_venues            = joblib.load(os.path.join(MODELS_DIR, 'mappings', 'top_venues.pkl'))
HIGH_TOSS_VENUES      = joblib.load(os.path.join(MODELS_DIR, 'mappings', 'high_toss_impact_venues.pkl'))
team_name_mapping     = joblib.load(os.path.join(MODELS_DIR, 'mappings', 'team_name_mapping.pkl'))

team_win_rate  = joblib.load(os.path.join(MODELS_DIR, 'stats', 'team_win_rate.pkl'))
ctx_wins       = joblib.load(os.path.join(MODELS_DIR, 'stats', 'context_wins.pkl'))
ctx_matches    = joblib.load(os.path.join(MODELS_DIR, 'stats', 'context_matches.pkl'))
h2h_wins       = joblib.load(os.path.join(MODELS_DIR, 'stats', 'h2h_wins.pkl'))
h2h_total      = joblib.load(os.path.join(MODELS_DIR, 'stats', 'h2h_total.pkl'))
venue_wins     = joblib.load(os.path.join(MODELS_DIR, 'stats', 'venue_wins.pkl'))
venue_total    = joblib.load(os.path.join(MODELS_DIR, 'stats', 'venue_total.pkl'))
latest_form    = joblib.load(os.path.join(MODELS_DIR, 'stats', 'current_season_form.pkl'))

try:
    venue_toss_pref = joblib.load(os.path.join(MODELS_DIR, 'stats', 'venue_toss_preference.pkl'))
except FileNotFoundError:
    venue_toss_pref = {}
try:
    pts_features = joblib.load(os.path.join(MODELS_DIR, 'stats', 'points_features.pkl'))
except FileNotFoundError:
    pts_features = {}
try:
    elo_ratings = joblib.load(os.path.join(MODELS_DIR, 'stats', 'elo_ratings.pkl'))
except FileNotFoundError:
    elo_ratings = {}
try:
    top3_models = joblib.load(os.path.join(MODELS_DIR, 'model', 'top3_models.pkl'))
except FileNotFoundError:
    top3_models = [('best', model)]

venue_le = label_encoders['venue']
team_categories = sorted(encode.keys())
decode = {v: k for k, v in encode.items()}

# ─── Schedule ─────────────────────────────────────────────────────────────────
schedule_df = pd.read_csv(os.path.join(DATA_DIR, 'processed', 'IPL_2026_Schedule.csv'))

team_mapping = {
    'Royal Challengers Bengaluru': 'Royal Challengers Bengaluru',
    'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
    'Sunrisers Hyderabad':         'Sunrisers Hyderabad',
    'Mumbai Indians':              'Mumbai Indians',
    'Kolkata Knight Riders':       'Kolkata Knight Riders',
    'Rajasthan Royals':            'Rajasthan Royals',
    'Chennai Super Kings':         'Chennai Super Kings',
    'Punjab Kings':                'Punjab Kings',
    'Gujarat Titans':              'Gujarat Titans',
    'Lucknow Super Giants':        'Lucknow Super Giants',
    'Delhi Capitals':              'Delhi Capitals',
}

schedule_venue_mapping = {
    'Bengaluru':       'M Chinnaswamy Stadium',
    'Mumbai':          'Wankhede Stadium',
    'Guwahati':        'Barsapara Cricket Stadium',
    'New Chandigarh':  'Maharaja Yadavindra Singh International Cricket Stadium',
    'Lucknow':         'Ekana Cricket Stadium',
    'Kolkata':         'Eden Gardens',
    'Chennai':         'MA Chidambaram Stadium',
    'Delhi':           'Arun Jaitley Stadium',
    'Ahmedabad':       'Narendra Modi Stadium',
    'Hyderabad':       'Rajiv Gandhi International Stadium',
    'Jaipur':          'Sawai Mansingh Stadium',
    'Dharamsala':      'HPCA Stadium',
    'Pune':            'MCA Stadium',
    'Visakhapatnam':   'ACA-VDCA Cricket Stadium',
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

schedule_df['team1_raw'] = schedule_df['Home Team'].map(team_mapping).fillna(schedule_df['Home Team'])
schedule_df['team2_raw'] = schedule_df['Away Team'].map(team_mapping).fillna(schedule_df['Away Team'])

# ─── Resolve venue ────────────────────────────────────────────────────────────
schedule_df['venue_raw'] = schedule_df['Venue'].map(schedule_venue_mapping).fillna(schedule_df['Venue'])
schedule_df['venue_raw'] = schedule_df['venue_raw'].replace(venue_mapping)
schedule_df['venue_raw'] = schedule_df['venue_raw'].apply(lambda x: x if x in top_venues else 'Other')

# ─── Feature engineering helpers ──────────────────────────────────────────────
def get_h2h(t1, t2):
    key = tuple(sorted([t1, t2]))
    t1s, t2s = key
    if key in h2h_total.index and t1s in h2h_wins.columns:
        wins  = h2h_wins.loc[key, t1s] if key in h2h_wins.index else 0
        total = h2h_total[key]
        rate  = wins / total if total > 0 else 0.5
        return rate if t1s == t1 else 1 - rate
    return 0.5

def get_venue_wr(team, venue):
    if venue in venue_total.index and team in venue_wins.columns:
        wins  = venue_wins.loc[venue, team] if venue in venue_wins.index else 0
        total = venue_total[venue]
        return wins / total if total > 0 else 0.5
    return 0.5

def get_context_wp(t1, t2, venue, toss_winner):
    key = tuple(sorted([t1, t2]))
    t1s, t2s = key
    ctx = f"{t1s}_{t2s}_{venue}_{toss_winner}"
    if ctx in ctx_wins.index and t1s in ctx_wins.columns:
        rate = ctx_wins.loc[ctx, t1s] / ctx_matches[ctx]
        return rate if t1s == t1 else 1 - rate
    return 0.5

# ─── Feature builder (supports any toss scenario) ─────────────────────────────
def build_feature_row(t1_raw, t2_raw, venue, tw_raw, td_raw):
    """Build one feature dict for a given match with an explicit toss outcome."""
    # Canonical alphabetical ordering must match training
    t1, t2 = (t1_raw, t2_raw) if t1_raw < t2_raw else (t2_raw, t1_raw)
    td_val          = 1 if td_raw == 'field' else 0
    toss_win_t1     = int(tw_raw == t1)
    team1_bat_first = int(
        (tw_raw == t1 and td_raw == 'bat') or (tw_raw == t2 and td_raw == 'field')
    )
    toss_matters  = int(venue in HIGH_TOSS_VENUES)
    eff_toss_adv  = toss_win_t1 * toss_matters
    t1_elo = elo_ratings.get(t1, 1500)
    t2_elo = elo_ratings.get(t2, 1500)
    strength_diff = team_win_rate.get(t1, 0) - team_win_rate.get(t2, 0)
    h2h_wr        = get_h2h(t1, t2)
    t1_venue_wr   = get_venue_wr(t1, venue)
    t2_venue_wr   = get_venue_wr(t2, venue)
    ctx_wp        = get_context_wp(t1, t2, venue, tw_raw)
    t1_form       = latest_form.get(t1, team_win_rate.get(t1, 0.5))
    t2_form       = latest_form.get(t2, team_win_rate.get(t2, 0.5))
    def gpf(team, field, default=0.0):
        return pts_features.get(team, {}).get(field, default)
    
    pt = PITCH_ARCHETYPES.get(venue, 'Balanced')
    
    return {
        'toss_decision':            td_val,
        'toss_win_team1':           toss_win_t1,
        'team1_batting_first':      team1_bat_first,
        'toss_matters':             toss_matters,
        'effective_toss_advantage': eff_toss_adv,
        'strength_diff':            strength_diff,
        'h2h_win_rate_team1':       h2h_wr,
        'team1_venue_win_rate':     t1_venue_wr,
        'team2_venue_win_rate':     t2_venue_wr,
        'team1_context_win_prob':   ctx_wp,
        'team1_form':               t1_form,
        'team2_form':               t2_form,
        'form_diff':                t1_form - t2_form,
        'nrr_diff':                 gpf(t1, 'nrr', 0.0) - gpf(t2, 'nrr', 0.0),
        'pts_rank_diff':            gpf(t1, 'pts_rank', 0.5) - gpf(t2, 'pts_rank', 0.5),
        'pts_diff':                 gpf(t1, 'win_pct', t1_form) - gpf(t2, 'win_pct', t2_form),
        'team1_is_home':            1,
        'team1_elo':                t1_elo,
        'team2_elo':                t2_elo,
        'elo_diff':                 t1_elo - t2_elo,
        'pitch_spin_friendly':      int(pt == 'Spin-Friendly'),
        'pitch_bat_paradise':       int(pt == 'Batting-Paradise'),
        'pitch_pace_friendly':      int(pt == 'Pace-Friendly'),
    }

def ensemble_proba(X_df):
    """Average predict_proba across all top-3 models."""
    probas = np.array([mdl.predict_proba(X_df) for _, mdl in top3_models])
    return probas.mean(axis=0)

# ─── Predict: toss averaging × top-3 ensemble ────────────────────────────────
# Each match gets 2 toss scenarios × up to 3 models = up to 6 probability
# estimates averaged together, giving a much more stable final prediction.
predicted_winners = []
win_probs         = []

# class 1 = canonical team1 (alphabetically smaller) wins
binary_classes = top3_models[0][1].classes_.tolist()

for _, row in schedule_df.iterrows():
    t1_raw = row['team1_raw']
    t2_raw = row['team2_raw']
    venue  = row['venue_raw']

    # Canonical alphabetical ordering (must match training)
    t1, t2 = (t1_raw, t2_raw) if t1_raw < t2_raw else (t2_raw, t1_raw)

    # Historical toss preference at this venue (field=1, bat=0)
    pref_td = 'field' if venue_toss_pref.get(venue, 0.7) >= 0.5 else 'bat'

    # Scenario A: home team wins toss | Scenario B: away team wins toss
    feat_a = build_feature_row(t1_raw, t2_raw, venue, tw_raw=t1_raw, td_raw=pref_td)
    feat_b = build_feature_row(t1_raw, t2_raw, venue, tw_raw=t2_raw, td_raw=pref_td)
    X_a = pd.DataFrame([feat_a])
    X_b = pd.DataFrame([feat_b])
    for col in feature_cols:
        if col not in X_a.columns: X_a[col] = 0
        if col not in X_b.columns: X_b[col] = 0
    X_a = X_a[feature_cols]
    X_b = X_b[feature_cols]

    # Average probabilities across toss scenarios and ensemble models
    proba_a   = ensemble_proba(X_a)[0]   # shape: (n_classes,)
    proba_b   = ensemble_proba(X_b)[0]
    avg_proba = (proba_a + proba_b) / 2

    try:
        p_t1_wins = float(avg_proba[binary_classes.index(1)])
    except (ValueError, IndexError):
        p_t1_wins = 0.5

    pred_winner = t1 if p_t1_wins >= 0.5 else t2
    confidence  = max(p_t1_wins, 1.0 - p_t1_wins) * 100

    predicted_winners.append(pred_winner)
    win_probs.append(round(confidence, 1))

schedule_df['Predicted Winner']  = predicted_winners
schedule_df['Win Probability %'] = win_probs

# ─── Output ───────────────────────────────────────────────────────────────────
output_cols = ['Match No', 'Home Team', 'Away Team', 'Venue', 'Predicted Winner', 'Win Probability %']
output_cols = [c for c in output_cols if c in schedule_df.columns]

print("\n" + "=" * 80)
print("IPL 2026 — MATCH WINNER PREDICTIONS")
print("=" * 80)
print(schedule_df[output_cols].to_string(index=False))
print("=" * 80)

# Save to CSV
out_path = os.path.join(DATA_DIR, 'processed', 'predictions_2026.csv')
schedule_df[output_cols].to_csv(out_path, index=False)
print(f"\nPredictions saved to: {out_path}")