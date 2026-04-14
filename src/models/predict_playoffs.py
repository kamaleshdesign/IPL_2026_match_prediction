"""
IPL 2026 Playoff Predictions — Full Simulation Script
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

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

binary_classes = top3_models[0][1].classes_.tolist()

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
    'Raipur':          'Shaheed Veer Narayan Singh International Cricket Stadium',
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

def build_feature_row(t1_raw, t2_raw, venue, tw_raw, td_raw, team1_is_home=1):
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
        'team1_is_home':            team1_is_home,
        'team1_elo':                t1_elo,
        'team2_elo':                t2_elo,
        'elo_diff':                 t1_elo - t2_elo,
        'pitch_spin_friendly':      int(pt == 'Spin-Friendly'),
        'pitch_bat_paradise':       int(pt == 'Batting-Paradise'),
        'pitch_pace_friendly':      int(pt == 'Pace-Friendly'),
    }

def ensemble_proba(X_df):
    probas = np.array([mdl.predict_proba(X_df) for _, mdl in top3_models])
    return probas.mean(axis=0)

def predict_match(t1_raw, t2_raw, venue_raw, team1_is_home=1):
    venue = schedule_venue_mapping.get(venue_raw, venue_raw)
    venue = venue_mapping.get(venue, venue)
    venue = venue if venue in top_venues else 'Other'
    
    t1, t2 = (t1_raw, t2_raw) if t1_raw < t2_raw else (t2_raw, t1_raw)
    pref_td = 'field' if venue_toss_pref.get(venue, 0.7) >= 0.5 else 'bat'

    feat_a = build_feature_row(t1_raw, t2_raw, venue, tw_raw=t1_raw, td_raw=pref_td, team1_is_home=team1_is_home)
    feat_b = build_feature_row(t1_raw, t2_raw, venue, tw_raw=t2_raw, td_raw=pref_td, team1_is_home=team1_is_home)
    X_a = pd.DataFrame([feat_a])
    X_b = pd.DataFrame([feat_b])
    for col in feature_cols:
        if col not in X_a.columns: X_a[col] = 0
        if col not in X_b.columns: X_b[col] = 0
    X_a = X_a[feature_cols]
    X_b = X_b[feature_cols]

    proba_a   = ensemble_proba(X_a)[0]
    proba_b   = ensemble_proba(X_b)[0]
    avg_proba = (proba_a + proba_b) / 2

    try:
        p_t1_wins = float(avg_proba[binary_classes.index(1)])
    except:
        p_t1_wins = 0.5

    pred_winner = t1 if p_t1_wins >= 0.5 else t2
    confidence  = max(p_t1_wins, 1.0 - p_t1_wins) * 100
    
    return pred_winner, confidence

# ─── Load current standings ───────────────────────────────────────────────────
print("Simulating remaining season to dynamically determine Top 4 Qualifiers...\n")
pts_path = os.path.join(DATA_DIR, 'processed', 'points_table.csv')
if os.path.exists(pts_path):
    pts_df = pd.read_csv(pts_path)
    current_points = dict(zip(pts_df['team'], pts_df['points']))
    current_nrr = dict(zip(pts_df['team'], pts_df['nrr'].astype(str).str.replace('−', '-').astype(float)))
else:
    current_points = {t: 0 for t in team_mapping.values()}
    current_nrr = {t: 0.0 for t in team_mapping.values()}

# Find how many matches have been played to skip predicting the past
try:
    played_df = pd.read_csv(os.path.join(DATA_DIR, 'external', 'ipl_current_season_cricsheet.csv'))
    played_matches_count = len(played_df)
except FileNotFoundError:
    played_matches_count = sum(pts_df['matches']) // 2

# ─── Simulate League Stage ────────────────────────────────────────────────────
schedule_df = pd.read_csv(os.path.join(DATA_DIR, 'processed', 'IPL_2026_Schedule.csv'))
points_projected = current_points.copy()

for _, row in schedule_df.iterrows():
    match_no = row['Match No']
    if match_no <= played_matches_count:
        continue # Already played
        
    home = team_mapping.get(row['Home Team'], row['Home Team'])
    away = team_mapping.get(row['Away Team'], row['Away Team'])
    venue = row['Venue']
    
    pred_winner, conf = predict_match(home, away, venue, team1_is_home=1)
    
    if pred_winner in points_projected:
        points_projected[pred_winner] += 2

# Sort teams by projected points, then NRR 
sorted_teams = sorted(points_projected.items(), key=lambda x: (x[1], current_nrr.get(x[0], 0)), reverse=True)

print("="*60)
print("PROJECTED FINAL LEAGUE STANDINGS (Top 4)")
print("="*60)
for idx, (team, pts) in enumerate(sorted_teams[:4], 1):
    print(f"{idx}. {team:<30} | {pts:>4} pts")
print("="*60)

# ─── Simulate Playoffs ────────────────────────────────────────────────────────
top4 = [t for t, _ in sorted_teams[:4]]
rank1, rank2, rank3, rank4 = top4[0], top4[1], top4[2], top4[3]

print("\n" + "="*80)
print("🏆 IPL 2026 PLAYOFFS SIMULATION")
print("="*80)

# Qualifier 1: Rank 1 vs Rank 2 (Ahmedabad)
q1_winner, q1_conf = predict_match(rank1, rank2, venue_raw='Ahmedabad', team1_is_home=0)
q1_loser = rank2 if q1_winner == rank1 else rank1
print(f"🔹 QUALIFIER 1  | {rank1} vs {rank2}")
print(f"   Venue  : Narendra Modi Stadium, Ahmedabad")
print(f"   Winner : {q1_winner} ({q1_conf:.1f}% confidence)")
print(f"   Result : {q1_winner} advances to FINAL. {q1_loser} to Qualifier 2.\n")

# Eliminator: Rank 3 vs Rank 4 (Ahmedabad)
elim_winner, elim_conf = predict_match(rank3, rank4, venue_raw='Ahmedabad', team1_is_home=0)
elim_loser = rank4 if elim_winner == rank3 else rank3
print(f"🔹 ELIMINATOR   | {rank3} vs {rank4}")
print(f"   Venue  : Narendra Modi Stadium, Ahmedabad")
print(f"   Winner : {elim_winner} ({elim_conf:.1f}% confidence)")
print(f"   Result : {elim_winner} advances to Qualifier 2. {elim_loser} is eliminated.\n")

# Qualifier 2: Loser of Q1 vs Winner of Eliminator (Chennai)
q2_winner, q2_conf = predict_match(q1_loser, elim_winner, venue_raw='Chennai', team1_is_home=0)
q2_loser = elim_winner if q2_winner == q1_loser else q1_loser
print(f"🔹 QUALIFIER 2  | {q1_loser} vs {elim_winner}")
print(f"   Venue  : MA Chidambaram Stadium, Chennai")
print(f"   Winner : {q2_winner} ({q2_conf:.1f}% confidence)")
print(f"   Result : {q2_winner} advances to FINAL.\n")

# Final: Winner of Q1 vs Winner of Q2 (Chennai)
final_winner, final_conf = predict_match(q1_winner, q2_winner, venue_raw='Chennai', team1_is_home=0)
final_loser = q2_winner if final_winner == q1_winner else q1_winner
print(f"🏆 FINAL        | {q1_winner} vs {q2_winner}")
print(f"   Venue  : MA Chidambaram Stadium, Chennai")
print(f"   Winner : {final_winner} ({final_conf:.1f}% confidence)")

print("\n" + "*"*80)
print(f"🎉 PROJECTED IPL 2026 CHAMPION: {final_winner.upper()} 🎉")
print("*"*80 + "\n")
