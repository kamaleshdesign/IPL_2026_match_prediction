"""
IPL 2026 — Weekly Prediction Script
=====================================
HOW TO KEEP PREDICTIONS ACCURATE:
  1. After each match, add result to:  ipl_current_season_cricsheet.csv
  2. Update standings in:              points_table.csv
  3. Re-run:                           uv run python train_model.py
  4. Then run:                         uv run python predict_weekly.py

No API key needed. The more 2026 results you add, the better predictions become.

WHY PREDICTIONS WERE WRONG EARLY:
  - Matches 1-6 had no 2026 data → model used historical bias
  - IPL 2026 had heavy upsets in opening week
  - Now uses: 2026 W/L form + Points table NRR + Actual toss data
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys
import warnings
warnings.filterwarnings('ignore')

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# ─── Load artefacts ───────────────────────────────────────────────────────────
def load_artefacts():
    try:
        model         = joblib.load(os.path.join(MODELS_DIR, 'model',      'best_model.pkl'))
        encode        = joblib.load(os.path.join(MODELS_DIR, 'preprocess', 'encode.pkl'))
        label_encoders= joblib.load(os.path.join(MODELS_DIR, 'preprocess', 'label_encoders.pkl'))
        feat_cols     = joblib.load(os.path.join(MODELS_DIR, 'preprocess', 'feature_columns.pkl'))
        venue_map     = joblib.load(os.path.join(MODELS_DIR, 'mappings',   'venue_mapping.pkl'))
        top_venues    = joblib.load(os.path.join(MODELS_DIR, 'mappings',   'top_venues.pkl'))
        HIGH_TOSS     = joblib.load(os.path.join(MODELS_DIR, 'mappings',   'high_toss_impact_venues.pkl'))
        twr           = joblib.load(os.path.join(MODELS_DIR, 'stats',      'team_win_rate.pkl'))
        ctx_wins      = joblib.load(os.path.join(MODELS_DIR, 'stats',      'context_wins.pkl'))
        ctx_matches   = joblib.load(os.path.join(MODELS_DIR, 'stats',      'context_matches.pkl'))
        h2h_wins      = joblib.load(os.path.join(MODELS_DIR, 'stats',      'h2h_wins.pkl'))
        h2h_total     = joblib.load(os.path.join(MODELS_DIR, 'stats',      'h2h_total.pkl'))
        venue_wins    = joblib.load(os.path.join(MODELS_DIR, 'stats',      'venue_wins.pkl'))
        venue_total   = joblib.load(os.path.join(MODELS_DIR, 'stats',      'venue_total.pkl'))
        latest_form   = joblib.load(os.path.join(MODELS_DIR, 'stats',      'current_season_form.pkl'))
        return (model, encode, label_encoders, feat_cols, venue_map, top_venues, HIGH_TOSS,
                twr, ctx_wins, ctx_matches, h2h_wins, h2h_total, venue_wins, venue_total, latest_form)
    except FileNotFoundError as e:
        print(f"❌ Model not found: {e}")
        print("   Run: uv run python train_model.py  first!")
        sys.exit(1)

(model, encode, label_encoders, feat_cols, venue_map, top_venues, HIGH_TOSS,
 twr, ctx_wins, ctx_matches, h2h_wins, h2h_total, venue_wins, venue_total, latest_form) = load_artefacts()

venue_le  = label_encoders['venue']
decode    = {v: k for k, v in encode.items()}

# ─── Schedule venue → normalized venue ────────────────────────────────────────
SCHED_VENUE = {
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
    'Dharamshala':     'HPCA Stadium',
    'Raipur':          'Other',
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

# ─── Load current 2026 points table (NRR as extra signal) ────────────────────
pts_path = os.path.join(DATA_DIR, 'processed', 'points_table.csv')
if os.path.exists(pts_path):
    pts_df = pd.read_csv(pts_path)
    if 'nrr' in pts_df.columns:
        pts_df['nrr'] = pts_df['nrr'].astype(str).str.replace('−', '-').astype(float)
    # Normalize NRR: higher = stronger
    nrr_map  = dict(zip(pts_df['team'], pts_df['nrr']))
    pts_map  = dict(zip(pts_df['team'], pts_df['points']))
    mat_map  = dict(zip(pts_df['team'], pts_df['matches']))
    win_map  = {t: (pts_map[t]/2) / mat_map[t] if mat_map[t] > 0 else 0.5 for t in pts_df['team']}
else:
    win_map  = {}
    nrr_map  = {}
    print("⚠️  points_table.csv not found — NRR feature will be 0")

# ─── Stat helpers ─────────────────────────────────────────────────────────────
def h2h(t1, t2):
    key = tuple(sorted([t1, t2])); t1s, t2s = key
    if key in h2h_total.index and t1s in h2h_wins.columns:
        w = h2h_wins.loc[key, t1s] if key in h2h_wins.index else 0
        tot = h2h_total[key]; r = w / tot if tot > 0 else 0.5
        return r if t1s == t1 else 1 - r
    return 0.5

def vwr(t, v):
    if v in venue_total.index and t in venue_wins.columns:
        w = venue_wins.loc[v, t] if v in venue_wins.index else 0
        tot = venue_total[v]; return w / tot if tot > 0 else 0.5
    return 0.5

def ctx_wp(t1, t2, v, tw):
    key = tuple(sorted([t1, t2])); t1s, t2s = key
    ctx = f"{t1s}_{t2s}_{v}_{tw}"
    if ctx in ctx_wins.index and t1s in ctx_wins.columns:
        r = ctx_wins.loc[ctx, t1s] / ctx_matches[ctx]; return r if t1s == t1 else 1 - r
    return 0.5

# ─── Core prediction function ─────────────────────────────────────────────────
def predict(home, away, venue_city,
            toss_winner=None, toss_decision='field'):
    """
    Predict match winner.
    toss_winner: actual toss winner (team name). If None, assumes home team.
    toss_decision: 'bat' or 'field'
    """
    tw = toss_winner if toss_winner else home

    v = SCHED_VENUE.get(venue_city, venue_city)
    v = venue_map.get(v, v)
    v = v if v in top_venues else 'Other'

    t1, t2 = (home, away) if home < away else (away, home)
    is_h_t1 = int(home == t1)

    tdd = 1 if toss_decision == 'field' else 0
    twt1 = int(tw == t1)
    b1   = int((tw == t1 and tdd == 0) or (tw == t2 and tdd == 1))
    tm   = int(v in HIGH_TOSS); eff = twt1 * tm


    # Form: blend 2026 actual W/L with historical
    f1_2026 = latest_form.get(t1, twr.get(t1, 0.5))
    f2_2026 = latest_form.get(t2, twr.get(t2, 0.5))
    f1_hist = twr.get(t1, 0.5)
    f2_hist = twr.get(t2, 0.5)
    # Weight 2026 form 70%, historical 30%
    f1 = 0.7 * f1_2026 + 0.3 * f1_hist
    f2 = 0.7 * f2_2026 + 0.3 * f2_hist

    # Points table NRR (current season ranking signal)
    nrr1 = nrr_map.get(t1, nrr_map.get(home, 0.0))
    nrr2 = nrr_map.get(t2, nrr_map.get(away, 0.0))
    nrr_diff = nrr1 - nrr2

    pt = PITCH_ARCHETYPES.get(v, 'Balanced')

    feat = {
        'toss_decision':            tdd,
        'toss_win_team1':           twt1,
        'team1_batting_first':      b1,
        'toss_matters':             tm,
        'effective_toss_advantage': eff,
        'team1_is_home':            is_h_t1,
        'strength_diff':            f1_hist - f2_hist,
        'h2h_win_rate_team1':       h2h(t1, t2),
        'team1_venue_win_rate':     vwr(t1, v),
        'team2_venue_win_rate':     vwr(t2, v),
        'team1_context_win_prob':   ctx_wp(t1, t2, v, tw),
        'team1_form':               f1,
        'team2_form':               f2,
        'form_diff':                f1 - f2,
        'pitch_spin_friendly':      int(pt == 'Spin-Friendly'),
        'pitch_bat_paradise':       int(pt == 'Batting-Paradise'),
        'pitch_pace_friendly':      int(pt == 'Pace-Friendly'),
    }

    X = pd.DataFrame([feat])
    for c in feat_cols:
        if c not in X.columns: X[c] = 0
    X = X[feat_cols]

    pi = model.predict(X)[0]
    pr = model.predict_proba(X)[0]
    cls = list(model.classes_)
    
    # pr[1] is probability of team1 (1) winning
    try:    
        team1_prob = pr[cls.index(1)] 
    except: 
        team1_prob = 0.5
        
    if team1_prob >= 0.5:
        canon = t1
        prob = team1_prob * 100
    else:
        canon = t2
        prob = (1.0 - team1_prob) * 100

    winner = home if canon == t1 else away
    return winner, round(prob, 1)

# ─── Print helper ─────────────────────────────────────────────────────────────
def print_predictions(matches, title="IPL 2026 PREDICTIONS", show_actual=False):
    print()
    print("=" * 105)
    print(f"  {title}")
    print("=" * 105)
    print(f"  {'#':>2}  {'Date':<12} {'Home Team':<32} {'Away Team':<32} {'Predicted Winner':<32} {'Conf':>6}")
    print("-" * 105)
    for row in matches:
        if show_actual:
            no,date,home,away,venue,tw,td,actual = row
            pred, conf = predict(home, away, venue, tw, td)
            ok = '✅' if pred == actual else '❌'
            print(f"  {no:>2}  {date:<12} {home:<32} {away:<32} {pred:<32} {conf:>5}%  | Actual: {actual} {ok}")
        else:
            no,date,home,away,venue,tw,td = row
            pred, conf = predict(home, away, venue, tw, td)
            print(f"  {no:>2}  {date:<12} {home:<32} {away:<32} {pred:<32} {conf:>5}%")
    print("=" * 105)
    print()

# ─── CURRENT WEEK: Apr 6 – 12, 2026 ─────────────────────────────────────────
# NOTE: Update toss_winner and toss_decision after each toss is announced!
# Default: use home team wins toss & elects field (2026 trend so far)
upcoming = [
    # no,  date,         home team,                      away team,                 venue,       toss_winner (update!),         toss_dec
    (12, '06-Apr (Mon)', 'Kolkata Knight Riders',        'Punjab Kings',             'Kolkata',   'Kolkata Knight Riders',      'field'),
    (13, '07-Apr (Tue)', 'Rajasthan Royals',             'Mumbai Indians',            'Guwahati',  'Rajasthan Royals',           'field'),
    (14, '08-Apr (Wed)', 'Delhi Capitals',               'Gujarat Titans',            'Delhi',     'Delhi Capitals',             'field'),
    (15, '09-Apr (Thu)', 'Kolkata Knight Riders',        'Lucknow Super Giants',      'Kolkata',   'Kolkata Knight Riders',      'field'),
    (16, '10-Apr (Fri)', 'Rajasthan Royals',             'Royal Challengers Bengaluru','Guwahati', 'Rajasthan Royals',           'field'),
    (17, '11-Apr (Sat)', 'Punjab Kings',                 'Sunrisers Hyderabad',       'New Chandigarh','Punjab Kings',           'field'),
    (18, '11-Apr (Sat)', 'Chennai Super Kings',          'Delhi Capitals',            'Chennai',   'Chennai Super Kings',        'field'),
    (19, '12-Apr (Sun)', 'Lucknow Super Giants',         'Gujarat Titans',            'Lucknow',   'Lucknow Super Giants',       'field'),
    (20, '12-Apr (Sun)', 'Mumbai Indians',               'Royal Challengers Bengaluru','Mumbai',   'Mumbai Indians',             'field'),
]

if __name__ == '__main__':
    # 1. Show upcoming week predictions
    print_predictions(upcoming, title="IPL 2026 — PREDICTED WINNERS  |  06 Apr – 12 Apr 2026")

    # 2. Show completed matches from real-time data
    print("\n" + "=" * 105)
    print("  COMPLETED MATCHES (Actual Results from Real-Time Data)")
    print("=" * 105)
    curr_path = os.path.join(DATA_DIR, 'external', 'ipl_current_season_cricsheet.csv')
    if os.path.exists(curr_path):
        curr_df = pd.read_csv(curr_path)
        print(f"  {'#':>2}  {'Home Team':<30}  {'Away Team':<30}  {'Venue':<25}  {'Winner':<30}")
        print("-" * 105)
        for idx, row in curr_df.iterrows():
            no = idx + 1
            t1 = row['team1']
            t2 = row['team2']
            v = row['city'] if pd.notna(row['city']) else str(row['venue']).split(',')[0]
            win = row['winner'] if pd.notna(row['winner']) else "No Result/Abandoned"
            # Format rows
            print(f"  {no:>2}  {t1[:30]:<30}  {t2[:30]:<30}  {str(v)[:25]:<25}  {str(win)[:30]:<30}")
    else:
        print("  ⚠️ No real-time data found (ipl_current_season_cricsheet.csv is missing).")
    print("=" * 105)

    # 3. Show current 2026 standings used
    print("\n" + "=" * 60)
    print("  IPL 2026 CURRENT FORM (used for predictions)")
    print("=" * 60)
    print(f"  {'Team':<40} {'2026 W/L%':>9}  {'NRR':>8}  {'Signal'}")
    print("-" * 60)
    for team in sorted(latest_form.index):
        f    = latest_form.get(team, 0.5)
        nrr  = nrr_map.get(team, 0.0)
        hist = twr.get(team, 0.5)
        combined = 0.7 * f + 0.3 * hist
        bar = '█' * int(combined * 20)
        print(f"  {team:<40} {f*100:>8.1f}%  {nrr:>8.3f}  {bar}")
    print("=" * 60)
    print()
    print("📌 UPDATE WORKFLOW:")
    print("   1. Add new match result → ipl_current_season_cricsheet.csv")
    print("   2. Update standings    → points_table.csv")
    print("   3. Retrain:              uv run python train_model.py")
    print("   4. Predict:              uv run python predict_weekly.py")
    print()
