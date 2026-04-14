"""
IPL 2026 — Automated Match Results Fetcher
==========================================
Scrapes completed match results from the Wikipedia IPL 2026 H2H table
and updates ipl_current_season_cricsheet.csv automatically.

Usage:
  python3 fetch_results.py
  (also called automatically by autorun.sh before predictions)
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
CSV_PATH = os.path.join(DATA_DIR, 'external', 'ipl_current_season_cricsheet.csv')
SCHEDULE_PATH = os.path.join(DATA_DIR, 'processed', 'IPL_2026_Schedule.csv')

# ── Short code → Full team name ────────────────────────────────────────────────
SHORT_TO_FULL = {
    'CSK':       'Chennai Super Kings',
    'DC':        'Delhi Capitals',
    'GT':        'Gujarat Titans',
    'KKR':       'Kolkata Knight Riders',
    'LSG':       'Lucknow Super Giants',
    'MI':        'Mumbai Indians',
    'PBKS':      'Punjab Kings',
    'RR':        'Rajasthan Royals',
    'RCB':       'Royal Challengers Bengaluru',
    'SRH':       'Sunrisers Hyderabad',
}

# Wikipedia result-text prefix → full team name
RESULT_PREFIX_MAP = {
    'Chennai':    'Chennai Super Kings',
    'Delhi':      'Delhi Capitals',
    'Gujarat':    'Gujarat Titans',
    'Kolkata':    'Kolkata Knight Riders',
    'Lucknow':    'Lucknow Super Giants',
    'Mumbai':     'Mumbai Indians',
    'Punjab':     'Punjab Kings',
    'Rajasthan':  'Rajasthan Royals',
    'Bengaluru':  'Royal Challengers Bengaluru',
    'Hyderabad':  'Sunrisers Hyderabad',
}

# Schedule venue city → standard venue name (for the CSV)
VENUE_MAP = {
    'Bengaluru':       'M Chinnaswamy Stadium, Bengaluru',
    'Mumbai':          'Wankhede Stadium, Mumbai',
    'Guwahati':        'Barsapara Cricket Stadium, Guwahati',
    'New Chandigarh':  'Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh',
    'Lucknow':         'Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow',
    'Kolkata':         'Eden Gardens, Kolkata',
    'Chennai':         'MA Chidambaram Stadium, Chepauk',
    'Delhi':           'Arun Jaitley Stadium, Delhi',
    'Ahmedabad':       'Narendra Modi Stadium, Ahmedabad',
    'Hyderabad':       'Rajiv Gandhi International Stadium, Uppal',
    'Jaipur':          'Sawai Mansingh Stadium, Jaipur',
    'Dharamsala':      'HPCA Stadium, Dharamsala',
    'Dharamshala':     'HPCA Stadium, Dharamsala',
    'Raipur':          'Shaheed Veer Narayan Singh International Cricket Stadium, Raipur',
}


def fetch_h2h_table():
    """Fetch the Wikipedia IPL 2026 page and return the H2H match results table."""
    url = 'https://en.wikipedia.org/wiki/2026_Indian_Premier_League'
    hdrs = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    print("📡 Connecting to Wikipedia...")
    try:
        resp = requests.get(url, headers=hdrs, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        print(f"❌ Could not reach Wikipedia: {e}")
        return None

    soup = BeautifulSoup(resp.text, 'html.parser')
    tables = soup.find_all('table', {'class': 'wikitable'})

    for table in tables:
        rows = table.find_all('tr')
        if not rows:
            continue
        header_cells = [c.get_text(strip=True) for c in rows[0].find_all(['th', 'td'])]
        # H2H table always starts with "Visitor team →" and has team abbreviations
        if header_cells and 'Visitor team' in header_cells[0]:
            print("✅ Found H2H results table.")
            return table, header_cells[1:]   # return table + visitor team list

    print("❌ Could not find H2H results table on Wikipedia.")
    return None, None


def parse_result_cell(cell_text):
    """
    Parse a cell like 'Gujarat1 run', 'Punjab3 wickets', 'Bengaluru6 wickets',
    'Rajasthan27 runs', 'Matchabandoned', 'Match 14', ''.

    Returns: (winner_full_name | 'NO_RESULT' | None, win_by_runs, win_by_wickets, result_note)
    None winner means match not yet played.
    """
    text = cell_text.strip()

    # Empty or diagonal: not played / same team
    if not text or text == '–':
        return None, 0, 0, ''

    # Future/pending: "Match 14" pattern
    if re.match(r'^Match\s*\d+$', text, re.IGNORECASE):
        return None, 0, 0, ''

    # Abandoned: "Matchabandoned" or "Match abandoned"
    if re.search(r'abandon', text, re.IGNORECASE):
        return 'NO_RESULT', 0, 0, 'Match abandoned'

    # Completed: TeamPrefixMargin e.g. "Gujarat1 run", "Punjab3 wickets"
    for prefix, full_name in RESULT_PREFIX_MAP.items():
        if text.startswith(prefix):
            margin_text = text[len(prefix):]
            runs_match = re.search(r'(\d+)\s*run', margin_text, re.IGNORECASE)
            wkts_match = re.search(r'(\d+)\s*wicket', margin_text, re.IGNORECASE)
            by_runs = int(runs_match.group(1)) if runs_match else 0
            by_wkts = int(wkts_match.group(1)) if wkts_match else 0
            return full_name, by_runs, by_wkts, margin_text.strip()

    return None, 0, 0, ''


def build_results_from_h2h(table, visitor_abbrs):
    """
    Walk the H2H table and collect all completed matches.
    Returns a list of dicts matching the ipl_current_season_cricsheet.csv schema.
    """
    rows = table.find_all('tr')[2:]   # skip header rows
    home_teams_full = list(SHORT_TO_FULL.values())  # order matches table rows

    # Load schedule to get venue & toss info
    sched = pd.read_csv(SCHEDULE_PATH)
    # Build a quick lookup: frozenset(home, away) -> schedule row
    sched_lookup = {}
    for _, sr in sched.iterrows():
        key = frozenset([sr['Home Team'], sr['Away Team']])
        sched_lookup[key] = sr

    results = []
    for row in rows:
        cells = row.find_all(['td', 'th'])
        if not cells:
            continue
        home_name = cells[0].get_text(strip=True)
        # Map home row label to full name
        home_full = None
        for abbr, full in SHORT_TO_FULL.items():
            if full.lower() in home_name.lower() or abbr == home_name:
                home_full = full
                break
        if not home_full:
            continue

        data_cells = cells[1:]
        for col_idx, cell in enumerate(data_cells):
            if col_idx >= len(visitor_abbrs):
                break
            visitor_abbr = visitor_abbrs[col_idx]
            visitor_full = SHORT_TO_FULL.get(visitor_abbr)
            if not visitor_full or visitor_full == home_full:
                continue

            cell_text = cell.get_text(strip=True)
            winner_full, by_runs, by_wkts, note = parse_result_cell(cell_text)

            if winner_full is None:
                continue   # Match not played yet

            # Find venue from schedule
            key = frozenset([home_full, visitor_full])
            srow = sched_lookup.get(key)
            if srow is not None:
                city = srow['Venue']
                venue_full = VENUE_MAP.get(city, city)
                toss_winner = home_full   # not available from Wikipedia; default to home
                toss_decision = 'field'
            else:
                city = ''
                venue_full = ''
                toss_winner = home_full
                toss_decision = 'field'

            results.append({
                'team1':           home_full,
                'team2':           visitor_full,
                'city':            city,
                'venue':           venue_full,
                'season':          2026,
                'toss_winner':     toss_winner,
                'toss_decision':   toss_decision,
                'winner':          winner_full,
                'win_by_runs':     by_runs,
                'win_by_wickets':  by_wkts,
            })

    return results


def update_csv(results):
    """Merge scraped results into the existing CSV, avoiding duplicates."""
    cols = ['team1','team2','city','venue','season',
            'toss_winner','toss_decision','winner','win_by_runs','win_by_wickets']

    if os.path.exists(CSV_PATH):
        existing = pd.read_csv(CSV_PATH)
    else:
        existing = pd.DataFrame(columns=cols)

    # Normalise for dedup: frozenset of team pair
    existing['_key'] = existing.apply(
        lambda r: frozenset([str(r['team1']), str(r['team2'])]), axis=1)

    scraped_df = pd.DataFrame(results, columns=cols)
    scraped_df['_key'] = scraped_df.apply(
        lambda r: frozenset([str(r['team1']), str(r['team2'])]), axis=1)

    new_rows = scraped_df[~scraped_df['_key'].isin(existing['_key'])]
    updated_rows = scraped_df[scraped_df['_key'].isin(existing['_key'])]

    # Update existing rows (e.g. toss info) where result changed
    for _, upd in updated_rows.iterrows():
        mask = existing['_key'] == upd['_key']
        for col in cols:
            existing.loc[mask, col] = upd[col]

    combined = pd.concat([existing.drop(columns='_key'), new_rows.drop(columns='_key')],
                          ignore_index=True)
    combined.to_csv(CSV_PATH, index=False)
    return len(new_rows), len(updated_rows)


def main():
    print()
    print("=" * 65)
    print("  🏏  IPL 2026 — Auto Fetch Match Results")
    print("=" * 65)

    result = fetch_h2h_table()
    if result is None or result[0] is None:
        print("⚠️  Skipping update — could not fetch data.")
        return

    table, visitor_abbrs = result
    results = build_results_from_h2h(table, visitor_abbrs)

    if not results:
        print("ℹ️  No completed matches found to update.")
        return

    added, updated = update_csv(results)

    # Show summary
    df = pd.read_csv(CSV_PATH)
    print(f"\n✅ ipl_current_season_cricsheet.csv updated!")
    print(f"   ➕ New matches added : {added}")
    print(f"   🔄 Existing updated  : {updated}")
    print(f"   📋 Total completed   : {len(df[df['winner'] != 'NO_RESULT'])} matches "
          f"({len(df[df['winner'] == 'NO_RESULT'])} abandoned)\n")

    # Pretty print completed results
    print(df[['team1','team2','winner','win_by_runs','win_by_wickets']].to_string(index=False))
    print("=" * 65)


if __name__ == "__main__":
    main()
