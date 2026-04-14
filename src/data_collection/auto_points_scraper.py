"""
IPL 2026 — Automated Points Table Scraper
======================================
This script fetches the live Points Table from Wikipedia and 
automatically updates points_table.csv.

Usage:
  uv run python auto_points_scraper.py
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

def scrape_points_table():
    url = 'https://en.wikipedia.org/wiki/2026_Indian_Premier_League'
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    print("📡 Fetching live data from Wikipedia...")
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
    except Exception as e:
        print(f"❌ Failed to reach Wikipedia: {e}")
        return

    soup = BeautifulSoup(response.text, 'html.parser')
    
    # Track down the points table
    points_table = None
    for table in soup.find_all('table', {'class': 'wikitable'}):
        headers = [th.text.lower().strip() for th in table.find_all('th')]
        if 'pts' in headers and 'team' in headers:
            points_table = table
            break
            
    if not points_table:
        print("❌ Could not find the points table on the Wikipedia page.")
        return

    # Parse rows
    results = []
    # Find header positions
    headers = [th.text.strip().lower() for th in points_table.find_all('tr')[0].find_all(['th', 'td'])]
    
    try:
        team_idx = headers.index('team')
        matches_idx = headers.index('pld')
        wins_idx = headers.index('w')
        losses_idx = headers.index('l')
        pts_idx = headers.index('pts')
        nrr_idx = headers.index('nrr')
    except ValueError as e:
        print(f"❌ Table format changed, could not map columns: {e}")
        return

    rows = points_table.find_all('tr')[1:]
    position = 1
    
    # Fix team names (Wikipedia sometimes adds (H) for host or strips full names)
    name_mapper = {
        'royal chal': 'Royal Challengers Bengaluru',
        'royal challengers bengaluru': 'Royal Challengers Bengaluru',
        'rajasthan': 'Rajasthan Royals',
        'rajasthan royals': 'Rajasthan Royals',
        'delhi capitals': 'Delhi Capitals',
        'delhi': 'Delhi Capitals',
        'punjab kings': 'Punjab Kings',
        'punjab': 'Punjab Kings',
        'sunrisers hyderabad': 'Sunrisers Hyderabad',
        'sunrisers': 'Sunrisers Hyderabad',
        'mumbai indians': 'Mumbai Indians',
        'mumbai': 'Mumbai Indians',
        'lucknow super giants': 'Lucknow Super Giants',
        'lucknow': 'Lucknow Super Giants',
        'gujarat titans': 'Gujarat Titans',
        'gujarat': 'Gujarat Titans',
        'kolkata knight riders': 'Kolkata Knight Riders',
        'kolkata': 'Kolkata Knight Riders',
        'chennai super kings': 'Chennai Super Kings',
        'chennai': 'Chennai Super Kings'
    }

    for row in rows:
        cells = row.find_all(['td', 'th'])
        if len(cells) < 6:
            continue
            
        team_raw = cells[team_idx].text.strip()
        
        # Match team names
        team_clean = team_raw
        for key, val in name_mapper.items():
            if key in team_raw.lower():
                team_clean = val
                break
                
        matches = cells[matches_idx].text.strip()
        wins = cells[wins_idx].text.strip()
        losses = cells[losses_idx].text.strip()
        points = cells[pts_idx].text.strip()
        nrr = cells[nrr_idx].text.strip()
        
        if team_clean in name_mapper.values():
            results.append({
                'position': position,
                'team': team_clean,
                'matches': matches,
                'wins': wins,
                'losses': losses,
                'points': points,
                'nrr': nrr
            })
            position += 1

    if not results:
        print("❌ Scraped successfully but failed to parse team rows.")
        return

    df = pd.DataFrame(results)
    out_path = os.path.join(DATA_DIR, 'processed', 'points_table.csv')
    df.to_csv(out_path, index=False)
    
    print("\n✅ Successfully updated points_table.csv!")
    print("=" * 65)
    print(df.to_string(index=False))
    print("=" * 65)

if __name__ == "__main__":
    scrape_points_table()
