"""Step 2: Download the 2015/16 La Liga season, convert it to SPADL, and extract shot data"""
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from socceraction.data.statsbomb import StatsBombLoader
import socceraction.spadl as spadl

COMPETITION_ID, SEASON_ID = 11, 27   # 2015/16 La Liga
DATA = Path("data")
SPADL_DIR = DATA / "spadl"
SHOTS_DIR = DATA / "shots"
PLAYERS_DIR = DATA / "players"
SPADL_DIR.mkdir(parents=True, exist_ok=True)
SHOTS_DIR.mkdir(parents=True, exist_ok=True)
PLAYERS_DIR.mkdir(parents=True, exist_ok=True)

loader = StatsBombLoader(getter="remote", creds={"user": None, "passwd": None})

# 1. List of matches
games = loader.games(COMPETITION_ID, SEASON_ID)
games.to_pickle(DATA / "games.pkl")
print("Number of matches:", len(games))


def get_shots(events, game_id):
    """Extract shot information from the raw events (used later for the xG model)"""
    shots = events[events.type_name == "Shot"].copy()
    rows = []
    for _, e in shots.iterrows():
        s = e.extra.get("shot", {})
        rows.append({
            "game_id": game_id,
            "event_id": e.event_id,
            "team_id": e.team_id,
            "player_id": e.player_id,
            "period_id": e.period_id,
            "minute": e.minute,
            "x": e.location[0] if isinstance(e.location, list) else None,
            "y": e.location[1] if isinstance(e.location, list) else None,
            "play_pattern": e.play_pattern_name,
            "shot_type": s.get("type", {}).get("name"),
            "body_part": s.get("body_part", {}).get("name"),
            "technique": s.get("technique", {}).get("name"),
            "first_time": s.get("first_time", False),
            "under_pressure": bool(e.under_pressure),
            "outcome": s.get("outcome", {}).get("name"),
            "statsbomb_xg": s.get("statsbomb_xg"),
        })
    return pd.DataFrame(rows)


# 2. Download, convert and save each match
#    (matches already saved are skipped, so the script can simply be re-run after an interruption)
failed = []
for g in tqdm(games.itertuples(), total=len(games), desc="Downloading matches"):
    out_actions = SPADL_DIR / f"{g.game_id}.pkl"
    out_shots = SHOTS_DIR / f"{g.game_id}.pkl"
    out_players = PLAYERS_DIR / f"{g.game_id}.pkl"
    if out_actions.exists() and out_shots.exists() and out_players.exists():
        continue
    try:
        events = loader.events(g.game_id)
        actions = spadl.statsbomb.convert_to_actions(events, home_team_id=g.home_team_id)
        actions.to_pickle(out_actions)
        get_shots(events, g.game_id).to_pickle(out_shots)
        loader.players(g.game_id).to_pickle(out_players)
    except Exception as err:
        failed.append(g.game_id)
        print(f"\nMatch {g.game_id} failed: {err}")

# 3. Combine all matches into season-level files (sorted so the row order is the same on every computer)
actions = pd.concat([pd.read_pickle(p) for p in sorted(SPADL_DIR.glob("*.pkl"))])
actions = spadl.add_names(actions)
actions.to_pickle(DATA / "actions_laliga_1516.pkl")
shots = pd.concat([pd.read_pickle(p) for p in sorted(SHOTS_DIR.glob("*.pkl"))])
shots.to_pickle(DATA / "shots_laliga_1516.pkl")
players = pd.concat([pd.read_pickle(p) for p in sorted(PLAYERS_DIR.glob("*.pkl"))])
players.to_pickle(DATA / "players_laliga_1516.pkl")

print("\n===== Done =====")
print("Matches processed:", actions.game_id.nunique(), "/", len(games))
print("Total SPADL actions:", len(actions))
print("Total shots:", len(shots))
print("Goals:", (shots.outcome == "Goal").sum())
print("Player appearance records:", len(players))
if failed:
    print("Failed matches:", failed, "-> please run this script again")