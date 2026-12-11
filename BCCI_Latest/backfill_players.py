"""Fill blank batter/bowler columns in ball tables already on disk.

Until the scorecard fallback in ``fetch_balls.build_match_table``, player
columns came only from tracking and wagon records. Without tracking (the BCCI
key cannot read pitchmap/beehive) that left dot balls and wickets with no
batter or bowler -- ~40% of deliveries corpus-wide.

Re-scraping is not an option: it would drop tracking that some tables got from
another provider key. So this fetches only commentary and scorecard, rebuilds
the player columns in memory, and writes them into **blank cells only**. Every
value already present is left exactly as it is.

Names can change upstream between fetches ('V Chakaravarthy' later became
'VV Chakaravarthy', same player_id), so a blank is filled with the name the
file already uses for that player id where there is one, keeping one spelling
per player within a file.

Usage:
    python backfill_players.py --dry-run        # report only, write nothing
    python backfill_players.py                  # every table with blanks
    python backfill_players.py --gid <gid> ...
"""

import argparse
import time

import pandas as pd

from ellipse_api import fetch_endpoint, make_session
from fetch_balls import SHARED_TRACKING, all_ball_files, build_match_table

PLAYER_COLS = list(SHARED_TRACKING)
KEY = ["innings_number", "overs_unique"]
NAME_BY_ID = {
    "batting_player_name": "batting_player_id",
    "bowling_player_name": "bowling_player_id",
}

# A column with blanks is written by pandas as float ('69862.0'); once filled
# it can be integer again. Same value either way -- only the spelling changes.
INT_COLS = ("batting_player_id", "bowling_player_id", "batting_team_id",
            "bowling_team_id", "bowling_type_id")


def needs_backfill(df: pd.DataFrame) -> bool:
    """True when any delivery lacks a batter or bowler."""
    return bool(df["batting_player_name"].isna().any() or df["bowling_player_name"].isna().any())


def fill_blanks(old: pd.DataFrame, rebuilt: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """``old`` with blank player cells filled from ``rebuilt``; returns (df, cells filled).

    Rows are matched on ``(innings_number, overs_unique)``; ``old``'s row order
    and every non-blank value are preserved.
    """
    new = rebuilt[KEY + PLAYER_COLS].astype(str).replace({"None": None, "nan": None})
    new = new.drop_duplicates(KEY).set_index(KEY)
    old = old.copy()
    for col in INT_COLS:
        old[col] = old[col].str.replace(r"\.0$", "", regex=True)
    keys = pd.MultiIndex.from_frame(old[KEY])
    out = old.copy()
    filled = 0

    for col in PLAYER_COLS:
        candidate = pd.Series(new[col].reindex(keys).to_numpy(), index=old.index)

        # Keep the spelling this file already uses for the same player.
        id_col = NAME_BY_ID.get(col)
        if id_col:
            known = old.dropna(subset=[col, id_col]).drop_duplicates(id_col)
            by_id = dict(zip(known[id_col], known[col]))
            ids = pd.Series(new[id_col].reindex(keys).to_numpy(), index=old.index)
            ids = old[id_col].where(old[id_col].notna(), ids)
            candidate = ids.map(by_id).where(ids.map(by_id).notna(), candidate)

        blank = out[col].isna() & candidate.notna()
        out.loc[blank, col] = candidate[blank]
        filled += int(blank.sum())

    return out, filled


BOWLER_ATTRS = ("bowling_player_hand", "bowling_technique", "bowling_type_id")


def propagate_bowler_attrs(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Fill blank bowler hand/technique/type_id from the same bowler's other rows.

    These come only from tracking/wagon records, so a bowler's dot balls lack
    them even when their scoring balls have them. A bowling style is a property
    of the player within a match, so it is copied by ``bowling_player_id``.
    Needs no network; mirrors what ``fetch_balls.player_lookups`` does for new
    fetches.
    """
    out = df.copy()
    filled = 0
    for col in BOWLER_ATTRS:
        known = out.dropna(subset=[col, "bowling_player_id"]).drop_duplicates("bowling_player_id")
        candidate = out["bowling_player_id"].map(dict(zip(known["bowling_player_id"], known[col])))
        blank = out[col].isna() & candidate.notna()
        out.loc[blank, col] = candidate[blank]
        filled += int(blank.sum())
    return out, filled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gid", nargs="+", help="only these matches")
    parser.add_argument("--dry-run", action="store_true", help="report, write nothing")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    args = parser.parse_args()

    files = all_ball_files()
    if args.gid:
        wanted = set(args.gid)
        files = [f for f in files if f.rsplit("/", 1)[-1][:-4] in wanted]

    session = make_session()
    totals = {"files": 0, "cells": 0, "skipped": 0, "failed": 0}

    for path in files:
        gid = path.rsplit("/", 1)[-1][:-4]
        old = pd.read_csv(path, dtype=str)
        out, filled = old, 0

        if needs_backfill(old):
            payloads = {}
            for endpoint in ("commentary?type=enhanced", "scorecard"):
                payloads[endpoint.split("?")[0]] = fetch_endpoint(session, gid, endpoint)
                time.sleep(args.pause)
            if payloads["commentary"] and payloads["scorecard"]:
                rebuilt, _ = build_match_table(gid, payloads)
                out, filled = fill_blanks(old, rebuilt)
            else:
                totals["failed"] += 1
                print(f"  {gid[:8]} FAILED: commentary/scorecard unavailable, names left as is")

        out, copied = propagate_bowler_attrs(out)
        if not filled and not copied:
            totals["skipped"] += 1
            continue

        before = old["batting_player_name"].isna().mean()
        after = out["batting_player_name"].isna().mean()
        print(f"  {gid[:8]} {len(old):5d} balls | names missing {before:4.0%} -> {after:4.0%} "
              f"| {filled} cells filled, {copied} bowler attrs copied")

        if not args.dry_run:
            out.to_csv(path, index=False)
        totals["files"] += 1
        totals["cells"] += filled + copied

    verb = "would fill" if args.dry_run else "filled"
    print(f"\n{totals['files']} file(s): {verb} {totals['cells']} cells; "
          f"{totals['skipped']} unchanged; {totals['failed']} failed")
    if totals["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
