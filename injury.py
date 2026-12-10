"""Injury Board (NBA): bet against teams whose questionable players the opening line is pricing as if they'll play.

Every 15 minutes (GitHub Actions):
  1. Games, lines and injury reports from ESPN (DraftKings lines; ESPN's opener for each game).
  2. Player values from this season's box scores (ESPN): over his last 10 appearances, minutes and Game Score per 36,
     turned into spread points:  value = K x (minutes / 48) x (Game Score per 36 - replacement 10).
     K starts at 0.5 (a 36-minute star with a 25 Game Score per 36 is worth ~5.6 pts) and is re-fit from how far
     lines actually move when a listed player is ruled out after the open (once 30 such moves are recorded).
  3. Our "everyone healthy" line: a market rating for each team from this season's closing lines (read from the
     cukey repo), adjusted for players listed Out who were still playing in the team's last 3 games.
  4. For every listed player (Questionable, Doubtful, Day-To-Day, Game-Time Decision): chance he sits, P(out).
     Starts from status (Questionable 35%, Day-To-Day 30%, Doubtful 75%) and is updated from what actually happened
     to every player we've recorded at each status (prior worth 20 players).
  5. LOCK (openers only, 8am-midnight ET): when the opening line is still on the board (same number, our price
     within 2% win probability of where it opened), the opener looks normal (within 1.5 pts of our healthy line),
     and the expected CLV of betting against the team with the listed player(s) is +1% or better:
         expected CLV = 3.3% per point x sum(P(out) x value) - the vig on our side
     If he's ruled out the line moves our way; if he plays the line should stay about where it opened.
  6. Grade: CLV against the last line before tip, result against the final score. Push alerts via ntfy.
Everything is recorded (each listed player's status at the open, every status change, whether he played, how the
line moved) so the status odds and K keep learning."""
import json
import math
import os
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA, DOCS = os.path.join(HERE, "data"), os.path.join(HERE, "docs")
CUKEY = os.environ.get("CUKEY_DIR", os.path.join(HERE, "cukey"))
TOPIC = os.environ.get("NTFY_TOPIC", "")
PAGE = "https://michaelmoshier1-rgb.github.io/injury-board/"
SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}&limit=100"
SUM = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={id}"
INJ = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
SEASON_FROM = "2026-10-01"

SLOPE = 0.033            # cover chance per point of spread near the middle (NBA)
REPL = 10.0              # replacement level, Game Score per 36
K_PRIOR, K_W = 0.5, 30   # points per value unit: prior and its weight in moves
STATUS_PRIOR = {"questionable": 0.35, "day-to-day": 0.30, "game-time decision": 0.40, "doubtful": 0.75}
PRIOR_W = 20             # P(out) prior is worth this many recorded players
NORMAL = 1.5             # opener within this many points of our healthy line = "priced as if he plays"
MIN_EXP = 0.01           # lock at +1% expected CLV
MIN_VALUE = 1.0          # ignore players worth less than this
PRICE_TOL = 0.02         # openers only: our side's price no more than this worse (win prob) than it opened
UNIT = 1.0


def now_et():
    return datetime.now(ET)


def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode())
        except Exception:
            if i == tries - 1:
                raise


def load(name, default):
    try:
        return json.load(open(os.path.join(DATA, name)))
    except Exception:
        return default


def save(name, obj):
    os.makedirs(DATA, exist_ok=True)
    json.dump(obj, open(os.path.join(DATA, name), "w"), separators=(",", ":"))


def num(x):
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace("+", "")
    if s.upper() in ("EVEN", "EV"):
        return 100.0
    if s.upper() == "PK":
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


def dget(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def prob(am):
    if am is None:
        return None
    return -am / (-am + 100) if am < 0 else 100 / (am + 100)


def dec(am):
    return 1 + am / 100 if am > 0 else 1 + 100 / -am


def pid(a):
    """ESPN athlete id (the injury feed no longer sends athlete.id: take it from the player's links or headshot)."""
    if a.get("id"):
        return str(a["id"])
    for l in a.get("links") or []:
        m = re.search(r"/id/(\d+)", str(l.get("href") or ""))
        if m:
            return m.group(1)
    m = re.search(r"/players/full/(\d+)\.png", str(dget(a, "headshot", "href") or ""))
    return m.group(1) if m else ""


# ---------------- ESPN ----------------

def scoreboard(day):
    out = []
    for ev in get(SB.format(d=day.strftime("%Y%m%d"))).get("events") or []:
        c = (ev.get("competitions") or [{}])[0]
        cs = c.get("competitors") or []
        H = next((x for x in cs if x.get("homeAway") == "home"), None)
        A = next((x for x in cs if x.get("homeAway") == "away"), None)
        if not H or not A:
            continue
        st = dget(c, "status", "type") or dget(ev, "status", "type") or {}
        team = lambda x: dict(id=str(dget(x, "team", "id")), abbr=dget(x, "team", "abbreviation"), name=dget(x, "team", "displayName"),
                              logo=dget(x, "team", "logo") or "")
        o = next((x for x in c.get("odds") or [] if "draft" in str(dget(x, "provider", "name") or "").lower()), (c.get("odds") or [None])[0]) or {}
        line = lambda when: [num(dget(o, "pointSpread", "home", when, "line")), num(dget(o, "pointSpread", "home", when, "odds")),
                             num(dget(o, "pointSpread", "away", when, "odds"))]
        cur, opn = line("close"), line("open")
        out.append(dict(id=str(ev["id"]), start=datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(ET).isoformat(timespec="minutes"),
                        state="final" if st.get("completed") else ("live" if st.get("state") == "in" else "pre"),
                        home=team(H), away=team(A), tv=next((b["names"][0] for b in c.get("broadcasts") or [] if b.get("names")), None),
                        cur=cur if cur[0] is not None and cur[1] and cur[2] else None,
                        open=opn if opn[0] is not None and opn[1] and opn[2] else None,
                        score=[num(H.get("score")), num(A.get("score"))] if st.get("completed") else None))
    return out


def injuries():
    rep = {}
    for t in get(INJ).get("injuries") or []:
        tid = str(t.get("id") or dget(t, "team", "id") or "")
        for r in t.get("injuries") or []:
            a = r.get("athlete") or {}
            aid = pid(a)
            st = str(r.get("status") or dget(r, "type", "description") or "").strip()
            if tid and aid and st:
                rep.setdefault(tid, []).append(dict(id=aid, name=a.get("displayName") or "", pos=dget(a, "position", "abbreviation") or "",
                                                     status=st, note=dget(r, "details", "type") or ""))
    return rep


def box(gid):
    """{team_id: {aid: [minutes, game score, name]}} plus didn't-play players (minutes 0)."""
    sm = get(SUM.format(id=gid))
    out = {}
    for blk in dget(sm, "boxscore", "players") or []:
        tid = str(dget(blk, "team", "id") or "")
        for cat in blk.get("statistics") or []:
            keys = cat.get("keys") or []
            for a in cat.get("athletes") or []:
                aid = str(dget(a, "athlete", "id") or "")
                if not aid:
                    continue
                v = dict(zip(keys, a.get("stats") or []))
                nm = dget(a, "athlete", "displayName") or ""
                if a.get("didNotPlay") or not v:
                    out.setdefault(tid, {})[aid] = [0.0, 0.0, nm]
                    continue
                f = lambda k: num(v.get(k)) or 0.0
                pr = lambda k: [num(x) or 0.0 for x in str(v.get(k) or "0-0").split("-")[:2]] + [0.0, 0.0]
                fgm, fga = pr("fieldGoalsMade-fieldGoalsAttempted")[:2]
                ftm, fta = pr("freeThrowsMade-freeThrowsAttempted")[:2]
                gs = (f("points") + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * f("offensiveRebounds") + 0.3 * f("defensiveRebounds")
                      + f("steals") + 0.7 * f("assists") + 0.7 * f("blocks") - 0.4 * f("fouls") - f("turnovers"))
                out.setdefault(tid, {})[aid] = [round(f("minutes"), 1), round(gs, 1), nm]
    return out


# ---------------- model pieces ----------------

def player_values(players, K):
    """{aid: (value pts, minutes avg, gs36, name, team)} from each player's last 10 appearances (minutes > 0)."""
    out = {}
    for aid, p in players.items():
        apps = [g for g in sorted(p["g"], key=lambda x: x[0], reverse=True) if g[1] > 0][:10]
        if len(apps) < 3:
            continue
        mins = sum(g[1] for g in apps)
        mavg, gs36 = mins / len(apps), (sum(g[2] for g in apps) / mins * 36 if mins else 0.0)
        v = K * (mavg / 48) * max(0.0, gs36 - REPL)
        out[aid] = (round(v, 2), round(mavg, 1), round(gs36, 1), p["n"], p["t"])
    return out


def market_ratings(cukey_games, before):
    """Team ratings from this season's closing spreads: home margin the line implies = r_home - r_away + hfa."""
    rows = [g for g in cukey_games if g["start"] >= SEASON_FROM and g["start"] < before and (g.get("close") or {}).get("spread")
            and g["close"]["spread"][0] is not None]
    teams = sorted({t for g in rows for t in (g["home"]["id"], g["away"]["id"])})
    if len(rows) < 50:
        return {}, 0.0
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    X = np.zeros((len(rows) + n, n + 1))
    y = np.zeros(len(rows) + n)
    for k, g in enumerate(rows):
        X[k, ix[g["home"]["id"]]], X[k, ix[g["away"]["id"]]] = 1, -1
        X[k, n] = 0.0 if g.get("neutral") else 1.0
        y[k] = -g["close"]["spread"][0]
    for i in range(n):
        X[len(rows) + i, i] = 1.0
    sol = np.linalg.lstsq(X, y, rcond=None)[0]
    return {t: float(sol[i]) for t, i in ix.items()}, float(sol[n])


def p_out(learn, status):
    s = status.lower()
    for k, pr in STATUS_PRIOR.items():
        if k in s:
            n, o = learn.get("status", {}).get(k, [0, 0])
            return (pr * PRIOR_W + o) / (PRIOR_W + n), k
    return None, None


def k_value(learn):
    mv = learn.get("moves") or []                    # [value units at K=1, line move toward the other team]
    if len(mv) < K_W:
        return K_PRIOR
    su, sm = sum(u * u for u, _ in mv), sum(u * m for u, m in mv)
    k = sm / su if su else K_PRIOR
    return float(min(1.2, max(0.2, (K_PRIOR * K_W + k * len(mv)) / (K_W + len(mv)))))


# ---------------- main ----------------

def run():
    now = now_et()
    stamp = now.isoformat(timespec="minutes")
    games, players, bets, learn = load("games.json", {}), load("players.json", {}), load("bets.json", {}), load("learn.json", {})
    cukey = {}
    for f in sorted(os.listdir(os.path.join(CUKEY, "data", "games", "nba"))) if os.path.isdir(os.path.join(CUKEY, "data", "games", "nba")) else []:
        try:
            cukey.update(json.load(open(os.path.join(CUKEY, "data", "games", "nba", f))))
        except Exception:
            pass

    # 1. box scores for every finished game this season we haven't read (first run: the whole season)
    done = set(learn.get("boxed") or [])
    need = [g["id"] for g in cukey.values() if g["start"] >= SEASON_FROM and g.get("result") and g["id"] not in done]
    need += [gid for gid, g in games.items() if g.get("state") == "final" and gid not in done and gid not in need]
    def grab(gid):
        try:
            return gid, box(gid)
        except Exception:
            return gid, None
    with ThreadPoolExecutor(8) as ex:
        for gid, bx in ex.map(grab, need[:500]):
            if bx is None:
                continue
            day = (cukey.get(gid) or games.get(gid) or {}).get("start", stamp)[:10]
            for tid, ps in bx.items():
                for aid, (m, gs, nm) in ps.items():
                    p = players.setdefault(aid, dict(n=nm, t=tid, g=[]))
                    p["n"], p["t"] = nm or p["n"], tid
                    if not any(x[0] == day for x in p["g"]):
                        p["g"].append([day, m, gs])
                        p["g"] = sorted(p["g"])[-30:]
            done.add(gid)
            if gid in games:
                games[gid]["played"] = {aid: m for ps in bx.values() for aid, (m, _, _) in ps.items()}
    learn["boxed"] = sorted(done)

    K = k_value(learn)
    vals = player_values(players, K)
    ratings, hfa = market_ratings(list(cukey.values()), now.isoformat())

    # 2. today's and tomorrow's games, lines and injury reports
    for day in (now.date(), now.date() + timedelta(days=1)):
        try:
            for e in scoreboard(day):
                g = games.setdefault(e["id"], dict(id=e["id"], snaps=[], inj={}))
                if e["open"] and not g.get("open"):
                    g["open"] = e["open"]
                for k in ("start", "state", "home", "away", "tv", "score"):
                    if e.get(k) is not None:
                        g[k] = e[k]
                if e["cur"] and e["state"] == "pre" and (not g["snaps"] or g["snaps"][-1][1:] != e["cur"]):
                    g["snaps"].append([stamp] + e["cur"])
                    if not g.get("open"):
                        g["open"] = e["cur"]                # no ESPN opener: the first line we saw
        except Exception as ex:
            print("scoreboard failed", day, ex)
    try:
        rep = injuries()
    except Exception as ex:
        print("injuries failed", ex)
        rep = None
    for g in games.values():
        if g.get("state") != "pre" or rep is None:
            continue
        for side in ("home", "away"):
            listed = {r["id"]: r for r in rep.get(g[side]["id"], [])}
            for aid, r in listed.items():
                e = g["inj"].setdefault(aid, dict(side=side, name=r["name"], pos=r["pos"], note=r["note"], hist=[]))
                if not e["hist"] or e["hist"][-1][1] != r["status"]:
                    e["hist"].append([stamp, r["status"]])
            for aid, e in g["inj"].items():
                if e["side"] == side and aid not in listed and e["hist"] and e["hist"][-1][1] != "off report":
                    e["hist"].append([stamp, "off report"])

    # 3. score each upcoming game; lock openers that qualify
    view = []
    for g in sorted(games.values(), key=lambda g: g.get("start", "")):
        if g.get("state") != "pre" or not g.get("snaps") or not g.get("open"):
            continue
        tip = datetime.fromisoformat(g["start"])
        if tip < now or tip > now + timedelta(hours=36):
            continue
        cur, opn = g["snaps"][-1][1:], g["open"]
        h, a = g["home"]["id"], g["away"]["id"]
        healthy = None
        if h in ratings and a in ratings:
            healthy = ratings[h] - ratings[a] + hfa            # home margin, everyone who's been playing
        sides = {"home": [], "away": []}
        out_adj = 0.0
        for aid, e in g["inj"].items():
            st = e["hist"][-1][1] if e["hist"] else ""
            v = vals.get(aid)
            if not v:
                continue
            recent = [x for x in sorted(players.get(aid, {}).get("g", []), reverse=True)[:3]]
            if "out" in st.lower() and any(x[1] > 0 for x in recent):
                out_adj += v[0] * (1 if e["side"] == "home" else -1)   # out, but still in the ratings: take him off
            po, bucket = p_out(learn, st)
            if po is None or v[0] < MIN_VALUE:
                continue
            sides[e["side"]].append(dict(id=aid, name=e["name"], status=st, bucket=bucket, value=v[0], mins=v[1], p=round(po, 3)))
        if healthy is not None:
            healthy -= out_adj
        ev = {s: sum(x["p"] * x["value"] for x in sides[s]) for s in sides}
        net = ev["home"] - ev["away"]                          # + = the home team is the one likely to lose a player
        row = dict(id=g["id"], start=g["start"], home=g["home"], away=g["away"], tv=g.get("tv"), open=opn, cur=cur,
                   healthy=round(-healthy, 1) if healthy is not None else None, listed=sides, ev=round(net, 2), why="", play=None)
        locked = next((k for k in (f"{g['id']}|home", f"{g['id']}|away") if k in bets), None)
        if locked:
            b = bets[locked]
            row.update(why="locked", exp=b.get("exp"), play=dict(side=b["side"], team=b[b["side"]], line=b["line"] if b["side"] == "home" else -b["line"], price=b["price"]))
        elif abs(net) < 0.01:
            row["why"] = "no listed player worth 1+ pts"
        else:
            bet_home = net < 0                                  # bet against the side losing value
            price = cur[1] if bet_home else cur[2]
            q_nv = prob(cur[1]) / (prob(cur[1]) + prob(cur[2]))
            vig = prob(price) - (q_nv if bet_home else 1 - q_nv)
            exp = SLOPE * abs(net) - vig
            normal = healthy is not None and abs(-opn[0] - healthy) <= NORMAL
            at_open = cur[0] == opn[0] and prob(price) - prob(opn[1] if bet_home else opn[2]) <= PRICE_TOL
            row.update(exp=round(exp, 4), normal=normal, at_open=at_open,
                       play=dict(side="home" if bet_home else "away", team=(g["home"] if bet_home else g["away"])["abbr"],
                                 line=cur[0] if bet_home else -cur[0], price=price))
            key = f"{g['id']}|{'home' if bet_home else 'away'}"
            if healthy is None:
                row["why"] = "no healthy line yet"
            elif not normal:
                row["why"] = f"opener {abs(-opn[0] - healthy):.1f} pts from our healthy line: the book is already pricing the injury"
            elif exp < MIN_EXP:
                row["why"] = f"expected CLV {exp * 100:+.1f}%: under +1%"
            elif not at_open:
                row["why"] = "line has moved off the opener"
            elif now.hour < 8:
                row["why"] = "qualifies: locks at 8am"
            elif key in bets:
                row["why"] = "locked"
            else:
                listed = sides["away" if bet_home else "home"]
                bets[key] = dict(key=key, sport="nba", gid=g["id"], mkt="spread", side="home" if bet_home else "away", line=cur[0], price=price,
                                 cur=cur, edge=round(exp, 4), min_clv=MIN_EXP, exp=round(exp, 4), healthy=row["healthy"],
                                 start=g["start"], date=g["start"][:10], game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                                 away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"]["logo"], home_logo=g["home"]["logo"],
                                 tv=g.get("tv"), units=UNIT, locked_at=stamp, vig=round(vig, 4), players=[[x["name"], x["status"], x["value"], x["p"], x["id"]] for x in listed],
                                 clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
                row["why"] = "locked"
                notify(bets[key])
        view.append(row)

    # 4. grade: live CLV against the current line every run; final CLV at the last line before tip; result at the final
    for b in bets.values():
        g = games.get(b["gid"]) or {}
        if g.get("tv") and not b.get("tv"):
            b["tv"] = g["tv"]
        if not b["close_final"] and g.get("snaps"):
            c = clv_of(b, g["snaps"][-1][1:])
            if datetime.fromisoformat(g["start"]) <= now or g.get("state") in ("live", "final"):
                b.update(clv=c, close=g["snaps"][-1][1], close_final=True)
            else:
                b["live_clv"] = c
        if b["result"] == "pending" and g.get("state") == "final" and g.get("score"):
            hs, as_ = g["score"]
            v = (hs - as_) + b["line"]
            win = v > 0 if b["side"] == "home" else v < 0
            res = "push" if v == 0 else "win" if win else "loss"
            b.update(result=res, profit=round(b["units"] * (dec(b["price"]) - 1), 4) if res == "win" else (-b["units"] if res == "loss" else 0.0),
                     final=f"{g['away']['abbr']} {as_:g} - {g['home']['abbr']} {hs:g}", graded_at=stamp)
    clv_today = intraday(bets, now)
    # watchlist: every player behind a bet still in play, his status now, and the CLV if he's ruled out
    watch = []
    for b in sorted(bets.values(), key=lambda b: b["start"]):
        if b["result"] != "pending":
            continue
        g = games.get(b["gid"]) or {}
        opp = "away" if b["side"] == "home" else "home"
        for p in b["players"]:
            nm, st0, v, po = p[:4]
            aid = p[4] if len(p) > 4 else None
            e = (g.get("inj") or {}).get(aid) or {}
            now_st = e["hist"][-1][1] if e.get("hist") else st0
            played = (g.get("played") or {}).get(aid)
            vig = b.get("vig", 0.024)
            watch.append(dict(key=b["key"], gid=b["gid"], start=b["start"], away=b["away"], home=b["home"], away_logo=b["away_logo"],
                              home_logo=b["home_logo"], bet_side=b["side"], line=b["line"], price=b["price"], player=nm, team=b[opp],
                              status_lock=st0, status=now_st, hist=e.get("hist") or [], value=v, p=po,
                              clv_out=round(v * SLOPE - vig, 4), clv_plays=round(-vig, 4), exp=b.get("exp"), live_clv=b.get("live_clv"),
                              outcome="out" if "out" in now_st.lower() or played == 0 else ("playing" if played else ("cleared" if now_st == "off report" else "waiting"))))
    for gid, g in games.items():
        if g.get("state") != "final" or g.get("learned") or "played" not in g:
            continue
        for aid, e in g["inj"].items():
            first = next((s for _, s in e["hist"] if s != "off report"), None)
            po, bucket = p_out(learn, first or "")
            if bucket:
                n, o = learn.setdefault("status", {}).get(bucket, [0, 0])
                learn["status"][bucket] = [n + 1, o + (1 if g["played"].get(aid, 0) <= 0 else 0)]
            ruled = [t for t, s in e["hist"] if "out" in s.lower()]
            if bucket and ruled and g.get("snaps") and g.get("open") and aid in vals:
                before = [s for s in g["snaps"] if s[0] < ruled[0]]
                after = g["snaps"][-1]
                if before:
                    mv = (after[1] - before[-1][1]) * (1 if e["side"] == "home" else -1)   # home line rises = home weaker
                    u = vals[aid][0] / K if K else 0
                    learn.setdefault("moves", []).append([round(u, 3), round(mv, 2)])
        g["learned"] = stamp
    cut = (now - timedelta(days=45)).isoformat()
    games = {k: g for k, g in games.items() if g.get("start", "") >= cut}

    save("games.json", games)
    save("players.json", players)
    save("bets.json", bets)
    save("learn.json", learn)
    status = {k: dict(prior=v, n=learn.get("status", {}).get(k, [0, 0])[0], out=learn.get("status", {}).get(k, [0, 0])[1],
                      now=round((v * PRIOR_W + learn.get("status", {}).get(k, [0, 0])[1]) / (PRIOR_W + learn.get("status", {}).get(k, [0, 0])[0]), 3))
              for k, v in STATUS_PRIOR.items()}
    top = sorted(((aid, *v) for aid, v in vals.items()), key=lambda x: -x[1])[:40]
    os.makedirs(DOCS, exist_ok=True)
    json.dump(dict(updated=stamp, bets=sorted(bets.values(), key=lambda b: (b["date"], b["start"], b["key"])), clv_today=clv_today, watch=watch, games=view,
                   model=dict(K=round(K, 3), K_prior=K_PRIOR, moves=len(learn.get("moves") or []), K_need=K_W, status=status,
                              prior_w=PRIOR_W, rules=dict(slope=SLOPE, normal=NORMAL, min_exp=MIN_EXP, min_value=MIN_VALUE, repl=REPL),
                              players=[dict(name=t[4], team=t[5], value=t[1], mins=t[2], gs36=t[3]) for t in top],
                              boxed=len(done), rated=len(ratings))),
              open(os.path.join(DOCS, "data.json"), "w"), separators=(",", ":"))
    print(stamp, "games", len(view), "bets", len(bets), "players", len(vals), "K", round(K, 3))


def clv_of(b, c):
    """Our side's no-vig win chance at line c (moved 3.3% per point from the locked number) minus what our price paid."""
    if not c or c[0] is None or not c[1] or not c[2]:
        return None
    q = prob(c[1]) / (prob(c[1]) + prob(c[2]))
    q = q if b["side"] == "home" else 1 - q
    pts = (b["line"] - c[0]) if b["side"] == "home" else (c[0] - b["line"])   # points of line we hold over the current number
    return round(q + pts * SLOPE - prob(b["price"]), 4)


def clv_ev(c, price):
    q = prob(price) + c
    return q * (dec(price) - 1) - (1 - q)


def intraday(bets, now):
    """Today's average CLV across today's bets, one point per run (the Plays tab's Today's CLV chart)."""
    day = now.strftime("%Y-%m-%d")
    path = os.path.join("intraday", f"{day}.json")
    hist = load(path, [])
    vals = [((b["clv"] if b["close_final"] else b["live_clv"]), b) for b in bets.values() if b["date"] == day]
    vals = [(c, b) for c, b in vals if c is not None]
    if vals:
        pt = dict(t=now.isoformat(timespec="minutes"), avg=round(sum(c for c, _ in vals) / len(vals), 4), n=len(vals),
                  final=sum(1 for _, b in vals if b["close_final"]), xp=round(sum(clv_ev(c, b["price"]) * b["units"] for c, b in vals), 3))
        if not hist or hist[-1]["t"] != pt["t"]:
            hist.append(pt)
            os.makedirs(os.path.join(DATA, "intraday"), exist_ok=True)
            save(path, hist)
    return {"date": day, "points": hist}


def notify(b):
    if not TOPIC:
        return
    who = ", ".join(f"{p[0]} {p[1][:1]} ({p[2]:.1f} pts, {p[3] * 100:.0f}% out)" for p in b["players"][:3])
    team, ln = (b["home"], b["line"]) if b["side"] == "home" else (b["away"], -b["line"])
    body = f"{team} {ln:+g} ({b['price']:+g}) · {b['units']:g}u\n{who}"
    req = urllib.request.Request(f"https://ntfy.sh/{TOPIC}", data=body.encode(), method="POST",
                                 headers={"Title": "NBA - Injury play", "Tags": "ambulance", "Click": PAGE})
    try:
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:
        print("ntfy failed", e)


if __name__ == "__main__":
    run()
