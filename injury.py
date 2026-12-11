"""Injury Board (NBA, NFL, NCAAB, WNBA, NHL): bet against teams whose listed players the opening line is pricing as if they'll play.

  NCAAB  players valued like the NBA (40-minute games). Injury lists: ESPN's feed when it has them, plus the power
         conferences' availability reports (night-before lists) once conference play starts -- see conference_reports().
  WNBA   same as the NBA. Runs May-October; team ratings come from the board's own closing lines.
  NHL    moneylines. The "listed player" is a team's #1 goalie when ESPN shows him as the probable starter but not yet
         Confirmed: if the backup starts instead, the line moves toward the other team. Value = win-probability swing
         from #1 to backup (save percentages from box scores), chance of a backup start from his status, higher on the
         second night of a back-to-back.

Every 15 minutes (GitHub Actions):
  1. Games, lines and injury reports from ESPN (DraftKings lines).
  2. Player values in spread points from this season's ESPN box scores:
       NBA  value = K x (minutes / 48) x (Game Score per 36 - 10), last 10 appearances
       NFL  quarterbacks: value = K x (adjusted net yards per dropback - 3.0) x share of dropbacks, last 4 games
            skill players: value = K x 0.008 x scrimmage yards per game (a touchdown counts 20 yards), last 4 games
            (linemen and defenders don't show up in box-score yardage, so the NFL side only values QBs and skill players)
     K starts at a prior and is re-fit from how far lines actually move when a listed player is ruled out after the open.
  3. Our "everyone healthy" line: each team's market rating from this season's closing lines (read from the cukey
     repo), with players listed Out who were still playing recently taken off.
  4. For every listed player: chance he sits, P(out). Starts from his status and is updated from what actually
     happened to every recorded player at that status.
  5. LOCK (8am-midnight ET) while the line is still where it stood when the player was first listed (same number, our
     price within 2% win probability of it). Not tied to the opener: a player tagged questionable after the line has
     already moved for other reasons still counts, as long as the line hasn't reacted to him. The line at that moment
     must look like it prices him as playing:
       NBA  his props are posted on Prop Board's latest scan (the book expects him to play). If his teammates have
            props and he doesn't, the book has pulled him: pass. No prop data: the healthy-line check below.
       all  within 1.5 pts (NHL: 3% win chance) of our healthy line.
     And the expected CLV of betting against his team is +1% or better:
         expected CLV = slope per point x sum(P(out) x value) - the vig on our side
  6. NFL look-ahead lines: books post next week's lines before this week's games are played. Those don't count.
     An NFL game's opener is the first line seen after BOTH teams' previous games are final; ESPN's "open" and any
     line from before that are ignored, and nothing locks until that line exists.
  7. Grade: live CLV every run, final CLV at the last line before kickoff, result at the final. Push alerts via ntfy.
"""
import json
import math
import os
import re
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
API = "https://site.api.espn.com/apis/site/v2/sports/{path}"

SPORTS = {
    "nba": dict(label="NBA", path="basketball/nba", season="2026-10-01", ahead_days=1, horizon_h=36, slope=0.033, K0=0.32, K_lo=0.15, K_hi=1.0,
                prior={"questionable": 0.35, "day-to-day": 0.30, "game-time decision": 0.40, "doubtful": 0.75}, lookahead=False, min_games=50),
    "nfl": dict(label="NFL", path="football/nfl", season="2026-09-01", ahead_days=7, horizon_h=24 * 8, slope=0.030, K0=1.0, K_lo=0.4, K_hi=2.0,
                prior={"questionable": 0.30, "doubtful": 0.85}, lookahead=True, min_games=40),
    "ncaab": dict(label="NCAAB", path="basketball/mens-college-basketball", season="2026-11-01", ahead_days=1, horizon_h=36, slope=0.032,
                  K0=0.40, K_lo=0.15, K_hi=1.2, mins=40, prior={"questionable": 0.35, "game-time decision": 0.40, "doubtful": 0.75, "probable": 0.08},
                  lookahead=False, min_games=300),
    "wnba": dict(label="WNBA", path="basketball/wnba", season="2027-05-01", ahead_days=1, horizon_h=36, slope=0.033, K0=0.40, K_lo=0.15, K_hi=1.2,
                 mins=40, prior={"questionable": 0.35, "day-to-day": 0.30, "game-time decision": 0.40, "doubtful": 0.75}, lookahead=False, min_games=40),
    "nhl": dict(label="NHL", path="hockey/nhl", season="2026-10-01", ahead_days=1, horizon_h=36, slope=1.0, K0=0.6, K_lo=0.2, K_hi=1.5,
                mkt="ml", kind="hockey", normal=0.03, min_value=0.02, unit="win%",
                prior={"expected": 0.12, "likely": 0.20, "projected": 0.20, "unconfirmed": 0.25}, b2b=0.25, lookahead=False, min_games=150),
}
for _k, _s in SPORTS.items():
    _s.setdefault("kind", "football" if _k == "nfl" else "basketball")
    _s.setdefault("mkt", "spread")
    _s.setdefault("mins", 48)
    _s.setdefault("normal", 1.5)
    _s.setdefault("min_value", 1.0)
    _s.setdefault("unit", "pts")
PRIOR_W = 20             # P(out) prior is worth this many recorded players
K_W = 30                 # K prior is worth this many recorded line moves
NORMAL = 1.5             # opener within this many points of our healthy line = "priced as if he plays"
MIN_EXP = 0.01           # lock at +1% expected CLV
MIN_VALUE = 1.0          # ignore players worth less than this
PRICE_TOL = 0.02         # line unmoved: our side's price no more than this worse (win prob) than when the player was listed
PROPS_URL = "https://raw.githubusercontent.com/michaelmoshier1-rgb/prop-board/main/data/lines/{d}.json"
PROPS_FRESH_H = 14       # ignore a Prop Board scan older than this
NFL_GAME_H = 4           # an NFL game is over this many hours after kickoff (for the look-ahead rule)
UNIT = 1.0
SIG_MIN_PTS = 1.0        # Signal model: a drift of at least this many points ...
SIG_FRAC = 0.35          # ... or this share of the player's value, whichever is bigger
SIG_IN_MIN_VALUE = 2.0   # "plays" calls only for players worth this much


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
    os.makedirs(os.path.dirname(os.path.join(DATA, name)), exist_ok=True)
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

def scoreboard(sp, day):
    out = []
    for ev in get(API.format(path=SPORTS[sp]["path"]) + f"/scoreboard?dates={day.strftime('%Y%m%d')}&limit=100").get("events") or []:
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
        if SPORTS[sp]["mkt"] == "ml":                 # moneyline: the "line" is always 0, the prices carry it
            line = lambda when: [0.0, num(dget(o, "moneyline", "home", when, "odds")), num(dget(o, "moneyline", "away", when, "odds"))]
        else:
            line = lambda when: [num(dget(o, "pointSpread", "home", when, "line")), num(dget(o, "pointSpread", "home", when, "odds")),
                                 num(dget(o, "pointSpread", "away", when, "odds"))]
        probs = {}
        for side, X in (("home", H), ("away", A)):
            for pb in X.get("probables") or []:
                if "goalie" in str(pb.get("name") or "").lower() and dget(pb, "athlete", "id"):
                    probs[side] = dict(id=str(dget(pb, "athlete", "id")), name=dget(pb, "athlete", "displayName") or "",
                                       status=str(dget(pb, "status", "name") or "Expected"))
        cur, opn = line("close"), line("open")
        out.append(dict(id=str(ev["id"]), start=datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(ET).isoformat(timespec="minutes"),
                        state="final" if st.get("completed") else ("live" if st.get("state") == "in" else "pre"),
                        home=team(H), away=team(A), tv=next((b["names"][0] for b in c.get("broadcasts") or [] if b.get("names")), None),
                        neutral=bool(c.get("neutralSite")), probables=probs,
                        cur=cur if cur[0] is not None and cur[1] and cur[2] else None,
                        open=opn if opn[0] is not None and opn[1] and opn[2] else None,
                        score=[num(H.get("score")), num(A.get("score"))] if st.get("completed") else None))
    return out


def injuries(sp):
    rep = {}
    for t in get(API.format(path=SPORTS[sp]["path"]) + "/injuries").get("injuries") or []:
        tid = str(t.get("id") or dget(t, "team", "id") or "")
        for r in t.get("injuries") or []:
            a = r.get("athlete") or {}
            aid = pid(a)
            st = str(r.get("status") or dget(r, "type", "description") or "").strip()
            if tid and aid and st:
                rep.setdefault(tid, []).append(dict(id=aid, name=a.get("displayName") or "", pos=dget(a, "position", "abbreviation") or "",
                                                     status=st, note=dget(r, "details", "type") or ""))
    return rep


def _pair(v, sep):
    p = [num(x) or 0.0 for x in str(v or f"0{sep}0").split(sep)[:2]]
    return (p + [0.0, 0.0])[:2]


def box(sp, gid):
    """{team_id: {aid: [name, stats...]}}.  Basketball: [minutes, game score] (didn't play: [0, 0]).
    NHL goalies: [shots against, goals against, minutes].
    NFL stats: [dropbacks, net pass value, scrimmage value] for every player in the box score (all zeros = defense or special teams)."""
    sm = get(API.format(path=SPORTS[sp]["path"]) + f"/summary?event={gid}")
    out = {}
    for blk in dget(sm, "boxscore", "players") or []:
        tid = str(dget(blk, "team", "id") or "")
        T = out.setdefault(tid, {})
        for cat in blk.get("statistics") or []:
            keys, nmc = cat.get("keys") or [], cat.get("name") or ""
            for a in cat.get("athletes") or []:
                aid = str(dget(a, "athlete", "id") or "")
                if not aid:
                    continue
                v = dict(zip(keys, a.get("stats") or []))
                nm = dget(a, "athlete", "displayName") or ""
                f = lambda k: num(v.get(k)) or 0.0
                if SPORTS[sp]["kind"] == "hockey":
                    if nmc == "goalies":
                        toi = str(v.get("timeOnIce") or "0:00").split(":")
                        mins = (num(toi[0]) or 0.0) + (num(toi[1]) or 0.0) / 60 if len(toi) > 1 else (num(toi[0]) or 0.0)
                        T[aid] = [nm, f("shotsAgainst"), f("goalsAgainst"), round(mins, 1)]
                    continue
                if SPORTS[sp]["kind"] == "basketball":
                    if a.get("didNotPlay") or not v:
                        T[aid] = [nm, 0.0, 0.0]
                        continue
                    fgm, fga = _pair(v.get("fieldGoalsMade-fieldGoalsAttempted"), "-")
                    ftm, fta = _pair(v.get("freeThrowsMade-freeThrowsAttempted"), "-")
                    gs = (f("points") + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * f("offensiveRebounds") + 0.3 * f("defensiveRebounds")
                          + f("steals") + 0.7 * f("assists") + 0.7 * f("blocks") - 0.4 * f("fouls") - f("turnovers"))
                    T[aid] = [nm, round(f("minutes"), 1), round(gs, 1)]
                else:
                    e = T.setdefault(aid, [nm, 0.0, 0.0, 0.0])
                    if nmc == "passing":
                        _, att = _pair(v.get("completions/passingAttempts"), "/")
                        sk, sky = _pair(v.get("sacks-sackYardsLost"), "-")
                        e[1] += att + sk
                        e[2] += f("passingYards") + 20 * f("passingTouchdowns") - 45 * f("interceptions") - sky
                    elif nmc == "rushing":
                        e[3] += f("rushingYards") + 20 * f("rushingTouchdowns")
                    elif nmc == "receiving":
                        e[3] += f("receivingYards") + 20 * f("receivingTouchdowns")
    return out


# ---------------- model pieces ----------------

def player_values(sp, players, K):
    """{key: dict(value, detail, name, team)} for every player with enough recent games."""
    out = {}
    for key, p in players.items():
        if not key.startswith(sp + ":"):
            continue
        kind = SPORTS[sp]["kind"]
        if kind == "hockey":
            starts = [g for g in sorted(p["g"], reverse=True) if g[3] >= 40][:15]
            if len(starts) < 3:
                continue
            sa, ga = sum(g[1] for g in starts), sum(g[2] for g in starts)
            svp = (sa - ga + 0.900 * 300) / (sa + 300)        # shrunk toward a league-average .900 over 300 shots
            out[key] = dict(value=0.0, a=round(svp, 3), b=len(starts), name=p["n"], team=p["t"], svp=svp, last=starts[0][0])
        elif kind == "basketball":
            apps = [g for g in sorted(p["g"], reverse=True) if g[1] > 0][:10]
            if len(apps) < 3:
                continue
            mins = sum(g[1] for g in apps)
            mavg, gs36 = mins / len(apps), (sum(g[2] for g in apps) / mins * 36 if mins else 0.0)
            out[key] = dict(value=round(K * (mavg / SPORTS[sp]["mins"]) * max(0.0, gs36 - 10.0), 2), a=round(mavg, 1), b=round(gs36, 1),
                            name=p["n"], team=p["t"])
        else:
            apps = sorted(p["g"], reverse=True)[:4]
            if len(apps) < 2:
                continue
            db, pv, sv = (sum(g[i] for g in apps) for i in (1, 2, 3))
            n = len(apps)
            if db >= 15 * n:                               # a starting quarterback over these games
                anya = pv / db if db else 0.0
                share = min(1.0, db / n / 34)
                v = K * max(0.0, anya - 3.0) * share
                out[key] = dict(value=round(v, 2), a=round(anya, 1), b=round(db / n, 1), name=p["n"], team=p["t"], qb=True)
            elif sv > 0:
                out[key] = dict(value=round(K * 0.008 * sv / n, 2), a=round(sv / n, 1), b=None, name=p["n"], team=p["t"], qb=False)
    return out


def market_ratings(sp, cukey_games, before, own=()):
    """Team ratings from this season's closing lines (Cukey's, else the board's own last line before tip).
    Spreads: home margin = r_home - r_away + hfa.  Moneylines: log-odds of the home team's no-vig win chance."""
    S, ml = SPORTS[sp], SPORTS[sp]["mkt"] == "ml"
    def target(g):
        c = (g.get("close") or {}).get("ml" if ml else "spread")
        if not c:
            return None
        if ml:
            if not c[0] or not c[1]:
                return None
            q = prob(c[0]) / (prob(c[0]) + prob(c[1]))
            return math.log(q / (1 - q))
        return -c[0] if c[0] is not None else None
    rows = [g for g in cukey_games if S["season"] <= g["start"] < before and target(g) is not None]
    if len(rows) < S["min_games"]:
        rows = [g for g in own if S["season"] <= g["start"] < before and target(g) is not None]
    teams = sorted({t for g in rows for t in (g["home"]["id"], g["away"]["id"])})
    if len(rows) < S["min_games"]:
        return {}, 0.0
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    X = np.zeros((len(rows) + n, n + 1))
    y = np.zeros(len(rows) + n)
    for k, g in enumerate(rows):
        X[k, ix[g["home"]["id"]]], X[k, ix[g["away"]["id"]]] = 1, -1
        X[k, n] = 0.0 if g.get("neutral") else 1.0
        y[k] = target(g)
    for i in range(n):
        X[len(rows) + i, i] = 1.0
    sol = np.linalg.lstsq(X, y, rcond=None)[0]
    return {t: float(sol[i]) for t, i in ix.items()}, float(sol[n])


def p_out(learn, sp, status):
    s = status.lower()
    for k, pr in SPORTS[sp]["prior"].items():
        if k in s:
            n, o = learn["status"][sp].get(k, [0, 0])
            return (pr * PRIOR_W + o) / (PRIOR_W + n), k
    return None, None


def k_value(learn, sp):
    S, mv = SPORTS[sp], learn["moves"][sp]             # [value at K=1, line move toward the other team]
    if len(mv) < K_W:
        return S["K0"]
    su, sm = sum(u * u for u, _ in mv), sum(u * m for u, m in mv)
    k = sm / su if su else S["K0"]
    return float(min(S["K_hi"], max(S["K_lo"], (S["K0"] * K_W + k * len(mv)) / (K_W + len(mv)))))


def fresh_from(g, sched):
    """NFL: the moment both teams' previous games are over (lines before this are look-ahead lines). None = not yet."""
    t0 = datetime.fromisoformat(g["start"])
    last = None
    for tid in (g["home"]["id"], g["away"]["id"]):
        prev = [x for x in sched if tid in (x["home"]["id"], x["away"]["id"]) and x["id"] != g["id"] and datetime.fromisoformat(x["start"]) < t0]
        if not prev:
            continue
        p = max(prev, key=lambda x: x["start"])
        end = datetime.fromisoformat(p["start"]) + timedelta(hours=NFL_GAME_H)
        if not p.get("done") and end > now_et():
            return None                                  # still to play (or playing) its previous game
        last = end if last is None or end > last else last
    return last or (t0 - timedelta(days=14))


def opener_of(sp, g, sched):
    """(opening line, why-not). NBA: ESPN's opener, else the first line we saw. NFL: first line seen after the look-ahead window."""
    if not SPORTS[sp]["lookahead"]:
        return g.get("open") or (g["snaps"][0][1:] if g.get("snaps") else None), None
    ff = fresh_from(g, sched)
    if ff is None:
        return None, "look-ahead line: a team's previous game isn't final yet"
    ok = [s for s in g.get("snaps") or [] if datetime.fromisoformat(s[0]) >= ff]
    if not ok:
        return None, "waiting for the first line after both teams' last games"
    return ok[0][1:], None


def strength(sp, snap):
    """How strong the line makes the home team: minus the home spread, or the home team's no-vig win chance."""
    if SPORTS[sp]["mkt"] == "ml":
        return prob(snap[2]) / (prob(snap[2]) + prob(snap[3]))
    return -snap[1]


def goalie_watch(sp, S, games, vals, sched, stamp, K):
    """NHL: list a team's #1 goalie when ESPN has him as the probable starter but not Confirmed. If someone else becomes
    the probable starter, the #1 is marked Out (that's the line move we're betting on)."""
    by_team = {}
    for key, v in vals.items():
        by_team.setdefault(v["team"], []).append((key.split(":", 1)[1], v))
    for g in games.values():
        if g.get("sport") != sp or g.get("state") != "pre":
            continue
        day = g["start"][:10]
        prev_day = (datetime.fromisoformat(g["start"]) - timedelta(days=1)).strftime("%Y-%m-%d")
        for side in ("home", "away"):
            tid = g[side]["id"]
            gl = sorted(by_team.get(tid, []), key=lambda x: (-x[1]["b"], x[1]["last"]), reverse=False)
            gl = sorted(gl, key=lambda x: (x[1]["b"], x[1]["last"]), reverse=True)
            if not gl:
                continue
            top_id, top = gl[0]
            back_svp = gl[1][1]["svp"] if len(gl) > 1 else 0.895
            value = round(max(0.0, K * (top["svp"] - back_svp) * 28 * 0.15), 4)   # win-chance swing: save% gap x shots x win chance per goal
            b2b = any(x["start"][:10] == prev_day and tid in (x["home"]["id"], x["away"]["id"]) for x in sched)
            pr = (g.get("probables") or {}).get(side)
            e = g["inj"].get(top_id)
            if pr and pr["id"] == top_id:
                st = f"{pr['status']} starter"
                e = g["inj"].setdefault(top_id, dict(side=side, name=top["name"], pos="G", note="", hist=[]))
                e.update(v=value, b2b=b2b, backup=gl[1][1]["name"] if len(gl) > 1 else "backup")
                if not e["hist"] or e["hist"][-1][1] != st:
                    e["hist"].append([stamp, st])
            elif pr and e and e["hist"] and not e["hist"][-1][1].startswith("Out"):
                e["hist"].append([stamp, f"Out ({pr['name']} starting)"])


def conference_reports(sp):
    """NCAAB: the power conferences' availability reports, {team_id: [dict(id, name, pos, status, note)]}.
    The reports start with conference play (late December / January). Readers go here once their published format
    can be checked against a real report; until then this returns nothing and NCAAB lists come from ESPN's feed only."""
    return {}


def _norm(n):
    n = re.sub(r"[^a-z ]", "", (n or "").lower().replace("-", " "))
    return " ".join(w for w in n.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def load_props(now):
    """Prop Board's latest NBA prop scan: {(home name, away name): {"home": {player names}, "away": {...}}}."""
    out = {}
    for d in (now.date(), now.date() + timedelta(days=1)):
        try:
            x = get(PROPS_URL.format(d=d.strftime("%Y-%m-%d")), tries=1)
        except Exception:
            continue
        try:
            age = (now - datetime.fromisoformat(x["fetched_at"]).astimezone(ET)).total_seconds() / 3600
        except Exception:
            age = 99
        if age > PROPS_FRESH_H:
            continue
        for ev in x.get("events") or []:
            sides = {"home": set(), "away": set()}
            for p in ev.get("props") or []:
                if p.get("team_side") in sides:
                    sides[p["team_side"]].add(_norm(p.get("name")))
            out[(_norm(ev.get("home_name")), _norm(ev.get("away_name")))] = sides
    return out


def props_status(props, g, name, side):
    """'posted' (the book expects him to play), 'pulled' (teammates have props, he doesn't), or None (no prop data)."""
    ev = props.get((_norm(g["home"].get("name")), _norm(g["away"].get("name"))))
    if not ev:
        return None
    team = ev.get(side) or set()
    if _norm(name) in team:
        return "posted"
    return "pulled" if len(team) >= 3 else None


def listed_at(e, learn, sp):
    """When the player's current listing began: the first status with a sit-chance since he was last off the report / confirmed."""
    t = None
    for stamp, st in e.get("hist") or []:
        if p_out(learn, sp, st)[1]:
            t = t or stamp
        else:
            t = None
    return t


def line_when(g, t, floor=None):
    """The line in effect at time t (the first line we saw if t is earlier), never earlier than floor (NFL look-ahead)."""
    snaps = [s for s in g["snaps"] if floor is None or datetime.fromisoformat(s[0]) >= floor]
    if not snaps:
        return None, None
    before = [s for s in snaps if t and s[0] <= t]
    s = before[-1] if before else snaps[0]
    return s[1:], s[0]


def clv_of(b, c):
    """Our side's no-vig win chance at line c (moved by the sport's slope per point from the locked number) minus what our price paid."""
    if not c or c[0] is None or not c[1] or not c[2]:
        return None
    q = prob(c[1]) / (prob(c[1]) + prob(c[2]))
    q = q if b["side"] == "home" else 1 - q
    pts = (b["line"] - c[0]) if b["side"] == "home" else (c[0] - b["line"])
    return round(q + pts * SPORTS[b["sport"]]["slope"] - prob(b["price"]), 4)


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
            save(path, hist)
    return {"date": day, "points": hist}


def migrate(games, players, bets, learn):
    """Files from the NBA-only version: tag everything NBA and key it by sport."""
    pre = lambda k: k if k.split(":", 1)[0] in SPORTS else f"nba:{k}"
    games = {pre(k): dict(g, sport=g.get("sport", "nba")) for k, g in games.items()}
    players = {pre(k): p for k, p in players.items()}
    bets = {pre(k): dict(b, key=pre(k), sport=b.get("sport", "nba")) for k, b in bets.items()}
    st, mv, bx = learn.get("status"), learn.get("moves"), learn.get("boxed")
    if not (isinstance(st, dict) and "nba" in st):
        learn["status"] = {"nba": st if isinstance(st, dict) else {}}
    if not isinstance(mv, dict):
        learn["moves"] = {"nba": mv or []}
    if not isinstance(bx, dict):
        learn["boxed"] = {"nba": bx or []}
    for s in SPORTS:
        for k in ("status", "moves", "boxed"):
            learn[k].setdefault(s, {} if k == "status" else [])
    return games, players, bets, learn


# ---------------- main ----------------

def run():
    now = now_et()
    stamp = now.isoformat(timespec="minutes")
    games, players, bets, learn = migrate(load("games.json", {}), load("players.json", {}), load("bets.json", {}), load("learn.json", {}))
    signals = load("signals.json", {})
    view, models = [], {}
    try:
        props = load_props(now)
    except Exception as ex:
        print("props failed", ex)
        props = {}
    for sp, S in SPORTS.items():
        try:
            v, md = run_sport(sp, S, now, stamp, games, players, bets, learn, props if sp == "nba" else None, signals)
            view += v
            models[sp] = md
        except Exception as ex:
            print(sp, "failed", repr(ex))
    grade(games, bets, now, stamp)
    grade(games, signals, now, stamp)
    for sg in signals.values():
        g = games.get(f"{sg['sport']}:{sg['gid']}") or {}
        if sg.get("played") is None and "played" in g:
            mins = g["played"].get(sg["pid"])
            sg["played"] = bool(mins and mins > 0)
            sg["right"] = (sg["call"] == "out") != sg["played"]
    learn_from(games, players, bets, learn, stamp)
    clv_today = intraday(bets, now)
    watch = watchlist(games, bets)
    hist = learn.setdefault("conf_hist", {})
    history = []
    for sp in SPORTS:
        if sp not in models:
            continue
        ev = confidence(bets, sp)
        models[sp]["eval"] = ev
        h = hist.setdefault(sp, {})
        if ev["p"] is not None:
            h[now.strftime("%Y-%m-%d")] = ev["p"]           # one point a day: the day's latest
        history += [dict(sport=sp, mkt=SPORTS[sp]["mkt"], date=d, p=p) for d, p in sorted(h.items())]
    sev = confidence({k: dict(v, sport="signal") for k, v in signals.items()}, "signal")
    sh = hist.setdefault("signal", {})
    if sev["p"] is not None:
        sh[now.strftime("%Y-%m-%d")] = sev["p"]
    history += [dict(sport="signal", mkt="spread", date=d, p=p) for d, p in sorted(sh.items())]
    done = [v for v in signals.values() if v.get("right") is not None]
    models["signal"] = dict(label="Signal Model", mkt="spread", tracking=True, eval=sev,
                            calls=dict(n=len(done), right=sum(1 for v in done if v["right"]),
                                       out=sum(1 for v in done if v["call"] == "out"), out_right=sum(1 for v in done if v["call"] == "out" and v["right"])),
                            rules=dict(pts=SIG_MIN_PTS, frac=SIG_FRAC, in_min=SIG_IN_MIN_VALUE))
    cut = (now - timedelta(days=45)).isoformat()
    games = {k: g for k, g in games.items() if g.get("start", "") >= cut}
    save("games.json", games)
    save("players.json", players)
    save("bets.json", bets)
    save("signals.json", signals)
    save("learn.json", learn)
    os.makedirs(DOCS, exist_ok=True)
    json.dump(dict(updated=stamp, bets=sorted(bets.values(), key=lambda b: (b["date"], b["start"], b["key"])), clv_today=clv_today, watch=watch, history=history,
                   signals=sorted(signals.values(), key=lambda b: (b["date"], b["at"]), reverse=True)[:150],
                   games=sorted(view, key=lambda r: r["start"]), models=models,
                   rules=dict(normal=NORMAL, min_exp=MIN_EXP, min_value=MIN_VALUE, prior_w=PRIOR_W, K_need=K_W, props_games=len(props))),
              open(os.path.join(DOCS, "data.json"), "w"), separators=(",", ":"))
    print(stamp, "games", len(view), "bets", len(bets))


def run_sport(sp, S, now, stamp, games, players, bets, learn, props=None, signals=None):
    ml = S["mkt"] == "ml"
    props = props or {}
    cdir = os.path.join(CUKEY, "data", "games", sp)
    cukey = {}
    for f in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        try:
            cukey.update(json.load(open(os.path.join(cdir, f))))
        except Exception:
            pass

    # 1. box scores for every finished game this season we haven't read (first run: the whole season)
    done = set(learn["boxed"][sp])
    mine = {k.split(":", 1)[1]: g for k, g in games.items() if g.get("sport") == sp}
    need = [g["id"] for g in cukey.values() if g["start"] >= S["season"] and g.get("result") and g["id"] not in done]
    need += [gid for gid, g in mine.items() if g.get("state") == "final" and gid not in done and gid not in need]
    def grab(gid):
        try:
            return gid, box(sp, gid)
        except Exception:
            return gid, None
    with ThreadPoolExecutor(8) as ex:
        for gid, bx in ex.map(grab, need[:400]):
            if bx is None:
                continue
            day = (cukey.get(gid) or mine.get(gid) or {}).get("start", stamp)[:10]
            for tid, ps in bx.items():
                for aid, row in ps.items():
                    p = players.setdefault(f"{sp}:{aid}", dict(n=row[0], t=tid, g=[]))
                    p["n"], p["t"] = row[0] or p["n"], tid
                    if not any(x[0] == day for x in p["g"]):
                        p["g"].append([day] + row[1:])
                        p["g"] = sorted(p["g"])[-30:]
            done.add(gid)
            if gid in mine:
                col = {"basketball": 1, "hockey": 3}.get(S["kind"])
                mine[gid]["played"] = {aid: (row[col] if col else 1) for ps in bx.values() for aid, row in ps.items()}
    learn["boxed"][sp] = sorted(done)

    K = k_value(learn, sp)
    vals = player_values(sp, players, K)
    own = []                                              # the board's own last line before tip, for sports Cukey doesn't track
    for g in games.values():
        if g.get("sport") == sp and g.get("state") == "final" and g.get("snaps"):
            c = g["snaps"][-1]
            own.append(dict(start=g["start"], home=g["home"], away=g["away"], neutral=g.get("neutral"),
                            close={"ml": [c[2], c[3]]} if S["mkt"] == "ml" else {"spread": [c[1], c[2], c[3]]}))
    ratings, hfa = market_ratings(sp, list(cukey.values()), now.isoformat(), own)

    # 2. lines and injury reports for the games ahead
    for i in range(S["ahead_days"] + 1):
        day = now.date() + timedelta(days=i)
        try:
            for e in scoreboard(sp, day):
                g = games.setdefault(f"{sp}:{e['id']}", dict(id=e["id"], sport=sp, snaps=[], inj={}))
                if e["open"] and not g.get("open"):
                    g["open"] = e["open"]
                for k in ("start", "state", "home", "away", "tv", "score", "neutral", "probables"):
                    if e.get(k) is not None:
                        g[k] = e[k]
                if e["cur"] and e["state"] == "pre" and (not g["snaps"] or g["snaps"][-1][1:] != e["cur"]):
                    g["snaps"].append([stamp] + e["cur"])
        except Exception as ex:
            print(sp, "scoreboard failed", day, ex)
    # NFL: Cukey has watched these lines since they were posted; use its earlier snapshots too
    for g in games.values():
        if g.get("sport") == sp and g["id"] in cukey and S["lookahead"]:
            mine_t = {s[0] for s in g["snaps"]}
            extra = [[s[0]] + list(s[1:4]) for s in cukey[g["id"]].get("snaps") or [] if len(s) >= 4 and s[1] is not None and s[0] not in mine_t]
            if extra:
                g["snaps"] = sorted(g["snaps"] + extra)
    sched = [dict(id=g["id"], start=g["start"], home=g["home"], away=g["away"], done=bool(g.get("result"))) for g in cukey.values() if g.get("start")]
    sched += [dict(id=g["id"], start=g["start"], home=g["home"], away=g["away"], done=g.get("state") == "final")
              for g in games.values() if g.get("sport") == sp and g.get("start") and g["id"] not in cukey]
    if S["kind"] == "hockey":
        goalie_watch(sp, S, games, vals, sched, stamp, K)
        rep = None
    else:
        try:
            rep = injuries(sp)
        except Exception as ex:
            print(sp, "injuries failed", ex)
            rep = None
        if sp == "ncaab":
            for tid, lst in conference_reports(sp).items():
                have = {r["id"] for r in (rep or {}).get(tid, [])}
                rep = rep or {}
                rep.setdefault(tid, []).extend(r for r in lst if r["id"] not in have)
    for g in games.values():
        if g.get("sport") != sp or g.get("state") != "pre" or rep is None:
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
    for g in sorted((g for g in games.values() if g.get("sport") == sp), key=lambda g: g.get("start", "")):
        if g.get("state") != "pre" or not g.get("snaps"):
            continue
        tip = datetime.fromisoformat(g["start"])
        if tip < now or tip > now + timedelta(hours=S["horizon_h"]):
            continue
        cur = g["snaps"][-1][1:]
        opn, la = opener_of(sp, g, sched)
        h, a = g["home"]["id"], g["away"]["id"]
        healthy = ratings[h] - ratings[a] + (0.0 if g.get("neutral") else hfa) if h in ratings and a in ratings else None
        ml = S["mkt"] == "ml"
        sides = {"home": [], "away": []}
        out_adj = 0.0
        for aid, e in g["inj"].items():
            st = e["hist"][-1][1] if e["hist"] else ""
            if ml and e.get("v") is None:
                continue
            v = dict(value=e["v"]) if ml else vals.get(f"{sp}:{aid}")
            if not v:
                continue
            recent = sorted(players.get(f"{sp}:{aid}", {}).get("g", []), reverse=True)[:3]
            if not ml and "out" in st.lower() and any((x[1] > 0 if S["kind"] == "basketball" else True) for x in recent):
                out_adj += v["value"] * (1 if e["side"] == "home" else -1)
            po, bucket = p_out(learn, sp, st)
            if po is None or v["value"] < S["min_value"]:
                continue
            if ml and e.get("b2b"):
                po = min(0.9, po + S["b2b"])
            ps = props_status(props, g, e["name"], e["side"]) if sp in ("nba", "wnba") else None
            sides[e["side"]].append(dict(id=aid, name=e["name"], pos=e.get("pos"), status=st, bucket=bucket, value=v["value"], p=round(po, 3),
                                         b2b=bool(e.get("b2b")), since=listed_at(e, learn, sp), props=ps))
        if healthy is not None:
            if ml:
                healthy = 1 / (1 + math.exp(-healthy))          # home win chance, everyone normal
            else:
                healthy -= out_adj
        net = sum(x["p"] * x["value"] for x in sides["home"]) - sum(x["p"] * x["value"] for x in sides["away"])
        if not ml and signals is not None and 8 <= now.hour:
            signal_scan(sp, S, g, sides, signals, stamp, sched)
        row = dict(id=g["id"], sport=sp, start=g["start"], home=g["home"], away=g["away"], tv=g.get("tv"), open=opn, cur=cur,
                   healthy=(round(healthy, 3) if ml else round(-healthy, 1)) if healthy is not None else None, mkt=S["mkt"], listed=sides, ev=round(net, 2), why="", play=None, exp=None)
        locked = next((k for k in (f"{sp}:{g['id']}|home", f"{sp}:{g['id']}|away") if k in bets), None)
        if locked:
            b = bets[locked]
            row.update(why="locked", exp=b.get("exp"), play=dict(side=b["side"], team=b[b["side"]], line=b["line"] if b["side"] == "home" else -b["line"], price=b["price"]))
        elif abs(net) < 0.001:
            row["why"] = (("both teams' #1 goalies equally unconfirmed" if sides["home"] and sides["away"] else "no unconfirmed #1 goalie")
                          if ml else "no listed player worth 1+ pts")
        else:
            bet_home = net < 0                                  # bet against the side losing value
            price = cur[1] if bet_home else cur[2]
            q_nv = prob(cur[1]) / (prob(cur[1]) + prob(cur[2]))
            vig = prob(price) - (q_nv if bet_home else 1 - q_nv)
            exp = S["slope"] * abs(net) - vig
            row.update(exp=round(exp, 4), play=dict(side="home" if bet_home else "away", team=(g["home"] if bet_home else g["away"])["abbr"],
                                                     line=cur[0] if bet_home else -cur[0], price=price))
            listed = sides["away" if bet_home else "home"]
            key_p = max(listed, key=lambda x: x["p"] * x["value"])
            floor = fresh_from(g, sched) if S["lookahead"] else None
            ref, ref_t = line_when(g, key_p["since"], floor) if not la else (None, None)
            row.update(ref=ref, ref_at=ref_t, key=key_p["name"], props=key_p["props"])
            gap = None
            if ref is not None and healthy is not None:
                gap = (abs(prob(ref[1]) / (prob(ref[1]) + prob(ref[2])) - healthy) if ml else abs(-ref[0] - healthy))
            unit = (lambda x: f"{x * 100:.1f}% win chance") if ml else (lambda x: f"{x:.1f} pts")
            if la:
                row["why"] = la
            elif ref is None:
                row["why"] = "no line yet"
            elif key_p["props"] == "pulled":
                row["why"] = f"{key_p['name']}'s props are off the board: the book is already pricing him out"
            elif key_p["props"] != "posted" and healthy is None:
                row["why"] = "no healthy line yet"
            elif key_p["props"] != "posted" and gap > S["normal"]:
                row["why"] = (f"line when listed {unit(gap)} from our healthy line: the book is already pricing "
                              + ("a backup" if ml else "the injury"))
            elif key_p["props"] == "posted" and gap is not None and gap > 2 * S["normal"]:
                row["why"] = f"props posted, but the line is {unit(gap)} from our healthy line: something else is priced in"
            elif exp < MIN_EXP:
                row["why"] = f"expected CLV {exp * 100:+.1f}%: under +1%"
            elif not (cur[0] == ref[0] and prob(price) - prob(ref[1] if bet_home else ref[2]) <= PRICE_TOL):
                row["why"] = f"line has moved since {key_p['name']} was listed"
            elif now.hour < 8:
                row["why"] = "qualifies: locks at 8am"
            else:
                key = f"{sp}:{g['id']}|{'home' if bet_home else 'away'}"
                bets[key] = dict(ref=ref, ref_at=ref_t, props=key_p["props"], key=key, sport=sp, gid=g["id"], mkt=S["mkt"], side="home" if bet_home else "away", line=cur[0], price=price,
                                 cur=cur, edge=round(exp, 4), min_clv=MIN_EXP, exp=round(exp, 4), healthy=row["healthy"], vig=round(vig, 4),
                                 start=g["start"], date=g["start"][:10], game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                                 away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"]["logo"], home_logo=g["home"]["logo"],
                                 tv=g.get("tv"), units=UNIT, locked_at=stamp, players=[[x["name"], x["status"], x["value"], x["p"], x["id"]] for x in listed],
                                 clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
                row["why"] = "locked"
                notify(bets[key])
        view.append(row)

    status = {}
    for k, v in S["prior"].items():
        n, o = learn["status"][sp].get(k, [0, 0])
        status[k] = dict(prior=v, n=n, out=o, now=round((v * PRIOR_W + o) / (PRIOR_W + n), 3))
    top = sorted(vals.values(), key=lambda x: -x["value"])[:40]
    if ml:
        top = sorted(vals.values(), key=lambda x: -x["a"])[:40]
    md = dict(label=S["label"], K=round(K, 3), K_prior=S["K0"], moves=len(learn["moves"][sp]), status=status, slope=S["slope"],
              unit=S["unit"], mkt=S["mkt"], kind=S["kind"], normal=S["normal"], min_value=S["min_value"], b2b=S.get("b2b"),
              players=top, boxed=len(done), rated=len(ratings), lookahead=S["lookahead"])
    return view, md


def grade(games, bets, now, stamp):
    """Live CLV against the current line every run; final CLV at the last line before tip; result at the final."""
    for b in bets.values():
        g = games.get(f"{b['sport']}:{b['gid']}") or {}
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


def learn_from(games, players, bets, learn, stamp):
    """After each final: how often each status actually sat, and how far lines moved when a listed player was ruled out."""
    for g in games.values():
        sp = g.get("sport")
        if sp not in SPORTS or g.get("state") != "final" or g.get("learned") or "played" not in g:
            continue
        K = k_value(learn, sp)
        vals = player_values(sp, {k: p for k, p in players.items() if k.split(":", 1)[1] in g["inj"]}, K)
        for aid, e in g["inj"].items():
            if f"{sp}:{aid}" not in players:
                continue                                   # never in a box score (NFL linemen): can't tell whether he played
            first = next((s for _, s in e["hist"] if s != "off report"), None)
            po, bucket = p_out(learn, sp, first or "")
            if bucket:
                n, o = learn["status"][sp].get(bucket, [0, 0])
                sat = (g["played"].get(aid) or 0) < (40 if SPORTS[sp]["kind"] == "hockey" else 0.01)
                learn["status"][sp][bucket] = [n + 1, o + (1 if sat else 0)]
            ruled = [t for t, s in e["hist"] if "out" in s.lower()]
            v = dict(value=e["v"]) if e.get("v") is not None else vals.get(f"{sp}:{aid}")
            if bucket and ruled and g.get("snaps") and v and v["value"] and K:
                before = [s for s in g["snaps"] if s[0] < ruled[0]]
                if before:
                    mv = (strength(sp, before[-1]) - strength(sp, g["snaps"][-1])) * (1 if e["side"] == "home" else -1)
                    learn["moves"][sp].append([round(v["value"] / K, 4), round(mv, 4)])
        g["learned"] = stamp


def signal_scan(sp, S, g, sides, signals, stamp, sched):
    """Signal model (tracking only, never bets): for each listed player still undecided, watch how far his team's line
    has moved since he was listed. A move against his team of max(1 pt, 35% of his value), or his props getting pulled,
    is a call that he sits: paper-bet against his team. The same move toward his team (players worth 2+ pts) is a call
    that he plays: paper-bet his team. One call per player per game, logged at the current line and price."""
    floor = fresh_from(g, sched) if S["lookahead"] else None
    cur = g["snaps"][-1][1:]
    for side in ("home", "away"):
        for x in sides[side]:
            key = f"{sp}:{g['id']}|{x['id']}"
            e = g["inj"].get(x["id"]) or {}
            pr = e.setdefault("props_seen", [])
            if x.get("props") and (not pr or pr[-1] != x["props"]):
                pr.append(x["props"])
            if key in signals or not x.get("since"):
                continue
            ref, _ = line_when(g, x["since"], floor)
            if ref is None:
                continue
            drift = (strength(sp, g["snaps"][-1]) - strength(sp, [None] + list(ref))) * (1 if side == "home" else -1)   # + = his team stronger
            need = max(SIG_MIN_PTS, SIG_FRAC * x["value"])
            pulled = x.get("props") == "pulled" and "posted" in pr
            if drift <= -need or pulled:
                call, bet_side = "out", ("away" if side == "home" else "home")
            elif drift >= need and x["value"] >= SIG_IN_MIN_VALUE:
                call, bet_side = "in", side
            else:
                continue
            signals[key] = dict(key=key, sport=sp, gid=g["id"], mkt="spread", side=bet_side, line=cur[0],
                                price=cur[1] if bet_side == "home" else cur[2], units=1.0, call=call, pid=x["id"], player=x["name"],
                                team=g[side]["abbr"], status=x["status"], value=x["value"], drift=round(drift, 2), need=round(need, 2),
                                why=("props pulled" if pulled and drift > -need else f"line moved {abs(drift):.1f} pts " + ("against" if call == "out" else "toward") + f" {g[side]['abbr']}"),
                                ref=ref, since=x["since"], at=stamp, start=g["start"], date=g["start"][:10],
                                game=f"{g['away']['abbr']} @ {g['home']['abbr']}", away=g["away"]["abbr"], home=g["home"]["abbr"],
                                clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, played=None, right=None)


def confidence(bets, sp):
    """Model confidence: the chance the sport's true CLV is above zero, from its graded bets (final CLV at the close).
    p = normal CDF of (shrunk mean / standard error). The mean is pulled toward zero as if there were 20 extra
    break-even bets, and the per-bet spread is floored at 6%, so a few lucky bets can't look proven."""
    c = [b["clv"] for b in bets.values() if b.get("sport") == sp and b.get("close_final") and b.get("clv") is not None]
    daily = {}
    for b in bets.values():
        if b.get("sport") == sp:
            daily[b["date"]] = daily.get(b["date"], 0) + 1
    out = dict(clv_n=len(c), clv=round(sum(c) / len(c), 4) if c else None, p=None, se=None,
               daily=[dict(d=d, n=n) for d, n in sorted(daily.items())])
    if len(c) >= 2:
        m = sum(c) / len(c)
        sd = max(0.06, (sum((x - m) ** 2 for x in c) / (len(c) - 1)) ** 0.5)
        k = 20                                            # starts as if it had 20 break-even bets: confidence has to be earned
        mp, se = m * len(c) / (len(c) + k), sd / (len(c) + k) ** 0.5
        out.update(p=round(0.5 * (1 + math.erf(mp / se / 2 ** 0.5)), 4), se=round(se, 4))
    return out


def watchlist(games, bets):
    """Every player behind a bet still in play, his status now, and the CLV if he's ruled out."""
    watch = []
    for b in sorted(bets.values(), key=lambda b: b["start"]):
        if b["result"] != "pending":
            continue
        g = games.get(f"{b['sport']}:{b['gid']}") or {}
        opp = "away" if b["side"] == "home" else "home"
        for p in b["players"]:
            nm, st0, v, po = p[:4]
            aid = p[4] if len(p) > 4 else None
            e = (g.get("inj") or {}).get(aid) or {}
            now_st = e["hist"][-1][1] if e.get("hist") else st0
            played = (g.get("played") or {}).get(aid)
            vig = b.get("vig", 0.024)
            watch.append(dict(key=b["key"], sport=b["sport"], gid=b["gid"], start=b["start"], away=b["away"], home=b["home"], away_logo=b["away_logo"],
                              home_logo=b["home_logo"], bet_side=b["side"], line=b["line"], price=b["price"], player=nm, team=b[opp],
                              status_lock=st0, status=now_st, value=v, p=po,
                              clv_out=round(v * SPORTS[b["sport"]]["slope"] - vig, 4), clv_plays=round(-vig, 4), exp=b.get("exp"), live_clv=b.get("live_clv"),
                              outcome="out" if "out" in now_st.lower() or played == 0 else ("playing" if played else ("cleared" if now_st == "off report" else "waiting"))))
    return watch


def notify(b):
    if not TOPIC:
        return
    who = ", ".join(f"{p[0]} {p[1][:1]} ({p[2]:.1f} pts, {p[3] * 100:.0f}% out)" for p in b["players"][:3])
    team, ln = (b["home"], b["line"]) if b["side"] == "home" else (b["away"], -b["line"])
    unit = "% win" if b.get("mkt") == "ml" else " pts"
    who = ", ".join(f"{p[0]} {p[1]} ({p[2] * 100:.1f}% win, {p[3] * 100:.0f}% backup)" if b.get("mkt") == "ml" else
                    f"{p[0]} {p[1][:1]} ({p[2]:.1f} pts, {p[3] * 100:.0f}% out)" for p in b["players"][:3])
    bet = f"{team} ML ({b['price']:+g})" if b.get("mkt") == "ml" else f"{team} {ln:+g} ({b['price']:+g})"
    body = f"{bet} · {b['units']:g}u\n{who}"
    req = urllib.request.Request(f"https://ntfy.sh/{TOPIC}", data=body.encode(), method="POST",
                                 headers={"Title": f"{SPORTS[b['sport']]['label']} - Injury play", "Tags": "ambulance", "Click": PAGE})
    try:
        urllib.request.urlopen(req, timeout=15).read()
    except Exception as e:
        print("ntfy failed", e)


if __name__ == "__main__":
    run()
