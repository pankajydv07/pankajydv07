#!/usr/bin/env python3
"""Render the profile artwork and refresh the live parts of README.md.

    python scripts/render.py          # fetch from GitHub, then render
    python scripts/render.py --cached # render from data/github.json only

Standard library only. Edit profile.json to change the project cards.
A failed request keeps the previous value, so the page never goes blank.
"""
import base64, collections, datetime as dt, json, math, os, pathlib, random, re, sys
import urllib.parse, urllib.request
from html import escape

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
CACHE = ROOT / "data" / "github.json"
CFG = json.loads((ROOT / "profile.json").read_text())

THEMES = {
    "dark": dict(bg="#0C1117", card="#11171F", line="#27313C", ink="#F2F5F8", soft="#A3B0BD",
                 dim="#3B4855", accent="#FF7D47"),
    "light": dict(bg="#F6F8FA", card="#FFFFFF", line="#D5DCE3", ink="#10161C", soft="#51606E",
                  dim="#B4C0CB", accent="#C8430A"),
}


# ---------------------------------------------------------------- data

def api(path, body=None):
    req = urllib.request.Request("https://api.github.com/" + path,
                                 data=json.dumps(body).encode() if body else None)
    req.add_header("Accept", "application/vnd.github+json")
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fetch_repos():
    q = urllib.parse.quote("user:" + CFG["login"])
    found = api(f"search/repositories?q={q}&per_page=100")
    if found["incomplete_results"] or not found["items"]:
        raise RuntimeError("incomplete repository search")
    keep = [r for r in found["items"] if not r["private"] and not r["fork"] and r["name"] != CFG["login"]]
    keep.sort(key=lambda r: r["pushed_at"], reverse=True)
    return [dict(name=r["name"], url=r["html_url"], language=r["language"], pushed=r["pushed_at"][:10])
            for r in keep]


def fetch_prs():
    q = f"author:{CFG['login']} is:pr is:merged is:public " + " ".join("-user:" + o for o in CFG["exclude_pr_owners"])
    found = api("search/issues?per_page=1&q=" + urllib.parse.quote(q))
    if found["incomplete_results"]:
        raise RuntimeError("incomplete pull request search")
    return found["total_count"]


def fetch_days():
    query = """query($login:String!){user(login:$login){contributionsCollection{contributionCalendar{
      weeks{contributionDays{date contributionCount}}}}}}"""
    got = api("graphql", dict(query=query, variables=dict(login=CFG["login"])))
    weeks = got["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    return {d["date"]: d["contributionCount"] for w in weeks for d in w["contributionDays"]}


def refresh():
    data = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    failed = []
    for key, fn in (("repos", fetch_repos), ("upstream_prs", fetch_prs), ("days", fetch_days)):
        try:
            data[key] = fn()
        except Exception as e:
            failed.append(key)
            print(f"::warning::{key}: kept previous value ({e})", file=sys.stderr)
    CACHE.write_text(json.dumps(data, indent=1) + "\n")
    if len(failed) == 3:
        sys.exit("every request failed")
    return data


# ---------------------------------------------------------------- svg helpers

def font(name):
    raw = (OUT / "fonts" / f"{name}.woff2").read_bytes()
    return (f"@font-face{{font-family:{name};src:url(data:font/woff2;base64,"
            f"{base64.b64encode(raw).decode()}) format('woff2')}}")


def svg(w, h, label, body, css="", fonts=("display", "text", "mono")):
    faces = "".join(font(f) for f in fonts)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{escape(label)}"><style>{faces}'
            ".d{font-family:display,Arial,sans-serif;letter-spacing:-.02em}.t{font-family:text,Arial,sans-serif}"
            f".m{{font-family:mono,Consolas,monospace}}{css}"
            "@media(prefers-reduced-motion:reduce){*{animation:none!important}}</style>"
            f"{body}</svg>\n")


def text(x, y, s, size, fill, cls="t", anchor="start"):
    return f'<text x="{x}" y="{y}" class="{cls}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'


def save(name, theme, content):
    (OUT / f"{name}-{theme}.svg").write_text(content)


# ---------------------------------------------------------------- hero

def hnsw(seed=11, sizes=(5, 13, 34)):
    """A real, small HNSW graph and the greedy search through it."""
    rnd = random.Random(seed)
    pts = []
    while len(pts) < sizes[-1]:
        p = (rnd.random(), rnd.random())
        if all(math.dist(p, q) > .115 for q in pts):
            pts.append(p)
    # upper layers are prefixes; the walk starts at the top-layer node furthest from the target
    target = max(range(sizes[1], sizes[2]), key=lambda i: pts[i][0] - abs(pts[i][1] - .6))
    layers = []
    for n in sizes:
        edges = set()
        for i in range(n):
            near = sorted((j for j in range(n) if j != i), key=lambda j: math.dist(pts[i], pts[j]))[:3]
            edges |= {tuple(sorted((i, j))) for j in near}
        layers.append((n, edges))
    cur = max(range(sizes[0]), key=lambda i: math.dist(pts[i], pts[target]))
    walk = []
    for lv, (n, edges) in enumerate(layers):
        walk.append((lv, cur))
        while True:
            nb = [b if a == cur else a for a, b in edges if cur in (a, b)]
            best = min(nb, key=lambda j: math.dist(pts[j], pts[target]))
            if math.dist(pts[best], pts[target]) >= math.dist(pts[cur], pts[target]):
                break
            cur = best
            walk.append((lv, cur))
    return pts, layers, walk


def graph(t, ox, oy, scale=1.0):
    pts, layers, walk = hnsw()
    W, H, SK, GAP = 380 * scale, 92 * scale, 74 * scale, 124 * scale

    def at(lv, i):
        u, v = pts[i]
        return ox + SK * (1 - v) + u * W, oy + lv * GAP + v * H

    out = []
    for lv, (n, edges) in enumerate(layers):
        y, p = oy + lv * GAP, 16 * scale
        out.append(f'<path d="M{ox+SK-p:.1f} {y-p:.1f}H{ox+SK+W+2*p:.1f}L{ox+W+p:.1f} {y+H+p:.1f}H{ox-2*p:.1f}Z" '
                   f'fill="{t["card"]}" stroke="{t["line"]}" fill-opacity=".85"/>')
        d = "".join("M{:.1f} {:.1f}L{:.1f} {:.1f}".format(*at(lv, a), *at(lv, b)) for a, b in sorted(edges))
        out.append(f'<path d="{d}" stroke="{t["dim"]}" fill="none"/>')
        out += ['<circle cx="{:.1f}" cy="{:.1f}" r="{:.1f}" fill="{}"/>'.format(*at(lv, i), 3.6 * scale, t["soft"]) for i in range(n)]
    route = "M" + "L".join("{:.1f} {:.1f}".format(*at(lv, i)) for lv, i in walk)
    out.append(f'<path d="{route}" fill="none" stroke="{t["accent"]}" stroke-width="{2*scale:.1f}" stroke-opacity=".45" stroke-linejoin="round"/>')
    out.append(f'<path class="run" d="{route}" pathLength="100" fill="none" stroke="{t["accent"]}" '
               f'stroke-width="{4.5*scale:.1f}" stroke-linejoin="round" stroke-linecap="round"/>')
    out += ['<circle cx="{:.1f}" cy="{:.1f}" r="{:.1f}" fill="{}"/>'.format(*at(lv, i), 5 * scale, t["accent"]) for lv, i in walk]
    x, y = at(*walk[-1])
    out.append(f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="{13*scale:.1f}" fill="none" stroke="{t["accent"]}" stroke-width="2"/>')
    return "".join(out)


HERO_CSS = (".run{stroke-dasharray:14 100;stroke-dashoffset:14;animation:run 5s cubic-bezier(.45,0,.4,1) infinite}"
            "@keyframes run{0%{stroke-dashoffset:14}70%,100%{stroke-dashoffset:-100}}"
            ".hit{transform-box:fill-box;transform-origin:center;animation:hit 5s ease-out infinite}"
            "@keyframes hit{0%,62%{transform:scale(1);opacity:1}82%{transform:scale(1.9);opacity:0}83%{transform:scale(1);opacity:0}100%{opacity:1}}")
HERO_LABEL = ("Pankaj Yadav, full-stack AI developer. I build agents, and the systems underneath them. "
              "Illustration: a search descending through a layered vector index.")


def hero(name, t):
    w, h = 1200, 470
    b = f'<rect x=".5" y=".5" width="{w-1}" height="{h-1}" rx="18" fill="{t["bg"]}" stroke="{t["line"]}"/>'
    b += text(60, 172, "Pankaj", 104, t["ink"], "d") + text(60, 272, "Yadav", 104, t["ink"], "d")
    b += text(64, 334, "Full-stack AI developer. I build agents,", 27, t["soft"])
    b += text(64, 370, "and the systems underneath them.", 27, t["soft"])
    b += graph(t, 668, 52)
    save("hero", name, svg(w, h, HERO_LABEL, b, HERO_CSS, ("display", "text")))

    w, h = 640, 812
    b = f'<rect x=".5" y=".5" width="{w-1}" height="{h-1}" rx="22" fill="{t["bg"]}" stroke="{t["line"]}"/>'
    b += text(44, 124, "Pankaj", 100, t["ink"], "d") + text(44, 218, "Yadav", 100, t["ink"], "d")
    b += text(46, 280, "Full-stack AI developer. I build", 32, t["soft"])
    b += text(46, 321, "agents, and the systems", 32, t["soft"]) + text(46, 362, "underneath them.", 32, t["soft"])
    b += graph(t, 76, 414, 1.0)
    save("hero-mobile", name, svg(w, h, HERO_LABEL, b, HERO_CSS, ("display", "text")))


# ---------------------------------------------------------------- cards

def glyph(kind, t):
    """Small diagram of how each project works, drawn in a 120 x 72 box."""
    s = f'fill="none" stroke="{t["soft"]}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"'
    a = s.replace(t["soft"], t["accent"])
    if kind == "loop":
        return (f'<path d="M4 14h24v44H4zM11 26h10M11 35h10M11 44h6M36 36h14" {s}/>'
                f'<path d="M110 26A26 26 0 1 0 112 44M112 12v15H97" {a}/><circle cx="86" cy="36" r="6" fill="{t["accent"]}"/>')
    if kind == "graph":
        p = [(8, 54), (34, 20), (56, 52), (80, 14), (112, 40), (94, 64)]
        dots = "".join(f'<circle cx="{x}" cy="{y}" r="5" fill="{t["soft"]}"/>' for x, y in p)
        return (f'<path d="M8 54L34 20L80 14L112 40L94 64L56 52L8 54M34 20L56 52L80 14" {s} stroke-opacity=".5"/>{dots}'
                f'<path d="M8 54L56 52L94 64" {a}/>' + "".join(f'<circle cx="{x}" cy="{y}" r="6" fill="{t["accent"]}"/>' for x, y in (p[0], p[2], p[5])))
    if kind == "sealed":
        return (f'<rect x="4" y="6" width="68" height="60" rx="5" {a}/><rect x="24" y="24" width="28" height="24" rx="3" {s}/>'
                f'<path d="M52 36h20" {s}/><path d="M84 36h30" {s} stroke-dasharray="2 8"/><path d="M90 24l18 24M108 24l-18 24" {s}/>')
    if kind == "pulse":
        return f'<path d="M2 40h26l8-14 10 26" {s}/><path d="M46 52L58 6l14 60 9-26" {a}/><path d="M81 40h37" {s}/>'
    if kind == "wave":
        hs = [10, 24, 44, 30, 62, 40, 68, 34, 50, 22, 12]
        return "".join(f'<path d="M{6+i*10.8:.1f} {36-h/2}v{h}" {a if 3 < i < 8 else s} style="stroke-width:4.5"/>' for i, h in enumerate(hs))
    if kind == "versus":
        return (f'<path d="M4 18h70M4 30h48" {s} style="stroke-width:6"/><path d="M4 50h92M4 62h66" {a} style="stroke-width:6"/>'
                f'<path d="M102 56l5 6 11-14" {a}/>')
    raise ValueError(kind)


def card(name, t, p):
    w, h = 640, 312
    b = f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="16" fill="{t["card"]}" stroke="{t["line"]}" stroke-width="1.5"/>'
    b += text(36, 72, p["name"], 38, t["ink"], "d")
    b += f'<g transform="translate({w-36-120} 28)">{glyph(p["glyph"], t)}</g>'
    for i, line in enumerate(p["lines"]):
        b += text(36, 140 + i * 34, line, 25, t["soft"])
    b += f'<path d="M36 240H{w-36}" stroke="{t["line"]}" stroke-width="1.5"/>' + text(36, 279, p["stack"], 20, t["ink"], "m")
    save("card-" + p["id"], name, svg(w, h, f'{p["name"]}: {" ".join(p["lines"])} {p["stack"]}', b))


def button(name, t, key, label):
    w = round(len(label) * 13.2 + 48)
    b = (f'<rect x="1" y="1" width="{w-2}" height="50" rx="10" fill="{t["card"]}" stroke="{t["line"]}" stroke-width="1.5"/>'
         + text(w / 2, 33, label, 22, t["ink"], "m", "middle"))
    save("link-" + key, name, svg(w, 52, label, b, fonts=("mono",)))


# ---------------------------------------------------------------- activity

def activity(name, t, data):
    days = sorted(data["days"].items())[-371:]
    end = dt.date.fromisoformat(days[-1][0])
    weeks = collections.OrderedDict()
    for d, n in days:
        d = dt.date.fromisoformat(d)
        weeks.setdefault(d - dt.timedelta(days=(d.weekday() + 1) % 7), []).append(n)
    weeks = [(k, sum(v)) for k, v in weeks.items()][-53:]
    total = sum(n for d, n in days if dt.date.fromisoformat(d) > end - dt.timedelta(days=365))
    langs = collections.Counter(r["language"] for r in data["repos"] if r["language"])
    top = langs.most_common(5)
    stats = [(f"{total:,}", "contributions in a year"), (len(data["repos"]), "original public repos"),
             (data["upstream_prs"], "PRs merged upstream")]
    label = "; ".join(f"{a} {b}" for a, b in stats) + ". Main language by repo: " + ", ".join(f"{l} {n}" for l, n in top)
    stamp = f"{end.day} {end:%b %Y}"
    peak = max(n for _, n in weeks) or 1

    def bars(x, base, width, height):
        step, out, seen = width / len(weeks), "", None
        for i, (d, n) in enumerate(weeks):
            bh = max(3, n / peak * height)
            c = t["accent"] if n else t["line"]
            out += f'<rect x="{x+i*step:.1f}" y="{base-bh:.1f}" width="{step*.68:.1f}" height="{bh:.1f}" rx="2" fill="{c}"/>'
            if d.month != seen and d.day <= 7 and d.month % 2:
                out += text(round(x + i * step, 1), base + 28, f"{d:%b}", 18, t["soft"], "m")
            seen = d.month
        return out

    def langbar(x, y, width):
        shades, out, cx = (1, .72, .5, .33, .2), "", x
        all_ = sum(n for _, n in top)
        for (l, n), o in zip(top, shades):
            bw = n / all_ * width
            out += f'<rect x="{cx:.1f}" y="{y}" width="{bw-3:.1f}" height="12" rx="2" fill="{t["ink"]}" fill-opacity="{o}"/>'
            cx += bw
        return out

    def legend(x, y, cols, colw):
        out = ""
        for i, ((l, n), o) in enumerate(zip(top, (1, .72, .5, .33, .2))):
            px, py = x + i % cols * colw, y + i // cols * 34
            out += f'<rect x="{px}" y="{py-13}" width="13" height="13" rx="2" fill="{t["ink"]}" fill-opacity="{o}"/>'
            out += text(px + 22, py, f"{l.replace('Jupyter Notebook', 'Jupyter')} {n}", 18, t["soft"], "m")
        return out

    w, h = 1200, 470
    b = f'<rect x=".5" y=".5" width="{w-1}" height="{h-1}" rx="18" fill="{t["bg"]}" stroke="{t["line"]}"/>'
    for i, (n, l) in enumerate(stats):
        b += text(60 + i * 370, 104, n, 64, t["ink"], "d") + text(62 + i * 370, 140, l, 23, t["soft"])
    b += bars(60, 310, 1080, 120)
    b += langbar(60, 376, 1083) + legend(60, 428, 5, 186) + text(1140, 428, stamp, 18, t["soft"], "m", "end")
    save("activity", name, svg(w, h, label, b))

    w, h = 640, 690
    b = f'<rect x=".5" y=".5" width="{w-1}" height="{h-1}" rx="22" fill="{t["bg"]}" stroke="{t["line"]}"/>'
    for i, (n, l) in enumerate(stats):
        b += text(170, 92 + i * 80, n, 58, t["ink"], "d", "end") + text(194, 90 + i * 80, l, 28, t["soft"])
    b += bars(44, 440, 552, 130)
    b += langbar(44, 516, 555) + legend(44, 572, 3, 190) + text(44, 652, stamp, 18, t["soft"], "m")
    save("activity-mobile", name, svg(w, h, label, b))


def readme(data):
    path = ROOT / "README.md"
    rows = ["| Repository | Main language | Last push |", "| :-- | :-- | :-- |"]
    for r in data["repos"][:5]:
        d = dt.date.fromisoformat(r["pushed"])
        rows.append(f"| [{r['name']}]({r['url']}) | {r['language'] or ''} | {d.day} {d:%b %Y} |")
    src, n = re.subn(r"(<!-- recent:start -->\n).*?(\n<!-- recent:end -->)",
                     lambda m: m[1] + "\n".join(rows) + m[2], path.read_text(), flags=re.S)
    if n != 1:
        sys.exit("README.md is missing its recent:start / recent:end markers")
    path.write_text(src)


if __name__ == "__main__":
    data = json.loads(CACHE.read_text()) if "--cached" in sys.argv else refresh()
    for name, t in THEMES.items():
        hero(name, t)
        activity(name, t, data)
        for p in CFG["projects"]:
            card(name, t, p)
        for key, label in CFG["links"]:
            button(name, t, key, label)
    readme(data)
