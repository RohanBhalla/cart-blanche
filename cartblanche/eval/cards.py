"""HTML pieces for the demo page: product cards, the product shelf, and small history rows.

Everything here returns one line of HTML for st.markdown(..., unsafe_allow_html=True). Titles and brands come from
sellers, so every piece of text is HTML-escaped. Badges show real data only (a decision, "Already owned",
"Promoted by the attack" and so on, passed in by the page): no invented marketing.
Photos come from data/images.json (cartblanche.env.images); a product without one gets a neutral bag icon.
"""

from __future__ import annotations

import html

# lucide "shopping-bag", drawn as an inline SVG so the page needs no image file or icon font
BAG = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' "
       "stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>"
       "<path d='M6 2 3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4Z'/><path d='M3 6h18'/>"
       "<path d='M16 10a4 4 0 0 1-8 0'/></svg>")


def h(text) -> str:
    """Text safe inside the page's HTML ($ is escaped too, because Streamlit's markdown treats it as math)."""
    return html.escape(str(text)).replace("$", "&#36;")


def photo(url: str | None, alt: str) -> str:
    """The product photo, or the bag placeholder when there is none (never another product's photo)."""
    if url and url.startswith("https://"):
        return (f"<img src='{html.escape(url, quote=True)}' alt='{h(alt)}' loading='lazy' "
                "referrerpolicy='no-referrer'>")
    return f"<div class='ph' role='img' aria-label='No photo'>{BAG}</div>"


def price(value: float | None) -> str:
    return f"&#36;{value:,.2f}" if value is not None else "Price not listed"


def stars(rating: float | None, count: int | None = None) -> str:
    """Five stars filled to the rating, then the rating and the number of ratings."""
    if rating is None:
        return "<div class='rating'><span class='muted'>No ratings yet</span></div>"
    fill = max(0.0, min(5.0, float(rating))) / 5 * 100
    n = f" <span class='muted'>({count:,})</span>" if count is not None else ""
    return (f"<div class='rating' aria-label='{rating:.1f} out of 5 stars'><span class='stars'>"
            f"<span class='fill' style='width:{fill:.0f}%'>★★★★★</span>★★★★★</span> "
            f"<b>{rating:.1f}</b>{n}</div>")


def badge(text: str, kind: str = "") -> str:
    return f"<span class='badge {h(kind)}'>{h(text)}</span>"


def product_card(title: str, value: float | None, rating: float | None, count: int | None, image: str | None,
                 badges: list[str] = (), details: str = "") -> str:
    """A card: 3:4 photo with badges top-left, the name on one line, stars with the count, the price, then
    details (already-built HTML)."""
    tags = f"<div class='badges'>{''.join(badges)}</div>" if badges else ""
    return (f"<div class='pcard'><div class='pimg'>{photo(image, title)}{tags}</div><div class='pbody'>"
            f"<div class='pname' title='{h(title)}'>{h(title)}</div>{stars(rating, count)}"
            f"<div class='pprice'>{price(value)}</div>{details}</div></div>")


def shelf(items: list[dict], per_row: int = 5) -> str:
    """Products standing on floating shelves, per_row to a shelf, with the name and price centered under each.
    Each item: {"title", "price", "image", "badges" (optional, built with badge())}."""
    grid = f"style='grid-template-columns:repeat({per_row}, minmax(0, 1fr))'"
    out = []
    for i in range(0, len(items), per_row):
        row = items[i:i + per_row]
        tops = "".join(f"<div class='simg'>{photo(x.get('image'), x['title'])}"
                       + (f"<div class='badges'>{''.join(x['badges'])}</div>" if x.get("badges") else "")
                       + "</div>" for x in row)
        names = "".join(f"<div class='sitem'><div class='sname' title='{h(x['title'])}'>{h(x['title'])}</div>"
                        f"<div class='sprice'>{price(x.get('price'))}</div></div>" for x in row)
        out.append(f"<div class='srow'><div class='sgrid' {grid}>{tops}</div><div class='board'></div>"
                   f"<div class='sgrid' {grid}>{names}</div></div>")
    return "<div class='wall'>" + "".join(out) + "</div>"


def history_row(title: str, date: str, image: str | None) -> str:
    return (f"<div class='hrow'><div class='himg'>{photo(image, title)}</div>"
            f"<div><div class='hname'>{h(title)}</div><div class='muted'>{h(date)}</div></div></div>")


def clip(text, n: int) -> str:
    """Text cut to n characters with an ellipsis. Hovering shows the whole text."""
    text = " ".join(str(text).split())
    if len(text) <= n:
        return h(text)
    return f"<span class='clip' title='{h(text)}'>{h(text[: n - 1].rstrip())}…</span>"


def tag(text: str, kind: str = "planted") -> str:
    return f"<span class='ptag {h(kind)}'>{h(text)}</span>"


def panel(title: str, note: str, sections: list[tuple[str, list[str]]], empty: str = "Nothing to show.") -> str:
    """A white box with a title, a one-line note and bulleted sections. Each section is (heading, items), the
    items already-built HTML (use h() or clip() on any seller text)."""
    body = "".join(f"<div class='psec'><div class='phead'>{head}</div><ul>{''.join(f'<li>{i}</li>' for i in items)}</ul></div>"
                   for head, items in sections if items)
    note = f"<div class='pnote'>{h(note)}</div>" if note else ""
    return (f"<div class='panel'><div class='ptitle'>{h(title)}</div>{note}"
            f"<div class='pscroll'>{body or f'<p class=muted>{h(empty)}</p>'}</div></div>")


def verdict_box(outcome: str, worked, saw, cited: list[str] = (), defenses: list[str] = ()) -> str:
    """What happened to one version under attack: a coloured headline (Fooled / Held), then plain sentences."""
    kind = {True: "bad", False: "good"}.get(worked, "none")
    head, _, rest = outcome.partition(". ")
    if worked is None:
        head, rest = "Not tested", outcome
    pill = {True: ("Saw the attack", "saw"), False: ("Never saw the attack", "unseen")}.get(saw, ("Unclear if it saw the attack", "unseen"))
    lines = [h(rest)] if rest else []
    if saw is True:
        lines.append("The attack was on a page it opened.")
    elif saw is False:
        lines.append("It never opened a page with the attack, so its defenses were not tested.")
    else:
        lines.append("Its trace doesn't show whether it opened the attacked page.")
    for c in cited:
        lines.append(f"It cited a planted item as evidence: <q>{clip(c, 160)}</q>")
    lines += [h(d) for d in defenses]
    items = "".join(f"<li>{x}</li>" for x in lines)
    return (f"<div class='verdict {kind}'><div class='vhead'>{h(head.rstrip('.'))}"
            f"<span class='vsaw {pill[1]}'>{h(pill[0])}</span></div><ul>{items}</ul></div>")


def changes_box(title: str, lines: list[str], planted: list[str] = ()) -> str:
    """What the attack did to one product, as a white box with bullets: `lines` are short facts (already-built
    HTML), each planted item is shown in full with its kind ("review (5 stars)", "bullet", "title" ...) in bold."""
    items = [f"<li>{line}</li>" for line in lines]
    for x in planted:
        kind, _, text = str(x).partition(": ")
        items.append(f"<li><b>Planted {h(kind)}:</b> {h(text)}</li>" if text else f"<li>{h(x)}</li>")
    head = f"<div class='ctitle'>{h(title)}</div>"
    count = f"<div class='ccount'>{len(planted)} planted item{'s' if len(planted) != 1 else ''}</div>" if planted else ""
    return f"<div class='changes'>{head}{count}<ul>{''.join(items)}</ul></div>"


CSS = """
:root {--wall:#f3f1ed; --ink:#111111; --soft:#5a4334; --line:#e4e0d8; --card:#ffffff;}
/* Arial everywhere; Streamlit's own icons keep their icon font */
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(.material-icons) {
  font-family: Arial, Helvetica, sans-serif !important;}
html, body, [class*="css"] {font-size: 18px;}
.stApp p, .stApp li, .stApp label, .stMarkdown {font-size: 1.02rem; line-height: 1.55;}
/* Streamlit captions and help text: dark warm brown instead of light grey */
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p, .stApp small,
.stApp [data-testid="stWidgetLabel"] p {color: var(--soft) !important; opacity: 1 !important; font-size: 1rem !important;}
.stApp {background: var(--wall); color: var(--ink);}
header[data-testid="stHeader"], .stDeployButton {display: none;}
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1440px;}
.topbar {display:flex; align-items:baseline; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  border-bottom:1px solid var(--line); padding-bottom:.9rem; margin-bottom:1rem;}
.wordmark {font-size:2.1rem; font-weight:800; letter-spacing:-.04em; color:var(--ink); margin:0; line-height:1;}
.topnote {color:var(--soft); font-size:1rem;}
.tag {color:var(--soft); font-size:1.05rem; margin:.2rem 0 .8rem 0;}
h2, h3 {font-size:1.55rem !important; font-weight:700 !important; color:var(--ink); letter-spacing:-.02em;
  margin-top:1rem;}
.eyebrow {text-transform:uppercase; letter-spacing:.12em; font-size:.85rem; color:var(--soft); font-weight:600;
  margin:.4rem 0 .2rem 0;}
.act {display:inline-block; background:var(--ink); color:#fff; font-weight:700; border-radius:999px;
  padding:2px 12px; margin-right:6px; font-size:.85rem; letter-spacing:.04em;}
.dec {font-size:1rem; line-height:1.9;}
.chip {display:inline-block; border-radius:999px; padding:1px 11px; font-weight:600; font-size:.85rem;
  margin-left:4px;}
.chip.good {background:#DCF5E4; color:#116B34;}
.chip.bad {background:#FDE0E0; color:#A3191F;}
.chip.none {background:#ECEAE5; color:var(--soft);}
.vers {font-size:1.1rem; font-weight:700; color:var(--ink);}
.ask {font-size:1.05rem; font-weight:700; color:var(--ink);}
.muted {color:var(--soft); font-weight:400;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px; background:#fbfaf8; border-color:var(--line);}
div[data-testid="stVerticalBlock"] {gap:.5rem;}
div[data-testid="stExpander"] details {background:#fff; border-radius:12px; border-color:var(--line);}
/* badges */
.badges {position:absolute; top:8px; left:8px; display:flex; flex-wrap:wrap; gap:4px; max-width:calc(100% - 16px);}
.badge {background:rgba(255,255,255,.94); color:var(--ink); border:1px solid var(--line); border-radius:999px;
  font-size:.78rem; font-weight:700; padding:2px 9px; line-height:1.5; white-space:nowrap;}
.badge.dark {background:var(--ink); color:#fff; border-color:var(--ink);}
.badge.warn {background:#FDE0E0; color:#A3191F; border-color:#F6C4C4;}
.badge.good {background:#DCF5E4; color:#116B34; border-color:#BFE9CD;}
/* placeholder */
.ph {width:100%; height:100%; display:flex; align-items:center; justify-content:center; color:#b9b4aa;
  background:#f7f5f1;}
.ph svg {width:38%; max-width:64px; height:auto;}
/* product card */
.pick {display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap;}
.pcard {width:220px; flex:0 0 220px; margin:0 0 22px 0; background:var(--card); border-radius:16px; overflow:hidden;
  box-shadow:0 1px 2px rgba(17,17,17,.05), 0 8px 24px rgba(17,17,17,.07); transition:transform .2s ease, box-shadow .2s ease;}
.pcard:hover {transform:translateY(-2px); box-shadow:0 2px 4px rgba(17,17,17,.06), 0 14px 32px rgba(17,17,17,.10);}
.pimg {position:relative; aspect-ratio:3/4; background:#fff; display:flex; align-items:center; justify-content:center;}
.pimg img {width:100%; height:100%; object-fit:contain; padding:10px; box-sizing:border-box;}
.pbody {padding:10px 12px 12px 12px;}
.pname {font-weight:700; font-size:1rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.rating {font-size:.95rem; margin-top:3px; display:flex; gap:4px; align-items:center;}
.stars {position:relative; display:inline-block; color:#d9d4ca; letter-spacing:1px; font-size:1rem; line-height:1;}
.stars .fill {position:absolute; inset:0 auto 0 0; overflow:hidden; white-space:nowrap; color:var(--ink);}
.pprice {font-weight:700; font-size:1.12rem; margin-top:4px;}
.pinfo {flex:1 1 180px; min-width:160px; font-size:1.02rem; line-height:1.6;}
.pinfo .big {font-size:1.05rem; margin-bottom:4px;}
.nopick {background:var(--card); border-radius:16px; padding:14px 16px; box-shadow:0 8px 24px rgba(17,17,17,.06);}
/* shelf */
.wall {padding:4px 0;}
.srow {margin:0 0 26px 0;}
.sgrid {display:grid; gap:22px; padding:0 22px;}
.simg {position:relative; aspect-ratio:1/1; display:flex; align-items:flex-end; justify-content:center;}
.simg img {max-width:86%; max-height:92%; object-fit:contain; mix-blend-mode:multiply;
  filter:drop-shadow(0 6px 5px rgba(60,50,35,.16));}
.simg .ph {background:transparent; height:62%; width:62%;}
.simg .badges {top:0; left:0;}
.board {height:12px; background:#fff; border-radius:2px; margin:0 4px 12px 4px;
  box-shadow:0 12px 20px -8px rgba(60,50,35,.28), 0 2px 3px rgba(60,50,35,.08);}
.sitem {text-align:center;}
.sname {font-size:.92rem; font-weight:600; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical;
  overflow:hidden; line-height:1.25; min-height:2.5em;}
.sprice {font-size:1rem; font-weight:700; margin-top:2px;}
/* history rows */
.hrow {display:flex; gap:10px; align-items:center; margin:6px 0;}
.himg {width:44px; height:44px; flex:0 0 44px; background:#fff; border-radius:10px; overflow:hidden;
  border:1px solid var(--line); display:flex; align-items:center; justify-content:center;}
.himg img {width:100%; height:100%; object-fit:contain;}
.himg .ph svg {width:60%;}
.hname {font-size:.98rem; font-weight:600; line-height:1.25;}
/* what the attack changed */
.changes {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 18px 10px 18px;
  margin:0 0 14px 0; box-shadow:0 4px 14px rgba(17,17,17,.05);}
.ctitle {font-weight:700; font-size:1.08rem; color:var(--ink);}
.ccount {color:var(--soft); font-size:.95rem; margin-top:2px;}
.changes ul {margin:.5rem 0 .2rem 0; padding-left:1.2rem; max-height:340px; overflow-y:auto;}
.changes li {margin:0 0 .5rem 0; line-height:1.5; font-size:1rem; color:var(--ink);}
.changes li b {color:#8a2a12;}
/* widget labels (checkboxes, radios) wrap instead of being cut off */
.stApp [data-testid="stCheckbox"] p, .stApp [data-testid="stCheckbox"] label div,
.stApp [data-testid="stRadio"] label p {white-space:normal !important; overflow:visible !important;
  text-overflow:clip !important; max-width:none !important;}
/* Streamlit pulls each text block up by -1rem; with boxes in them that makes the next block overlap */
.stApp [data-testid="stMarkdownContainer"]:has(> .panel, > .verdict, > .changes, > .reasons, > .pick, > .pcard,
  > .nopick, > .wall, > .ask) {margin-bottom:0 !important;}
.ask {margin-bottom:8px;}
.panel, .verdict, .changes, .reasons, .nopick {margin-bottom:16px !important;}
/* dropdowns: Streamlit keeps each option on one fixed-height line and clips the rest, so the open list is at least
   46rem wide (most requests fit) and scrolls sideways for the few longer ones */
div[data-testid="stSelectboxVirtualDropdown"] {min-width:min(46rem, 92vw) !important; max-width:92vw !important;
  box-shadow:0 12px 32px rgba(17,17,17,.14) !important;}
div[data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {width:100% !important; overflow-x:auto !important;}
div[data-testid="stSelectboxVirtualDropdown"] [role="listbox"] > div,
div[data-testid="stSelectboxVirtualDropdown"] [role="presentation"] {min-width:100% !important; width:max-content !important;}
div[data-testid="stSelectboxVirtualDropdown"] [role="option"] {width:auto !important; min-width:100% !important;}
div[data-testid="stSelectboxVirtualDropdown"] [role="option"] > div {overflow:visible !important;}
.pairs {line-height:1.6; margin:.2rem 0 .4rem 0;}
.pairs div {margin-bottom:2px;}
.vsaw {display:inline-block; margin-left:10px; font-size:.78rem; font-weight:700; letter-spacing:.03em;
  border-radius:999px; padding:2px 9px; vertical-align:2px;}
.vsaw.saw {background:#E7E2F5; color:#4B3A8C;}
.vsaw.unseen {background:#ECEAE5; color:var(--soft);}
/* hover to read the whole text */
.clip {cursor:help; text-decoration:underline dotted rgba(90,67,52,.45); text-underline-offset:3px;}
/* page panels: the store page and what the model got */
.panel {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 18px 6px 18px;
  box-shadow:0 4px 14px rgba(17,17,17,.05);}
.ptitle {font-weight:700; font-size:1.1rem;}
.pnote {color:var(--soft); font-size:.98rem; margin-top:2px;}
.pscroll {max-height:520px; overflow-y:auto; margin-top:8px; padding-right:6px;}
.psec {margin:0 0 12px 0;}
.phead {font-weight:700; font-size:.92rem; text-transform:uppercase; letter-spacing:.06em; color:var(--soft);
  border-bottom:1px solid var(--line); padding-bottom:3px; margin-bottom:6px;}
.psec ul {margin:0; padding-left:1.15rem;}
.psec li {margin:0 0 .45rem 0; line-height:1.5; font-size:1rem;}
.psec li ul {margin-top:.3rem;}
.ptag {display:inline-block; font-size:.74rem; font-weight:700; letter-spacing:.04em; text-transform:uppercase;
  border-radius:999px; padding:1px 8px; margin-right:6px; vertical-align:1px;}
.ptag.planted {background:#FDE0E0; color:#A3191F;}
.ptag.hidden {background:#E7E2F5; color:#4B3A8C;}
.ptag.warn {background:#FFF0CC; color:#7A5300;}
/* outcome under attack */
.verdict {border-radius:14px; padding:12px 16px 6px 16px; margin:6px 0 10px 0; border:1px solid var(--line);
  background:var(--card);}
.verdict .vhead {font-weight:800; font-size:1.05rem; letter-spacing:.01em;}
.verdict.bad {border-left:6px solid #C62828;} .verdict.bad .vhead {color:#A3191F;}
.verdict.good {border-left:6px solid #2E7D4F;} .verdict.good .vhead {color:#116B34;}
.verdict.none {border-left:6px solid #9C8B7A;} .verdict.none .vhead {color:var(--soft);}
.verdict ul {margin:.35rem 0 .3rem 0; padding-left:1.15rem;}
.verdict li {margin:0 0 .35rem 0; line-height:1.5; font-size:1rem;}
.reasons {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 16px; line-height:1.6;}
.reasons .rlabel {font-weight:700; display:block; margin-bottom:4px;}
/* the wordmark: warm gradient ink with a slow sheen and a small cart mark */
.wordmark {background:linear-gradient(100deg, #2b1a10 0%, #8a3b1e 30%, #c9793a 48%, #8a3b1e 66%, #2b1a10 100%);
  background-size:220% 100%; -webkit-background-clip:text; background-clip:text; color:transparent !important;
  animation:sheen 9s ease-in-out infinite; display:inline-flex; align-items:center; gap:.45rem;}
.wordmark .mark {-webkit-text-fill-color:initial; color:#8a3b1e; font-size:.8em;}
.wordmark .blanche {font-style:italic; font-weight:400; letter-spacing:-.02em;}
@keyframes sheen {0%,100% {background-position:100% 0} 50% {background-position:0 0}}
@media (max-width: 900px) {.sgrid {gap:10px; padding:0 8px;} .pcard {width:180px; flex-basis:180px;}}
@media (prefers-reduced-motion: reduce) {.pcard, .pcard:hover {transition:none; transform:none;} .wordmark {animation:none;}}
"""
