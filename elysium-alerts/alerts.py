#!/usr/bin/env python3
"""Market-cap alerts for Elysium launchpads (Montra and Ascend).

Sends a phone push notification (ntfy, optionally Telegram) the first time a
token crosses the market-cap threshold:

  * Montra: tokens whose pair (quote) is the MONTRA token.
  * Ascend: tokens listed under the KNTQ pair (needs ASCEND_API_URL, see README).

Only uses the Python standard library. State (tokens already alerted) is kept
in a JSON file so each token is notified once.

Environment variables:
  NTFY_TOPIC          ntfy.sh topic to publish to (required for ntfy)
  NTFY_SERVER         default https://ntfy.sh
  TELEGRAM_BOT_TOKEN  optional, with TELEGRAM_CHAT_ID
  TELEGRAM_CHAT_ID
  THRESHOLD_USD       default 20000
  STATE_FILE          default state.json next to this script
  ASCEND_API_URL      endpoint that lists Ascend tokens (JSON); Ascend is skipped if unset
  DRY_RUN=1           print instead of sending and do not save state
"""

import json
import os
import sys
import time
import urllib.parse
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = float(os.environ.get("THRESHOLD_USD", "20000"))
STATE_FILE = os.environ.get("STATE_FILE", os.path.join(HERE, "state.json"))
DRY_RUN = os.environ.get("DRY_RUN") == "1"
UA = "Mozilla/5.0 (compatible; elysium-alerts/1.0)"

MONTRA_API = "https://api.montramarkets.xyz"
MONTRA_SITE = "https://montramarkets.xyz"
# Official MONTRA token on Elysium (the "quote" of MONTRA-paired tokens).
MONTRA_TOKEN = os.environ.get(
    "MONTRA_TOKEN", "0x063f7cc5339f92a5fd7baf3d22233044fda1f327"
)
ASCEND_SITE = "https://app.ascendlaunch.xyz"


def http_json(url, data=None, headers=None, timeout=30, tries=4):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, **(headers or {})})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            return json.loads(body) if body else None
        except urllib.error.HTTPError as e:
            # Montra answers 503 "busy; try again shortly" now and then.
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2 * (attempt + 1))


def fmt_usd(v):
    return f"${v / 1e6:.2f}M" if v >= 1e6 else f"${v / 1e3:.1f}k"


# --------------------------------------------------------------------------- Montra
def montra_tokens():
    """Yield (id, symbol, name, mcap_usd, url) for MONTRA-paired tokens >= THRESHOLD."""
    page = 1
    while True:
        q = urllib.parse.urlencode(
            {"quote": MONTRA_TOKEN, "sort": "mcap", "limit": 100, "page": page}
        )
        d = http_json(f"{MONTRA_API}/api/tokens?{q}")
        tokens = d.get("tokens", [])
        for t in tokens:
            quote = (t.get("quote") or {}).get("address", "").lower()
            if quote != MONTRA_TOKEN.lower():
                continue  # paranoia: only MONTRA pairs
            mcap = float(t.get("marketCapUsd") or 0)
            if mcap < THRESHOLD:
                return  # sorted by mcap desc: nothing further qualifies
            addr = t["address"].lower()
            yield (f"montra:{addr}", t.get("symbol", "?"), t.get("name", ""), mcap,
                   f"{MONTRA_SITE}/token/{addr}")
        if not tokens or page >= int(d.get("pages", 1)):
            return
        page += 1


# --------------------------------------------------------------------------- Ascend
MCAP_KEYS = ("marketCapUsd", "marketCapUSD", "market_cap_usd", "mcapUsd", "mcap_usd",
             "usdMarketCap", "marketCap", "market_cap", "mcap", "fdvUsd", "fdv")
ADDR_KEYS = ("address", "tokenAddress", "token_address", "token", "id", "mint")


def _find_token_lists(obj):
    """Find lists of dicts that look like tokens anywhere in a JSON response."""
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj) and any(
            any(k in x for k in MCAP_KEYS) for x in obj
        ):
            yield obj
        for x in obj:
            yield from _find_token_lists(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _find_token_lists(v)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ascend_tokens():
    url = os.environ.get("ASCEND_API_URL", "").strip()
    if not url:
        print("ascend: ASCEND_API_URL not set, skipping", file=sys.stderr)
        return
    d = http_json(url, headers={"Origin": ASCEND_SITE, "Referer": ASCEND_SITE + "/"})
    for lst in _find_token_lists(d):
        for t in lst:
            mcap = next((_num(t[k]) for k in MCAP_KEYS if _num(t.get(k)) is not None), None)
            addr = next((str(t[k]).lower() for k in ADDR_KEYS if isinstance(t.get(k), str)), None)
            if mcap is None or not addr or mcap < THRESHOLD:
                continue
            yield (f"ascend:{addr}", t.get("symbol") or t.get("ticker") or "?",
                   t.get("name", ""), mcap, f"{ASCEND_SITE}/token/{addr}")


# --------------------------------------------------------------------------- notify
def notify(title, message, click_url):
    if DRY_RUN:
        print(f"[DRY RUN] {title} | {message} | {click_url}")
        return
    sent = False
    topic = os.environ.get("NTFY_TOPIC")
    if topic:
        server = os.environ.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
        payload = json.dumps({
            "topic": topic, "title": title, "message": message, "click": click_url,
            "priority": 5, "tags": ["rocket"],
        }).encode()
        http_json(server, data=payload, headers={"Content-Type": "application/json"})
        sent = True
    bot, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if bot and chat:
        payload = urllib.parse.urlencode(
            {"chat_id": chat, "text": f"{title}\n{message}\n{click_url}"}
        ).encode()
        http_json(f"https://api.telegram.org/bot{bot}/sendMessage", data=payload)
        sent = True
    if not sent:
        print(f"WARNING: no notifier configured. {title} | {message}", file=sys.stderr)


def main():
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    alerted = state.setdefault("alerted", {})
    first_run = not state.get("initialized")

    sources = {"Montra (par MONTRA)": montra_tokens, "Ascend (par KNTQ)": ascend_tokens}
    errors = 0
    new = 0
    for label, fn in sources.items():
        try:
            for key, symbol, name, mcap, url in fn():
                if key in alerted:
                    continue
                alerted[key] = {"symbol": symbol, "mcap": round(mcap), "at": int(time.time())}
                new += 1
                if first_run and os.environ.get("ALERT_EXISTING") != "1":
                    continue  # first run: just record tokens already above threshold
                notify(f"🚀 {symbol} > {fmt_usd(THRESHOLD)} en {label}",
                       f"{name} ({symbol}) market cap: {fmt_usd(mcap)}", url)
                print(f"alert: {label} {symbol} {mcap:.0f}")
        except Exception as e:  # keep the other source running
            errors += 1
            print(f"ERROR {label}: {e!r}", file=sys.stderr)

    state["initialized"] = True
    if not DRY_RUN:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=1, sort_keys=True)
    print(f"done: {new} new tokens over threshold, {len(alerted)} tracked, {errors} errors")
    return 1 if errors == len(sources) else 0


if __name__ == "__main__":
    sys.exit(main())
