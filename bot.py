import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
SYMBOLS = {
    "XAUUSD": "GC=F",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "NAS100": "NQ=F",
    "US30": "YM=F",
    "SPOTCRUDE": "CL=F",
    "NATGAS": "NG=F",
}

TIMEFRAMES = [
    {"tf": "1m", "interval": "1m", "range": "5d", "htf": "5min", "minutes": 1},
    {"tf": "30m", "interval": "30m", "range": "60d", "htf": "4h", "minutes": 30},
]
EMA_FAST = 10
EMA_SLOW = 20
USE_OPP = True
GAP_MULT = 0.65
MAX_AGE = 60
RECENT_MIN = int(os.environ.get("RECENT_MIN", "2"))
STATE_FILE = "last_signal.json"
TZ = ZoneInfo("Europe/Rome")


def fetch(ticker, tfc):
    r = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
        params={"interval": tfc["interval"], "range": tfc["range"]},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    r.raise_for_status()
    return parse_chart(r.json(), tfc["minutes"])


def parse_chart(data, minutes):
    res = data["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame(
        {"Open": q["open"], "High": q["high"], "Low": q["low"], "Close": q["close"]},
        index=pd.to_datetime(res["timestamp"], unit="s", utc=True),
    ).dropna()
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def htf_emas(df, htf):
    c5 = df["Close"].resample(htf).last().dropna()
    e_fast = c5.ewm(span=EMA_FAST, adjust=False).mean().shift(1)
    e_slow = c5.ewm(span=EMA_SLOW, adjust=False).mean().shift(1)
    key = df.index.floor(htf)
    return e_fast.reindex(key).to_numpy(), e_slow.reindex(key).to_numpy()


def atr14(df):
    pc = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()


def compute_signals(df, htf):
    o = df["Open"].to_numpy()
    h = df["High"].to_numpy()
    l = df["Low"].to_numpy()
    c = df["Close"].to_numpy()
    e10, e20 = htf_emas(df, htf)
    atr = atr14(df)
    idx = df.index

    direction = 0
    touched = False
    ready = False
    trigger = None
    pend_level = None
    pend_high = None
    pend_low = None
    act_high = None
    act_low = None
    y_high = None
    y_low = None
    y_dir = 0
    y_bar = None
    y_id = 0
    y_conf_id = 0
    y_opp_buy_id = 0
    y_opp_sell_id = 0

    signals = []

    for i in range(len(df)):
        a, b = e10[i], e20[i]
        if np.isnan(a) or np.isnan(b):
            continue

        if a > b:
            trend = 1
        elif a < b:
            trend = -1
        else:
            trend = 0

        new_cross = False
        if i > 0 and not np.isnan(e10[i - 1]) and not np.isnan(e20[i - 1]):
            pa, pb = e10[i - 1], e20[i - 1]
            bull = a > b and pa <= pb
            bear = a < b and pa >= pb
            new_cross = bull or bear

        dir_changed = (direction != 0 and trend != 0 and trend != direction) or new_cross
        if trend != 0:
            direction = trend

        if dir_changed:
            touched = False
            ready = False
            trigger = None
            pend_level = None
            pend_high = None
            pend_low = None
            act_high = None
            act_low = None

        hit10 = l[i] <= a <= h[i]
        hit20 = l[i] <= b <= h[i]
        last_level = l[i] if direction == -1 else h[i]
        new_touch = direction != 0 and hit10
        new_retest = direction != 0 and touched and hit20

        start_pending = new_touch and not touched
        if start_pending:
            pend_level = last_level
            pend_high = h[i]
            pend_low = l[i]

        update_pending = new_touch and touched and not new_retest
        if update_pending:
            pend_level = last_level
            pend_high = h[i]
            pend_low = l[i]

        expand = touched and not new_retest and not start_pending and not update_pending
        if expand:
            pend_high = h[i] if pend_high is None else max(pend_high, h[i])
            pend_low = l[i] if pend_low is None else min(pend_low, l[i])

        if new_retest:
            act_high = h[i] if pend_high is None else max(pend_high, h[i])
            act_low = l[i] if pend_low is None else min(pend_low, l[i])
            trigger = pend_level
            ready = True
            y_high, y_low, y_dir, y_bar = act_high, act_low, direction, i
            y_id += 1

        touched = False if new_retest else (True if new_touch else touched)

        if new_retest:
            pend_level = None
            pend_high = None
            pend_low = None

        near_ema = (not np.isnan(atr[i])) and abs(a - b) <= GAP_MULT * atr[i]
        y_age = y_bar is not None and (i - y_bar) <= MAX_AGE
        has_yellow = y_id > 0 and y_high is not None and y_low is not None

        can_opp_buy = (
            USE_OPP and has_yellow and y_age and y_dir == -1 and y_opp_buy_id != y_id
            and near_ema and c[i] > y_high and c[i] > o[i]
        )
        can_opp_sell = (
            USE_OPP and has_yellow and y_age and y_dir == 1 and y_opp_sell_id != y_id
            and near_ema and c[i] < y_low and c[i] < o[i] and not can_opp_buy
        )
        if can_opp_buy:
            y_opp_buy_id = y_id
        if can_opp_sell:
            y_opp_sell_id = y_id

        can_conf_buy = (
            has_yellow and y_conf_id != y_id and ready and trigger is not None
            and direction == 1 and c[i] > trigger and c[i] > o[i] and not can_opp_buy
        )
        can_conf_sell = (
            has_yellow and y_conf_id != y_id and ready and trigger is not None
            and direction == -1 and c[i] < trigger and c[i] < o[i]
            and not can_opp_sell and not can_conf_buy
        )
        if can_conf_buy or can_conf_sell:
            y_conf_id = y_id
            ready = False
            trigger = None

        side = None
        kind = None
        if can_opp_buy or can_conf_buy:
            side = "BUY"
            kind = "rottura opposta (EMA vicine)" if can_opp_buy else "conferma retest"
        elif can_opp_sell or can_conf_sell:
            side = "SELL"
            kind = "rottura opposta (EMA vicine)" if can_opp_sell else "conferma retest"

        if side:
            signals.append(
                dict(
                    ts=idx[i], side=side, kind=kind, price=float(c[i]),
                    box_high=float(y_high), box_low=float(y_low),
                    gap=float(abs(a - b)), atr=float(atr[i]),
                )
            )
    return signals


def send(text):
    if not TOKEN or not CHAT_ID:
        print("[manca TELEGRAM_TOKEN/TELEGRAM_CHAT_ID]\n" + text)
        return
    for chat in CHAT_ID.split(","):
        chat = chat.strip()
        if not chat:
            continue
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                data={"chat_id": chat, "text": text},
                timeout=15,
            )
            r.raise_for_status()
        except Exception as e:
            print("invio fallito a", chat, e)


def format_msg(s):
    icon = "🟢" if s["side"] == "BUY" else "🔴"
    t = s["ts"].tz_convert(TZ).strftime("%d/%m %H:%M")
    return (
        f"{icon} {s['side']} {s['name']} {s['tf']}\n"
        f"Prezzo: {s['price']:.2f}\n"
        f"Tipo: {s['kind']}\n"
        f"Rettangolo: {s['box_low']:.2f} - {s['box_high']:.2f}\n"
        f"ATR(14): {s['atr']:.2f} | Distanza EMA: {s['gap']:.2f}\n"
        f"Candela chiusa alle {t}"
    )


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def run_symbol(name, ticker, tfc, state):
    key = f"{name}|{tfc['tf']}"
    df = fetch(ticker, tfc)
    if df is None or len(df) < 200:
        print(key, "dati insufficienti")
        return
    last_bar = df.index[-1]
    if pd.Timestamp.now(tz="UTC") - last_bar > pd.Timedelta(minutes=tfc["minutes"] + 10):
        print(key, "mercato fermo, ultima candela:", last_bar)
        return
    stored = pd.Timestamp(state[key]) if key in state else None
    for s in compute_signals(df, tfc["htf"]):
        recent = s["ts"] >= last_bar - pd.Timedelta(minutes=RECENT_MIN)
        new = stored is None or s["ts"] > stored
        if recent and new:
            s["name"] = name
            s["tf"] = tfc["tf"]
            send(format_msg(s))
            state[key] = s["ts"].isoformat()
            print("inviato", key, s["side"], s["ts"])


def run_once():
    state = load_state()
    for name, ticker in SYMBOLS.items():
        for tfc in TIMEFRAMES:
            try:
                run_symbol(name, ticker, tfc, state)
            except Exception as e:
                print(name, tfc["tf"], "errore:", e)
    save_state(state)


def main():
    if "--once" in sys.argv:
        if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
            send("Bot collegato: controllo manuale eseguito")
        run_once()
        return
    send("Bot avviato: strategia MTF EMA 10/20 v2")
    while True:
        try:
            run_once()
        except Exception as e:
            print("errore:", e)
        time.sleep(60 - time.time() % 60 + 3)


if __name__ == "__main__":
    main()
