"""
樂活五線譜 v2
- 常用清單 6 檔＋搜尋其他代號
- 只對 ETF 給建議（左側交易：越便宜越可以買）：打開先看 0.5 年，按 1 年、3.5 年才換成那個期間
- VIX 30 以上（市場恐慌）時，股票型 ETF 會加上買進建議
- 個股、反向與期貨型 ETF 只顯示位階；威廉、樂活通道只供參考
- 有永豐金鑰（Secrets 或 config/.env）→ 台股用永豐即時報價；沒有 → 用 Yahoo（延遲報價）
  同一份程式部署兩次：自己的網址放金鑰，朋友的網址不放
"""
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from html import escape
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import requests
import yfinance as yf

try:
    import shioaji as sj
except Exception:          # 沒裝 shioaji 也能跑（朋友版用不到）
    sj = None
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

st.set_page_config(page_title="樂活五線譜", page_icon="🎼", layout="centered")
TW_TZ = timezone(timedelta(hours=8))
HERE = os.path.dirname(os.path.abspath(__file__))

# ==================== 常用清單與規則 ====================
WATCH = {
    "00631L": "元大台灣50正2",
    "00675L": "富邦臺灣加權正2",
    "00685L": "群益臺灣加權正2",
    "QQQ": "Invesco QQQ",
    "QLD": "ProShares 那斯達克 2 倍",
    "TQQQ": "ProShares 那斯達克 3 倍",
}
ADVICE_YEARS = (0.5, 1, 3.5)                             # 給建議的期間；10 年和自訂只供參考
BUY_Z, CHEAP_Z, SELL_Z = -1.0, -2.0, 2.5                 # 偏便宜、很便宜、偏貴（單位：標準差）
FEAR, PANIC = 30, 40                                     # VIX：恐慌、極度恐慌
# 歷史最大跌幅（還原除權息）：App 只抓約 11 年資料，看不到 2000、2008 年，所以寫在這裡
WORST = {"0050": (0.56, 2008), "0056": (0.54, 2008), "QQQ": (0.83, 2002), "SPY": (0.55, 2009), "QLD": (0.83, 2009)}

# ==================== 外觀 ====================
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Huninn&display=swap" rel="stylesheet">
<style>
:root{--paper:#F6F1E8;--sheet:#FFFDF8;--ink:#4A4038;--muted:#9A8F82;--rule:#EAE1D3;
  --sell:#B8407F;--buy:#3F63C8;--up:#D0705E;--down:#6E9E80}
#MainMenu,footer,header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],
.stAppDeployButton,[data-testid="manage-app-button"]{display:none!important;visibility:hidden}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--paper)!important}
.stApp, .stApp p, .stApp span, .stApp div, .stApp button, .stApp input{font-family:"Huninn","PingFang TC","Noto Sans TC",system-ui,sans-serif!important}
.stApp [data-testid="stIconMaterial"],.stApp [class*="material-symbols"],.stApp [class*="material-icons"]{font-family:"Material Symbols Rounded"!important}  /* 圖示要用圖示字型，不然會變成英文字 */
.stApp{color:var(--ink)}
.block-container{max-width:780px;padding-top:1.2rem!important;padding-bottom:2rem!important}
@media (max-width:640px){.block-container{padding-left:12px!important;padding-right:12px!important}}
.num{font-variant-numeric:tabular-nums}
.masthead{display:flex;align-items:baseline;justify-content:space-between;gap:12px}
.masthead .title{margin:0;padding:0;font-size:26px!important;line-height:1.3;font-weight:400;letter-spacing:.08em;color:var(--ink)}
.masthead span{color:var(--muted);font-size:13px}
/* 標的切換（st.pills） */
[data-testid="stPills"] button,[data-testid="stButtonGroup"] button{border-radius:999px!important;border:1px solid var(--rule)!important;background:var(--sheet)!important;color:var(--muted)!important}
[data-testid="stPills"] button[kind$="Active"],[data-testid="stButtonGroup"] button[kind$="Active"],
[data-testid="stPills"] button[aria-checked="true"],[data-testid="stButtonGroup"] button[aria-checked="true"]{background:var(--ink)!important;color:var(--sheet)!important;border-color:var(--ink)!important}
/* 期間、算法：小一點的分段按鈕 */
.st-key-per button,.st-key-alg button{font-size:14px!important;min-height:0!important;padding:2px 12px!important;border-color:var(--rule)!important;background:var(--sheet)!important;color:var(--muted)!important}
.st-key-per button p,.st-key-alg button p{font-size:14px!important}
.st-key-per button[kind$="Active"],.st-key-alg button[kind$="Active"],
.st-key-per button[aria-checked="true"],.st-key-alg button[aria-checked="true"]{background:var(--paper)!important;color:var(--ink)!important;border-color:var(--staff,#D6CAB6)!important}
.cus-lab{color:var(--muted);font-size:14px;white-space:nowrap}
/* 月曆上方的月份、年份選單：加寬，避免「7 月」被擠成兩行 */
[data-testid="stDateInputHeaderPickerPopover"],[data-testid="stDateInputHeaderPickerPopover"] [role="listbox"]{min-width:0!important;width:max-content!important}
[data-testid="stDateInputHeaderPickerPopover"] [role="option"]{white-space:nowrap!important;width:auto!important;padding-left:10px!important;padding-right:10px!important}
.st-key-d0 input,.st-key-d1 input{font-size:15px!important;padding-left:8px!important;padding-right:4px!important}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div{border-radius:999px!important;background:var(--sheet)!important}
[data-testid="stDateInput"] input{border-radius:999px!important;background:var(--sheet)!important}
[data-testid="stTextInput"] input{border-radius:999px!important;background:var(--sheet)!important}
.head{display:grid;grid-template-columns:1fr auto;align-items:end;gap:2px 16px;margin:6px 0 0}
.head .name{font-size:15px;color:var(--muted)}
.head .price{font-size:46px;line-height:1.05;color:var(--ink)}
.head .chg{font-size:17px;margin-left:8px}
.head .date{grid-column:2;grid-row:1/3;text-align:right;color:var(--muted);font-size:14px;align-self:start;line-height:1.5;white-space:nowrap}
.head .delay{display:inline-block;margin-top:2px;font-size:12px;border:1px solid var(--rule);border-radius:999px;padding:0 8px}
.up{color:var(--up)} .down{color:var(--down)}
.verdict{margin:14px 0 16px;padding:14px 18px;background:var(--sheet);border-radius:14px}
.verdict .lab{font-size:13.5px;color:var(--muted);margin:0}
.verdict .t{display:flex;align-items:baseline;gap:10px;font-size:26px;margin:0;color:var(--ink)}
.verdict .t .z{font-size:18px}
.verdict p{margin:2px 0 0;color:var(--muted);font-size:16px}
.verdict p b{font-weight:400}
.cycles{display:flex;gap:6px;margin-top:12px;padding-top:10px;border-top:1px dashed var(--rule);align-items:stretch;flex-wrap:wrap}
.cycles .h{font-size:13px;color:var(--muted);align-self:center;margin-right:2px;line-height:1.4}
.cycles a{flex:1;min-width:0;background:var(--paper);border-radius:10px;padding:5px 8px;text-align:center;line-height:1.35;text-decoration:none!important}
.cycles a small{display:block;font-size:12.5px;color:var(--muted)}
.cycles a span{font-size:15px;white-space:nowrap}
@media (max-width:640px){.cycles .h{flex-basis:100%;margin:0 0 2px}.cycles .h br{display:none}}  /* 手機：標題一行、三格同一排 */
.hi{color:var(--sell)!important} .lo{color:var(--buy)!important} .mid{color:var(--muted)!important}
ul.rules{list-style:none;margin:-8px 0 0;padding:0}
ul.rules li{display:grid;grid-template-columns:5em 1fr auto;gap:0 12px;padding:12px 4px;border-bottom:1px solid var(--rule);margin:0}
ul.rules .k{font-size:17px} ul.rules .v{font-size:16px}
ul.rules .s{grid-column:2/4;color:var(--muted);font-size:14.5px}
ul.rules .st{align-self:start;white-space:nowrap}
.pill{display:inline-block;border-radius:999px;padding:0 10px;font-size:13.5px}
.pill.buy{color:var(--buy);background:#E6ECFA} .pill.idle{color:var(--muted);background:#F0EAE0} .pill.sell{color:var(--sell);background:#F8E4EE}
.lv.sell{color:var(--sell)} .lv.buy{color:var(--buy)}
.foot{margin-top:22px;color:var(--muted);font-size:13px;text-align:center}
</style>
""", unsafe_allow_html=True)


# ==================== 失敗後先等一下再試 ====================
@st.cache_resource
def _fail_times():
    return {}


def try_later(key, wait, fn, *args):
    """執行 fn；失敗就回傳 None，wait 秒內不再重試（失敗結果不會被長時間快取，也不會每次重新整理都卡住）"""
    fails = _fail_times()
    if time.time() - fails.get(key, 0) < wait:
        return None
    try:
        out = fn(*args)
    except Exception as e:
        print(f"{key} 失敗：{e}")
        fails[key] = time.time()
        return None
    fails.pop(key, None)
    return out


# ==================== 永豐 API（有金鑰才連） ====================
def _logout(old):
    """快取到期、換新連線時，把舊連線登出（永豐有連線數上限）"""
    try:
        if old is not None:
            old.logout()
    except Exception as e:
        print(f"永豐登出失敗：{e}")


@st.cache_resource(ttl=43200, on_release=_logout)
def init_api():
    if sj is None:
        return None
    if load_dotenv:
        load_dotenv(dotenv_path=os.path.join(HERE, "config", ".env"))
    key, secret = os.getenv("SHIOAJI_API_KEY"), os.getenv("SHIOAJI_SECRET_KEY")
    if not key:
        try:
            key, secret = st.secrets["SHIOAJI_API_KEY"], st.secrets["SHIOAJI_SECRET_KEY"]
        except Exception:
            pass
    if not key or not secret:
        return None                      # 朋友版：沒有金鑰，安靜改用 Yahoo
    api = sj.Shioaji()
    api.login(key, secret)               # 失敗會拋例外，不會被快取，下次重新整理再試
    t0 = time.time()
    while not api.Contracts.Stocks and time.time() - t0 < 10:
        time.sleep(0.5)
    return api


api = try_later("永豐登入", 300, init_api)      # 登入失敗：5 分鐘後再試，這段時間用證交所報價


# ==================== 資料 ====================
def is_tw(code):
    c = code.upper().replace(".TWO", "").replace(".TW", "")
    return code.upper().endswith((".TW", ".TWO")) or (len(c) >= 4 and c[:4].isdigit())


def _clean(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.rename(columns=lambda x: x.capitalize())
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def _history(sym, years):
    """Yahoo 歷史日 K（還原除權息）。台股 .TW 抓不到再試 .TWO；都抓不到就拋例外，才不會把失敗結果快取一小時"""
    start = (datetime.now() - timedelta(days=int(years * 365) + 200)).date()
    end = datetime.now().date() + timedelta(days=1)
    tries = [sym] + ([sym.replace(".TW", ".TWO")] if sym.endswith(".TW") else [])
    for s in tries:
        try:
            df = _clean(yf.download(s, start=start, end=end, progress=False, auto_adjust=True))
        except Exception:
            df = pd.DataFrame()
        if not df.empty:
            return df, s
    raise LookupError("Yahoo 沒有資料")


def fetch_history(sym, years=11):
    got = try_later(f"歷史資料 {sym}", 30, _history, sym, years)
    return got if got is not None else (pd.DataFrame(), sym)


@st.cache_data(ttl=30, show_spinner=False)
def fetch_tw_snapshot(code):
    """永豐即時快照，30 秒更新一次"""
    contract = api.Contracts.Stocks[code]
    if not contract:
        return None
    snap = api.snapshots([contract])[0]
    ts = pd.to_datetime(snap.ts)
    return {"ts": ts, "date": ts.normalize(), "open": snap.open, "high": snap.high,
            "low": snap.low, "close": snap.close, "name": getattr(contract, "name", ""),
            "chg": getattr(snap, "change_rate", None)}   # 永豐自己算的漲跌幅（%），比用 Yahoo 前一天收盤算準


@st.cache_data(ttl=30, show_spinner=False)
def fetch_us_latest(sym):
    """美股盤中：抓今天的 1 分 K（Yahoo 美股報價接近即時），合成今天的開高低收"""
    h = yf.Ticker(sym).history(period="1d", interval="1m", auto_adjust=True)
    if h is None or h.empty:
        return None
    h = h.dropna(subset=["Close"])
    if h.empty:
        return None
    t = h.index[-1]
    if t.tzinfo is None:
        t = t.tz_localize("America/New_York")
    return {"ts": t.tz_convert("Asia/Taipei").tz_localize(None),
            "date": t.tz_convert("America/New_York").tz_localize(None).normalize(),
            "open": float(h["Open"].iloc[0]), "high": float(h["High"].max()),
            "low": float(h["Low"].min()), "close": float(h["Close"].iloc[-1])}


@st.cache_data(ttl=86400, show_spinner=False)
def _yahoo_info(sym):
    info = yf.Ticker(sym).info
    return {"name": info.get("shortName") or info.get("longName") or sym,
            "type": (info.get("quoteType") or "").upper(), "category": info.get("category") or ""}


def yahoo_info(sym):
    return try_later(f"名稱 {sym}", 300, _yahoo_info, sym) or {"name": sym, "type": "", "category": ""}


def kind(code):
    """etf：給建議；stock、special（反向、期貨型 ETF）、unknown：只顯示位階"""
    c = re.sub(r"\.TWO?$", "", code.upper())
    if c in WATCH:
        return "etf"
    if is_tw(code):                                      # 台股 ETF 代號 00 開頭；字尾 R 反向、U 期貨
        return "stock" if not c.startswith("00") else "special" if c[-1] in "RU" else "etf"
    info = yahoo_info(code)
    if not info["type"]:
        return "unknown"
    if info["type"] != "ETF":
        return "stock"
    return "special" if re.search(r"Inverse|Trading--Misc|Volatility", info["category"]) else "etf"


def apply_bar(df, bar):
    """把即時價補到最後一根（同一天就更新，新的一天就新增）"""
    last = df.index[-1].normalize()
    if bar["date"] > last:
        row = pd.DataFrame({"Open": [bar["open"]], "High": [bar["high"]], "Low": [bar["low"]],
                            "Close": [bar["close"]], "Volume": [0.0]}, index=[bar["date"]])
        return pd.concat([df, row])
    if bar["date"] == last:
        df = df.copy()
        df.iloc[-1, df.columns.get_loc("High")] = max(df["High"].iloc[-1], bar["high"])
        df.iloc[-1, df.columns.get_loc("Low")] = min(df["Low"].iloc[-1], bar["low"])
        df.iloc[-1, df.columns.get_loc("Close")] = bar["close"]
    return df


@st.cache_data(ttl=20, show_spinner=False)
def fetch_mis_quote(code):
    """證交所即時行情（沒有永豐金鑰時用；延遲約幾秒到一分鐘）"""
    js = requests.get(f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=tse_{code}.tw|otc_{code}.tw&json=1&delay=0",
                      timeout=6, headers={"User-Agent": "Mozilla/5.0"}).json()
    for r in js.get("msgArray") or []:
        num = lambda k: float(r[k]) if r.get(k) not in (None, "", "-") else None
        px = num("z")
        if px is None:                                   # 這幾秒沒成交：用最佳買價
            b = (r.get("b") or "").split("_")[0]
            px = float(b) if b not in ("", "-") else None
        if not px:
            continue
        ts = pd.Timestamp(datetime.strptime(f'{r["d"]} {r.get("t", "13:30:00")}', "%Y%m%d %H:%M:%S"))
        y = num("y")
        return {"ts": ts, "date": ts.normalize(), "close": px, "open": num("o") or px,
                "high": num("h") or px, "low": num("l") or px, "name": r.get("n", ""),
                "chg": (px / y - 1) * 100 if y else None}
    return None


def load(code):
    """回傳 (日K, 名稱, 是否即時, 報價時間文字)"""
    tw = is_tw(code)
    sym = code.upper()
    if tw and not sym.endswith((".TW", ".TWO")):
        sym += ".TW"
    df, sym = fetch_history(sym)
    if df.empty:
        return None
    live, when, live_chg, name = False, None, None, WATCH.get(code.upper())
    clean = sym.replace(".TWO", "").replace(".TW", "")
    if tw and api is not None:
        try:
            bar = fetch_tw_snapshot(clean)
            if bar and bar["close"] > 0:
                df = apply_bar(df, bar)
                live, when, live_chg = True, bar["ts"], bar.get("chg")
                name = name or bar["name"]
        except Exception as e:
            print(f"永豐快照失敗：{e}")
    if tw and when is None:                              # 朋友版，或永豐快照失敗：證交所即時行情
        try:
            bar = fetch_mis_quote(clean)
            if bar and bar["close"] > 0:
                df = apply_bar(df, bar)
                when, live_chg = bar["ts"], bar.get("chg")
                name = name or bar["name"]
        except Exception as e:
            print(f"證交所即時行情失敗：{e}")
    if not tw:
        try:
            bar = fetch_us_latest(sym)
            if bar and bar["close"] > 0:
                df = apply_bar(df, bar)
                when = bar["ts"]
        except Exception as e:
            print(f"美股報價失敗：{e}")
    return df, name or yahoo_info(sym)["name"], live, when, sym, live_chg


# ==================== 指標 ====================
def williams_r(df, n=14):
    hh, ll = df["High"].rolling(n).max(), df["Low"].rolling(n).min()
    return -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)


def lohas(df):
    """樂活通道：週 K、20 週、倍數 4（跟原本 App 同一套公式），再對回每一天"""
    week = df.index.to_period("W-SUN")
    wk = df.groupby(week).agg(High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"))
    r = (wk["High"] - wk["Low"]) / (wk["High"] + wk["Low"])
    wk["MA"] = wk["Close"].rolling(20).mean()
    wk["UB"] = (wk["High"] * (1 + 4 * r)).rolling(20).mean()
    wk["LB"] = (wk["Low"] * (1 - 4 * r)).rolling(20).mean()
    return pd.DataFrame(wk.loc[week, ["MA", "UB", "LB"]].to_numpy(), index=df.index, columns=["MA", "UB", "LB"])


def zscore(close, years=None, today=None, start=None, end=None, log=False):
    """五線譜位階：從今天往回 N×365 天（或自訂起訖日），以交易日序號回歸；對數模式先取 log"""
    if years is not None:
        start, end = pd.Timestamp(today) - pd.Timedelta(days=int(years * 365)), None
    w = close[close.index >= pd.Timestamp(start)]
    if end is not None:
        w = w[w.index <= pd.Timestamp(end)]
    if len(w) < 20:
        return None
    y = np.log(w.values) if log else w.values
    x = np.arange(len(w))
    b, a = np.polyfit(x, y, 1)
    sd = np.std(y - (b * x + a))
    return float((y[-1] - (b * x[-1] + a)) / sd)


def follows_vix(code):
    """VIX 看的是股市：債券、商品、貨幣型 ETF 不套用"""
    c = re.sub(r"\.TWO?$", "", code.upper())
    if c in WATCH:
        return True
    if is_tw(code):
        return c[-1] not in "BD"                         # 字尾 B 債券、D 主動式債券
    return not re.search(r"Bond|Government|Treasury|Muni|Commodit|Digital|Currency|Money|Preferred", yahoo_info(code)["category"])


def vix_series():
    df, _ = fetch_history("^VIX", years=3)
    return None if df.empty else df["Close"]


# ==================== 文字 ====================
def sgn(z):
    return ("−" if z < 0 else "+") + f"{abs(z):.2f}"


def p2(v):
    return f"{v:,.0f}" if v >= 1000 else f"{v:.2f}"


def zcls(z):
    return "hi" if z >= 1 else "lo" if z <= -1 else "mid"


def rule_row(k, v, pill, pill_cls, sub=""):
    s = f'<span class="s">{sub}</span>' if sub else ""
    return (f'<li><span class="k">{k}</span><span class="v">{v}</span>'
            f'<span class="st"><span class="pill {pill_cls}">{pill}</span></span>{s}</li>')


def weekday_tw(d):
    return "一二三四五六日"[d.weekday()]


def advice(z, above=False, vix=None):
    """
    ETF 在某個期間的建議：(標題, 一句話, 循環那行的標籤)
    above：股價在樂活通道上緣之上，只影響賣；vix：只在恐慌時影響買
    """
    if z >= SELL_Z:
        return "賣點", ("偏貴，但還在漲，先不急著賣。" if above else '偏貴，<b class="hi">可以賣一部分</b>，剩下的繼續抱著。'), ("賣點", "sell")
    if vix is not None and vix >= PANIC:                 # 極度恐慌：不管便不便宜都一樣
        return "買點", '市場極度恐慌，<b class="lo">大力買進</b>。', ("買點", "buy") if z <= BUY_Z else ("持有", "idle")
    if z <= BUY_Z:
        return "買點", f'{"很" if z <= CHEAP_Z else "偏"}便宜，<b class="lo">可以買</b>。', ("買點", "buy")
    if vix is not None and vix >= FEAR:
        return "買點", '市場恐慌，<b class="lo">可以買一點</b>。', ("持有", "idle")
    return "持有", "繼續抱著" + ("；接近 +2，漲多了，留意。" if z >= 1.8 else "。"), ("持有", "idle")


# ==================== 畫面 ====================
qp = st.query_params
default = qp.get("t", "00631L").upper()
st.markdown('<div class="masthead"><div class="title">樂活五線譜</div></div>', unsafe_allow_html=True)

def _on_pick():
    st.session_state.typed = ""


def _on_type():
    if st.session_state.typed.strip():
        st.session_state.pick = None


if "pick" not in st.session_state:
    st.session_state.pick = default if default in WATCH else None
    st.session_state.typed = "" if default in WATCH else default
c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
with c1:
    st.pills("常用標的", list(WATCH), label_visibility="collapsed", key="pick", on_change=_on_pick)
with c2:
    st.text_input("其他代號", placeholder="🔍 其他代號", label_visibility="collapsed", key="typed", on_change=_on_type)
code = st.session_state.typed.strip().upper() or st.session_state.pick or "00631L"
_base = re.sub(r"\.TWO?$", "", code)
if _base in WATCH:                       # 輸入 00631L.TW 也算常用清單
    code = _base
if qp.get("t", "").upper() != code:
    st.query_params["t"] = code

with st.spinner("讀取資料中…"):
    got = load(code)
if got is None:
    st.error(f"抓不到「{escape(code)}」的資料：代號可能有誤，或是 Yahoo 暫時連不上，請稍後再試。")
    st.stop()
df, name, live, when, sym, live_chg = got
if len(df) < 2:
    st.info(f"「{escape(code)}」剛上市，資料還不到兩天，暫時無法計算。")
    st.stop()
today = datetime.now(TW_TZ).date()

close = df["Close"]
wr = williams_r(df)
lh = lohas(df)
last, prev = float(close.iloc[-1]), float(close.iloc[-2])
chg = live_chg / 100 if live_chg is not None else last / prev - 1
d = df.index[-1]

# --- 標頭 ---
def market_now(code):
    """(當地現在時間, 是不是交易時段)：台股 9:00～13:30；美股 美東 9:30～16:00（週一～五，還沒排除假日）"""
    tw = is_tw(code)
    now = pd.Timestamp.now(tz=TW_TZ if tw else "America/New_York")
    m = now.hour * 60 + now.minute
    lo, hi = (540, 810) if tw else (570, 960)
    return now, now.weekday() < 5 and lo <= m < hi


now_local, is_open = market_now(code)
if is_open and when is None:
    when_txt = "<br>報價暫時抓不到"
elif is_open and d.date() == now_local.date():      # 報價日期是今天才算盤中（國定假日會停在前一個交易日）
    when_txt = f"盤中 {when:%H:%M}"
else:
    when_txt = "收盤"
delay = "" if live or not is_tw(code) else '<br><span class="delay">延遲報價</span>'
st.markdown(f"""
<section class="head">
  <div class="name">{escape(name)}　{escape(code)}</div>
  <div class="date num">{d.month}/{d.day}（{weekday_tw(d)}）{when_txt}{delay}</div>
  <div class="num"><span class="price">{p2(last)}</span><span class="chg {'up' if chg >= 0 else 'down'}">{'+' if chg >= 0 else '−'}{abs(chg):.2%}</span></div>
</section>""", unsafe_allow_html=True)

# --- 期間與算法（最上面的建議、圖、規則清單都跟著它） ---
PERIODS = {"0.5 年": 0.5, "1 年": 1, "3.5 年": 3.5, "10 年": 10, "自訂": None}
if "per" not in st.session_state:
    st.session_state.per = next((k for k, v in PERIODS.items() if v is not None and str(v) == qp.get("p")), "0.5 年")
    st.session_state.alg = "對數" if qp.get("a") == "log" else "一般"
if not st.session_state.get("per"):
    st.session_state.per = "0.5 年"
if not st.session_state.get("alg"):
    st.session_state.alg = "一般"
yrs = PERIODS[st.session_state.per]
is_log = st.session_state.alg == "對數"
if is_log and qp.get("a") != "log":      # 記在網址，點「其他週期」重新載入後才不會跳回一般
    st.query_params["a"] = "log"
elif not is_log and "a" in qp:
    del st.query_params["a"]
# 自訂期間：起日、迄日分成兩個日期框，各點一次就好（不用在同一個月曆點兩次）
D_MIN, D_MAX = df.index[0].date(), d.date()
if "d0" not in st.session_state:
    st.session_state.d0 = max((d - pd.DateOffset(years=1)).date(), D_MIN)
    st.session_state.d1 = D_MAX
elif st.session_state.d0 and st.session_state.d1:
    # 換標的或換日：迄日原本選在最新一天就跟著最新；超出這檔資料範圍的日期拉回範圍內，不然日期框會當掉
    if st.session_state.d1 == st.session_state.get("_d_max"):
        st.session_state.d1 = D_MAX
    st.session_state.d0 = min(max(st.session_state.d0, D_MIN), D_MAX)
    st.session_state.d1 = min(max(st.session_state.d1, D_MIN), D_MAX)
st.session_state["_d_max"] = D_MAX
_s, _e = st.session_state.d0, st.session_state.d1
if not _s or not _e or _e <= _s:
    _s, _e = max((d - pd.DateOffset(years=1)).date(), D_MIN), D_MAX
rng = (_s, _e)
past_end = yrs is None and rng[1] < D_MAX      # 自訂的迄日不是最新一天：只是當時的位階
covers = lambda y: df.index[0] <= pd.Timestamp(today) - pd.Timedelta(days=int(y * 365) - 14)      # 上市夠不夠久

w_now = float(wr.iloc[-1])
ma, ub, lb = (float(lh[c].iloc[-1]) for c in ("MA", "UB", "LB"))
kd = kind(code)

# --- 建議：跟著選的期間（打開先看 0.5 年） ---
z_now = zscore(close, yrs, today, log=is_log) if yrs else zscore(close, start=rng[0], end=rng[1], log=is_log)
if z_now is not None and (not np.isfinite(z_now) or (yrs and not covers(yrs))):      # 上市不夠久
    z_now = None
vix_s = vix_series()
vx = None if vix_s is None else float(vix_s.iloc[-1])
fear = vx if kd == "etf" and vx is not None and vx >= FEAR and follows_vix(code) else None
has_adv = kd == "etf" and yrs in ADVICE_YEARS
v_z, subs, cyc_pill = "", [], None
if z_now is None:
    v_title = "資料不足"
else:
    v_z = f'<span class="z num {zcls(z_now)}">{sgn(z_now)}</span>'
    if has_adv:
        v_title, cyc_sub, cyc_pill = advice(z_now, last > ub, fear)
        subs.append(cyc_sub)
        if fear and z_now < SELL_Z:
            subs.append(f"VIX {fear:.1f}：過去這種時候買進，一年後多半是賺的；但 2008 年那次，之後美股又跌了四成。")
    else:
        v_title = "當時位階" if past_end else "位階"
        if kd == "etf":
            subs.append("這個期間只供參考。")

dd_now = last / float(close.iloc[-252:].max()) - 1
drop, span = abs(float((close / close.cummax() - 1).min())), (d - df.index[0]).days // 365
when_drop = f"近 {span} 年" if span else "上市以來"
big = WORST.get(re.sub(r"\.TWO?$", "", code))
if big and big[0] > drop:
    drop, when_drop = big[0], f"{big[1]} 年"
if kd == "etf":
    subs.append(("現在是近一年最高點" if dd_now >= 0 else f"比近一年高點低 {abs(dd_now):.1%}") +
                f"；{when_drop}曾從高點跌 {drop:.0%}，資金不要一次用完。")
else:
    subs.append({"stock": "個股跌深不一定會漲回來，不給買賣建議。", "special": "反向、期貨型 ETF 不適合長期持有，不給買賣建議。",
                 "unknown": "暫時查不到這檔是不是 ETF，先只顯示位階。"}[kd])

per_label = f"{yrs:g} 年" if yrs else f"{rng[0]:%Y/%m/%d}～{rng[1]:%Y/%m/%d} "
others = {y: zscore(close, y, today, log=is_log) for y in (0.5, 1, 3.5, 10) if y != yrs and covers(y)}
cyc_html = "".join(
    f'<a href="?t={quote(code)}&p={y:g}{"&a=log" if is_log else ""}" target="_self"><small>{y:g} 年</small><span class="{zcls(o)}">{sgn(o)} SD</span></a>'
    for y, o in others.items() if o is not None)
st.markdown(f"""
<section class="verdict">
  <p class="lab">{per_label}{"循環" if has_adv else "五線譜"}</p>
  <p class="t">{v_title}{v_z}</p>
  {"".join(f"<p>{x}</p>" for x in subs)}
  {f'<div class="cycles num"><span class="h">其他週期<br>（參考）</span>{cyc_html}</div>' if cyc_html else ''}
</section>""", unsafe_allow_html=True)

try:
    opts = st.container(horizontal=True, gap="small")
except TypeError:                    # 舊版 Streamlit 沒有 horizontal
    opts = st.container()
with opts:
    st.segmented_control("期間", list(PERIODS), key="per", label_visibility="collapsed")
    st.segmented_control("算法", ["一般", "對數"], key="alg", label_visibility="collapsed")
if yrs is None:
    try:                                              # 起日、迄日放同一排
        row = st.container(horizontal=True, gap="xsmall", vertical_alignment="center")
    except Exception:                                 # 舊版 Streamlit 不支援時，照一般排法
        row = st.container()
    with row:
        for lab, ky in (("起日", "d0"), ("迄日", "d1")):
            st.markdown(f'<span class="cus-lab">{lab}</span>', unsafe_allow_html=True)
            st.date_input(lab, key=ky, min_value=D_MIN, max_value=D_MAX, format="YYYY/MM/DD",
                          label_visibility="collapsed", width=136)

# --- 圖 ---
keep = df.index >= df.index[-1] - pd.Timedelta(days=3653)
rnd = lambda s, n=4: [None if not np.isfinite(v) else round(float(v), n) for v in s]
data = {
    "today": today.isoformat(), "period": f"{yrs:g}" if yrs else "c", "log": is_log,
    "d0": rng[0].isoformat() if yrs is None else None, "d1": rng[1].isoformat() if yrs is None else None,
    "dates": [x.strftime("%Y-%m-%d") for x in df.index[keep]],
    "close": rnd(close[keep]), "ma": rnd(lh["MA"][keep]), "ub": rnd(lh["UB"][keep]),
    "lb": rnd(lh["LB"][keep]), "wr": rnd(wr[keep], 1),
}
with open(os.path.join(HERE, "chart_template.html"), encoding="utf-8") as fh:
    tpl = fh.read()
chart_html = tpl.replace("__DATA__", json.dumps(data, separators=(",", ":")))
if hasattr(st, "iframe"):          # 新版 Streamlit：高度自動配合內容
    st.iframe(chart_html, height="content")
else:
    components.html(chart_html, height=430)   # 舊版只能固定高度

# --- 規則清單 ---
rows = []
if cyc_pill:
    rows.append(rule_row("🔁 循環", f'目前 <span class="{zcls(z_now)}">{sgn(z_now)} SD</span>', *cyc_pill,
                         "" if cyc_pill[1] == "idle" else cyc_sub.replace("<b", "<span").replace("</b>", "</span>").rstrip("。")))
if np.isfinite(w_now):
    wp = ("超賣", "buy") if w_now <= -80 else ("超買", "sell") if w_now >= -20 else ("中間", "idle")
    rows.append(rule_row("📉 威廉", f"{w_now:.0f}", *wp))
if np.isfinite(ub):
    edges = f'上緣 <span class="lv sell">{p2(ub)}</span>｜下緣 <span class="lv buy">{p2(lb)}</span>'
    if last > ub:
        rows.append(rule_row("🌈 樂活", "突破上緣", "突破上緣", "sell",
                             f"股價飆漲中，若要避免錯失漲幅，跌回上緣 {p2(ub)} 以下再賣出<br>{edges}"))
    elif last < lb:
        rows.append(rule_row("🌈 樂活", "跌破下緣", "跌破下緣", "buy",
                             f"股價狂跌中，若要避免接刀，漲回下緣 {p2(lb)} 以上再買進<br>{edges}"))
    elif last < ma:
        rows.append(rule_row("🌈 樂活", "在通道內", "通道內", "idle",
                             f"回到中線 {p2(ma)} 之前，都還算相對低檔<br>{edges}"))
    else:
        rows.append(rule_row("🌈 樂活", "在通道內", "通道內", "idle", f"已回到中線 {p2(ma)} 之上<br>{edges}"))
if vx is not None:
    vp = ("極度恐慌", "buy") if vx >= 40 else ("恐慌", "idle") if vx >= 30 else ("偏緊張", "idle") if vx >= 20 else ("平靜", "idle")
    vix_tip = f"{FEAR} 以上市場恐慌，可以買一點；{PANIC} 以上極度恐慌，大力買進" if kd == "etf" and follows_vix(code) else ""
    rows.append(rule_row("😨 VIX", f"{vx:.1f}", *vp, vix_tip))
st.markdown(f'<ul class="rules num">{"".join(rows)}</ul><div class="foot">僅供參考，請自行判斷。</div>',
            unsafe_allow_html=True)


# --- 盤中自動更新：交易時間每 60 秒重新抓報價、重算一次（不用一直按按鈕） ---
st.session_state["_full_run"] = time.time()
if is_open and hasattr(st, "fragment"):
    @st.fragment(run_every=60)
    def _auto_refresh():
        if time.time() - st.session_state.get("_full_run", 0) > 50:
            st.rerun()
    _auto_refresh()
