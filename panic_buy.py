# -*- coding: utf-8 -*-
"""
panic_buy.py — 恐慌抄底系統（整理自 YuJie 的方法），單一檔案版

  python panic_buy.py scan [--force] [--update-margin] [--holdings 2330:1000,3017] ...
  python panic_buy.py backtest [--stocks] [--update-margin] ...

方法對照：
  * 只在多頭年做（季線、半年線都向上）
  * 大盤「創高後」回檔季線才有支撐（兩次摸季線之間必須創高）
  * 恐慌連續大黑K：第二根最好買、第三根續加碼
  * 融資餘額自近一年高點回落 >= 20%（斷頭潮）
  * 選股：千金股 + 站上季線 + 恐慌期間比大盤抗跌 + 離240日高點近；一族群一檔、3~5族群 + 台積電
  * 持股健檢：汰弱留強、投信高檔大賣
輸出：results/scan_log.md（最新在最上面）、results/backtest_report.md 與 csv
"""
from __future__ import annotations
import os, re, sys, json, time, pickle, argparse, datetime as dt
from dataclasses import dataclass
import numpy as np
import pandas as pd
import requests
import os, re, json, time, datetime as dt
from dataclasses import dataclass
import numpy as np
import pandas as pd
import requests

DATA_DIR = "data"
RESULT_DIR = "results"
TW = dt.timezone(dt.timedelta(hours=8))
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

INDUSTRY_NAME = {
    "01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織", "05": "電機機械",
    "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠",
    "12": "汽車", "14": "建材營造", "15": "航運", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他", "21": "化學", "22": "生技醫療", "23": "油電燃氣",
    "24": "半導體", "25": "電腦及週邊", "26": "光電", "27": "通信網路",
    "28": "電子零組件", "29": "電子通路", "30": "資訊服務", "31": "其他電子",
    "35": "文化創意", "36": "運動休閒", "37": "居家生活",
}


# ----------------------------------------------------------------------------
# 參數
# ----------------------------------------------------------------------------
@dataclass
class Params:
    # --- 大盤訊號 ---
    panic_drop: float = 2.0      # 單日跌幅 >= 此值(%) 視為「大黑K」（對話：要很大根才算）
    touch_tol: float = 1.5       # 盤中最低價 <= 季線*(1+此值%) 視為「摸到季線」
    margin_drop: float = 20.0    # 融資餘額自近一年高點回落 >= 此值(%) 視為融資斷頭潮
    margin_lookback: int = 250   # 融資「年度最高點」回看天數
    high_window: int = 240       # 「創高」= 收盤創 N 日新高
    # --- 選股 ---
    min_price: float = 1000.0    # 千金股門檻（0 = 不限）
    price_top_pct: float = 0.0   # >0 時改用「全市場股價前 N%」當高價股，覆蓋 min_price
    max_dist_hi: float = 15.0    # 距 240 日高點不超過 N%（右上角）
    need_bull: bool = True       # 要求個股 20MA > 60MA
    require_trust: bool = False  # 要求近 5 日投信買超 > 0
    exclude_disposal: bool = True
    max_groups: int = 5          # 對話：盡量找 3-5 個不同族群
    per_group: int = 1           # 一個族群只挑 N 檔


# ----------------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------------
def _num(x) -> float:
    try:
        return float(str(x).replace(",", "").replace("+", "").strip())
    except Exception:
        return np.nan


def http_json(url, params=None, retries=3, wait=3.0):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            if r.status_code == 200 and r.text.strip():
                return r.json()
        except Exception:
            pass
        time.sleep(wait * (i + 1))
    return None


def now_tw() -> dt.datetime:
    return dt.datetime.now(TW)


def md_table(df: pd.DataFrame, floatfmt="{:.2f}") -> str:
    if df is None or df.empty:
        return "_（無）_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------
# 大盤資料
# ----------------------------------------------------------------------------
def load_index(years: int = 7) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download("^TWII", period=f"{years}y", interval="1d",
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close"]]


# ----------------------------------------------------------------------------
# 融資餘額（上市，證交所 MI_MARGN「融資金額(仟元)」今日餘額）
# ----------------------------------------------------------------------------
MARGIN_CSV = os.path.join(DATA_DIR, "margin_balance.csv")


def fetch_twse_margin(date: dt.date):
    j = http_json("https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN",
                  params=dict(date=date.strftime("%Y%m%d"), selectType="MS", response="json"))
    if not j or j.get("stat") != "OK":
        return None
    for t in j.get("tables", []) or []:
        for row in t.get("data", []) or []:
            if row and "融資金額" in str(row[0]):
                v = _num(row[-1])
                return v * 1000 if not np.isnan(v) else None  # 仟元 -> 元
    return None


def load_margin() -> pd.Series:
    if not os.path.exists(MARGIN_CSV):
        return pd.Series(dtype=float)
    d = pd.read_csv(MARGIN_CSV, parse_dates=["date"])
    d = d[d["status"] == "ok"].dropna(subset=["balance"])
    return d.set_index("date")["balance"].sort_index()


def update_margin(trading_days, max_new=400, sleep=2.5):
    """增量更新 data/margin_balance.csv；只抓大盤實際有交易的日子。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(MARGIN_CSV):
        ex = pd.read_csv(MARGIN_CSV, parse_dates=["date"])
    else:
        ex = pd.DataFrame(columns=["date", "balance", "status"])
    done = set(pd.to_datetime(ex["date"]).dt.date)
    todo = [d for d in sorted(set(pd.to_datetime(trading_days).date)) if d not in done]
    todo = todo[:max_new]
    today = now_tw().date()
    new_rows, got = [], 0
    for d in todo:
        v = fetch_twse_margin(d)
        if v is not None:
            new_rows.append(dict(date=d, balance=v, status="ok")); got += 1
        elif (today - d).days > 7:   # 太舊還抓不到 → 視為永久缺資料，不再重試
            new_rows.append(dict(date=d, balance=np.nan, status="none"))
        time.sleep(sleep)
    if new_rows:
        out = pd.concat([ex, pd.DataFrame(new_rows)], ignore_index=True)
        out["date"] = pd.to_datetime(out["date"])
        out = out.drop_duplicates("date", keep="last").sort_values("date")
        out.to_csv(MARGIN_CSV, index=False)
    print(f"[margin] 本次新增 {got} 筆（待補 {len(todo)} 日）")


# ----------------------------------------------------------------------------
# 大盤特徵與訊號
# ----------------------------------------------------------------------------
def market_features(idx: pd.DataFrame, margin: pd.Series, p: Params) -> pd.DataFrame:
    c = idx["Close"]
    f = pd.DataFrame(index=idx.index)
    f["close"] = c
    f["low"] = idx["Low"]
    f["ret"] = c.pct_change() * 100
    for n in (5, 10, 20, 60, 120, 240):
        f[f"ma{n}"] = c.rolling(n).mean()
    f["hi"] = c.rolling(p.high_window, min_periods=120).max()
    f["dd_hi"] = (c / f["hi"] - 1) * 100
    f["newhigh"] = (c >= f["hi"]) & f["hi"].notna()
    # 多頭年：季線、半年線都仍向上（空頭年如 2022 不做）
    f["bull"] = (f["ma60"] > f["ma60"].shift(20)) & (f["ma120"] > f["ma120"].shift(20))
    # 摸季線 + 「兩次摸季線之間必須創高」
    f["touch"] = f["low"] <= f["ma60"] * (1 + p.touch_tol / 100)
    touch = f["touch"].fillna(False).to_numpy()
    nh = f["newhigh"].to_numpy()
    valid = np.zeros(len(f), bool)
    start = np.zeros(len(f), bool)
    hf, cur = False, False
    for i in range(len(f)):
        if nh[i]:
            hf = True
        if touch[i]:
            if i == 0 or not touch[i - 1]:
                cur = hf
                hf = False
                start[i] = True
            valid[i] = cur
        else:
            cur = False
    f["touch_valid"] = valid
    f["touch_valid_start"] = valid & start
    # 恐慌黑K連續根數
    bb = (f["ret"] <= -p.panic_drop).fillna(False)
    f["black"] = bb
    f["black_run"] = bb.astype(int).groupby((~bb).cumsum()).cumsum()
    f["panic2"] = f["black_run"] == 2
    f["panic3"] = f["black_run"] == 3
    # 融資
    m = margin.reindex(f.index.union(margin.index)).ffill().reindex(f.index) if len(margin) else pd.Series(np.nan, index=f.index)
    f["margin"] = m
    f["margin_dd"] = (m / m.rolling(p.margin_lookback, min_periods=60).max() - 1) * 100
    f["margin_chg10"] = (m / m.shift(10) - 1) * 100
    f["margin_flush"] = f["margin_dd"] <= -p.margin_drop
    f["margin_flush30"] = f["margin_dd"] <= -30
    # 綜合等級
    base = (f["panic2"] | f["panic3"]) & f["bull"]
    two = f["margin_flush"].astype(int) + f["touch_valid"].astype(int)
    f["grade"] = np.select([base & (two == 2), base & (two == 1), base], ["A", "B", "C"], "")
    return f


def first_days(flag: pd.Series, min_gap: int = 20):
    """把連續成立的 flag 壓成事件日（事件之間至少間隔 min_gap 個交易日）。"""
    out, last = [], -10 ** 9
    for i in np.flatnonzero(flag.fillna(False).to_numpy()):
        if i - last >= min_gap:
            out.append(flag.index[i])
        last = i if i - last >= min_gap else last
    return out


# ----------------------------------------------------------------------------
# 個股資料
# ----------------------------------------------------------------------------
def fetch_universe() -> pd.DataFrame:
    rows = []
    j = http_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL") or []
    for d in j:
        code = str(d.get("Code", "")).strip()
        if re.fullmatch(r"\d{4}", code) and not code.startswith("00"):
            rows.append(dict(code=code, name=d.get("Name", ""), market="TWSE",
                             close=_num(d.get("ClosingPrice")), change=_num(d.get("Change"))))
    j = http_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes") or []
    for d in j:
        code = str(d.get("SecuritiesCompanyCode", "")).strip()
        if re.fullmatch(r"\d{4}", code) and not code.startswith("00"):
            rows.append(dict(code=code, name=d.get("CompanyName", ""), market="TPEx",
                             close=_num(d.get("Close")), change=_num(d.get("Change"))))
    u = pd.DataFrame(rows)
    if u.empty:
        return u
    u["pct"] = u["change"] / (u["close"] - u["change"]) * 100
    return u.drop_duplicates("code").reset_index(drop=True)


def ticker_of(code: str, market: str) -> str:
    return f"{code}.TW" if market == "TWSE" else f"{code}.TWO"


def download_close(tickers, years=2, batch=80) -> pd.DataFrame:
    import yfinance as yf
    frames = []
    for i in range(0, len(tickers), batch):
        b = tickers[i:i + batch]
        try:
            df = yf.download(b, period=f"{years}y", interval="1d", auto_adjust=False,
                             progress=False, threads=True, group_by="column")
        except Exception as e:
            print("[yf] 批次失敗", e); continue
        if df is None or df.empty:
            continue
        c = df["Close"]
        if isinstance(c, pd.Series):
            c = c.to_frame(b[0])
        frames.append(c)
        time.sleep(1)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1)
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.loc[:, ~out.columns.duplicated()].dropna(axis=1, how="all")


def fetch_industry() -> dict:
    m = {}
    for d in http_json("https://openapi.twse.com.tw/v1/opendata/t187ap03_L") or []:
        m[str(d.get("公司代號", "")).strip()] = str(d.get("產業別", "")).strip()
    for d in http_json("https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O") or []:
        m[str(d.get("SecuritiesCompanyCode", "")).strip()] = str(d.get("SecuritiesIndustryCode", "")).strip()
    return m


# 題材族群（可自行增減；沒列到的股票會用證交所產業別當族群）
GROUPS = {
    "散熱": ["3017", "3324", "6230"],
    "光學鏡頭": ["3008", "3406"],
    "ABF載板": ["3037", "8046", "3189"],
    "AI伺服器": ["6669", "2345"],
    "被動元件": ["2327", "2492", "6173"],
}


def load_groups() -> dict:
    """{code: 族群}"""
    return {c: name for name, codes in GROUPS.items() for c in codes}


def fetch_disposal(today: dt.date) -> set:
    def roc(y, m, d): return dt.date(int(y) + 1911, int(m), int(d))
    codes = set()
    for url, key in [("https://openapi.twse.com.tw/v1/announcement/punish", "Code"),
                     ("https://www.tpex.org.tw/openapi/v1/tpex_disposal_information", "SecuritiesCompanyCode")]:
        for d in http_json(url) or []:
            code = str(d.get(key, "")).strip()
            period = " ".join(str(v) for k, v in d.items() if "Period" in str(k))
            try:
                ds = re.findall(r"(\d{2,3})/(\d{1,2})/(\d{1,2})", period)
                if len(ds) >= 2:
                    s, e = roc(*ds[0]), roc(*ds[1])
                else:
                    c7 = re.findall(r"\d{7}", period)
                    if len(c7) < 2:
                        continue
                    s, e = roc(c7[0][:3], c7[0][3:5], c7[0][5:]), roc(c7[1][:3], c7[1][3:5], c7[1][5:])
                if s <= today <= e:
                    codes.add(code)
            except Exception:
                continue
    return codes


# ----------------------------------------------------------------------------
# 投信（三大法人買賣超：投信買賣超股數）
# ----------------------------------------------------------------------------
def _parse_trust(j, code_key, net_key) -> dict:
    if not j:
        return {}
    tbl = j["tables"][0] if j.get("tables") else (j if j.get("fields") else None)
    if not tbl or not tbl.get("fields"):
        return {}
    fields = [re.sub(r"\s|<br>", "", str(x)) for x in tbl["fields"]]
    ci = next((i for i, x in enumerate(fields) if code_key in x), None)
    ti = next((i for i, x in enumerate(fields) if net_key in x), None)
    if ci is None or ti is None:
        return {}
    out = {}
    for row in tbl.get("data", []) or []:
        code = str(row[ci]).strip()
        v = _num(row[ti])
        if code and not np.isnan(v):
            out[code] = v / 1000.0   # 股 → 張
    return out


def fetch_trust_day(date: dt.date) -> dict:
    out = {}
    j = http_json("https://www.twse.com.tw/rwd/zh/fund/T86",
                  params=dict(date=date.strftime("%Y%m%d"), selectType="ALLBUT0999", response="json"))
    out.update(_parse_trust(j, "證券代號", "投信買賣超股數"))
    roc_d = f"{date.year - 1911}/{date.month:02d}/{date.day:02d}"
    j = http_json("https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php",
                  params=dict(l="zh-tw", o="json", se="EW", t="D", d=roc_d))
    out.update(_parse_trust(j, "代號", "投信買賣超"))
    return out


def trust_matrix(dates) -> pd.DataFrame:
    """回傳 日期 × 股票代號 的投信買賣超（張）。抓不到的日子整列為 NaN。"""
    rows = {}
    for d in dates:
        rows[pd.Timestamp(d)] = fetch_trust_day(pd.Timestamp(d).date())
        time.sleep(1.5)
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


# ----------------------------------------------------------------------------
# 選股
# ----------------------------------------------------------------------------
def stock_metrics(close_w: pd.DataFrame, mkt_close: pd.Series, ref_date) -> pd.DataFrame:
    """以 ref_date（恐慌前一天收盤）為基準，計算個股相對大盤的抗跌程度與位階。"""
    c = close_w.ffill()
    last = c.iloc[-1]
    ref_c = c.loc[:ref_date].iloc[-1]
    m = pd.DataFrame(index=c.columns)
    m["close"] = last
    m["ret_today"] = c.pct_change().iloc[-1] * 100
    m["ma5"] = c.rolling(5).mean().iloc[-1]
    m["ma20"] = c.rolling(20).mean().iloc[-1]
    m["ma60"] = c.rolling(60).mean().iloc[-1]
    hi = c.rolling(240, min_periods=100).max().iloc[-1]
    m["dist_hi"] = (last / hi - 1) * 100
    m["ret_win"] = (last / ref_c - 1) * 100
    mk = mkt_close.loc[:ref_date].iloc[-1]
    m["mkt_win"] = (mkt_close.iloc[-1] / mk - 1) * 100
    m["rs"] = m["ret_win"] - m["mkt_win"]     # >0 = 比大盤抗跌
    m["above_q"] = last > m["ma60"]
    m["bull"] = m["ma20"] > m["ma60"]
    return m


def pick_basket(m: pd.DataFrame, uni: pd.DataFrame, trust5: pd.Series, disposal: set,
                industry: dict, groups: dict, p: Params):
    """回傳 (全部合格名單, 一族群一檔的籃子)。"""
    d = m.join(uni.set_index("code")[["name", "market"]], how="left")
    thr = p.min_price
    if p.price_top_pct > 0 and len(uni):
        thr = float(uni["close"].quantile(1 - p.price_top_pct / 100))
    d["trust5"] = trust5.reindex(d.index)
    d["disposal"] = d.index.isin(disposal)
    ok = (d["close"] >= thr) & d["above_q"] & (d["rs"] > 0) & (d["dist_hi"] >= -p.max_dist_hi)
    if p.need_bull:
        ok &= d["bull"]
    if p.exclude_disposal:
        ok &= ~d["disposal"]
    if p.require_trust:
        ok &= d["trust5"] > 0
    cand = d[ok].copy()
    cand["group"] = [groups.get(c) or INDUSTRY_NAME.get(industry.get(c, ""), industry.get(c, "") or "其他")
                     for c in cand.index]
    cand = cand.sort_values("rs", ascending=False)
    basket = (cand.groupby("group", sort=False).head(p.per_group))
    basket = basket.head(p.max_groups * p.per_group)
    return cand, basket, thr


# ----------------------------------------------------------------------------
# 持股健檢：汰弱留強 + 投信高檔大賣
# ----------------------------------------------------------------------------
def check_holdings(holdings: dict, close_w: pd.DataFrame, f: pd.DataFrame,
                   trust: pd.DataFrame | None, sell_lots: float = 1000) -> pd.DataFrame:
    c = close_w.ffill()
    mk = f.iloc[-1]
    rows = []
    for code, cost in holdings.items():
        t = code if code in c.columns else None
        if t is None:
            rows.append(dict(code=code, flags="查無價格資料")); continue
        s = c[t].dropna()
        last, ret = s.iloc[-1], s.pct_change().iloc[-1] * 100
        ma5, ma20, ma60 = s.rolling(5).mean().iloc[-1], s.rolling(20).mean().iloc[-1], s.rolling(60).mean().iloc[-1]
        hi = s.rolling(240, min_periods=100).max().iloc[-1]
        flags = []
        if mk["ret"] >= 1 and ret <= 0:
            flags.append("大盤漲、個股不漲(弱於大盤)")
        if mk["close"] > mk["ma5"] and last < ma20:
            flags.append("大盤在5日線上、個股還在月線下")
        if mk["close"] < mk["ma20"] and last < ma20:
            flags.append("大盤破月線、個股也在月線下")
        if mk["close"] < mk["ma60"] and last < ma60:
            flags.append("大盤破季線、個股也在季線下")
        if cost and last / cost - 1 <= -0.10:
            flags.append("虧損超過10%")
        tl = None
        if trust is not None and code in trust.columns:
            col = trust[code].dropna()
            if len(col) >= 3:
                tl = col.iloc[-1]
                prev = col.iloc[:-1].tail(10).sum()
                if last >= hi * 0.90 and tl <= -sell_lots and prev > 0:
                    flags.append(f"高檔投信轉賣超{abs(tl):.0f}張(前10日淨買{prev:.0f}張)→留意獲利了結")
        rows.append(dict(code=code, close=last, ret_today=ret,
                         pnl_pct=(last / cost - 1) * 100 if cost else np.nan,
                         vs_ma20=(last / ma20 - 1) * 100, vs_ma60=(last / ma60 - 1) * 100,
                         dist_hi=(last / hi - 1) * 100, trust_last=tl,
                         flags="；".join(flags) if flags else "OK"))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 事件研究（回測用）
# ----------------------------------------------------------------------------
def forward_table(close: pd.Series, dates, horizons=(5, 10, 30)) -> pd.DataFrame:
    rows = []
    for d in dates:
        i = close.index.get_loc(d)
        row = {"date": d.date(), "close": close.iloc[i]}
        for h in horizons:
            if i + h < len(close):
                row[f"r{h}"] = (close.iloc[i + h] / close.iloc[i] - 1) * 100
                row[f"mdd{h}"] = (close.iloc[i + 1:i + h + 1].min() / close.iloc[i] - 1) * 100
            else:
                row[f"r{h}"], row[f"mdd{h}"] = np.nan, np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, horizons=(5, 10, 30)) -> pd.DataFrame:
    rows = []
    for h in horizons:
        if f"r{h}" not in df or df.empty:
            continue
        s = df[f"r{h}"].dropna()
        rows.append(dict(持有天數=h, 事件數=len(s),
                         平均報酬=s.mean() if len(s) else np.nan,
                         中位數=s.median() if len(s) else np.nan,
                         勝率=(s > 0).mean() * 100 if len(s) else np.nan,
                         最差=s.min() if len(s) else np.nan,
                         期間最大回檔均值=df[f"mdd{h}"].mean()))
    return pd.DataFrame(rows)


# ======================================================================
# scan
# ======================================================================


def parse_args(argv):
    ap = argparse.ArgumentParser()
    d = Params()
    ap.add_argument("--panic-drop", type=float, default=d.panic_drop, help="大黑K單日跌幅門檻(%%)")
    ap.add_argument("--touch-tol", type=float, default=d.touch_tol)
    ap.add_argument("--margin-drop", type=float, default=d.margin_drop, help="融資自年高回落門檻(%%)")
    ap.add_argument("--min-price", type=float, default=d.min_price, help="千金股門檻，0=不限")
    ap.add_argument("--price-top-pct", type=float, default=d.price_top_pct, help=">0 則用全市場股價前N%%當高價股")
    ap.add_argument("--max-dist-hi", type=float, default=d.max_dist_hi)
    ap.add_argument("--max-groups", type=int, default=d.max_groups)
    ap.add_argument("--per-group", type=int, default=d.per_group)
    ap.add_argument("--no-bull-filter", action="store_true", help="不要求個股 20MA>60MA")
    ap.add_argument("--require-trust", action="store_true", help="要求近5日投信買超>0")
    ap.add_argument("--keep-disposal", action="store_true", help="不排除處置股")
    ap.add_argument("--force", action="store_true", help="沒有恐慌訊號也輸出選股預覽")
    ap.add_argument("--update-margin", action="store_true", help="更新融資餘額快取")
    ap.add_argument("--margin-max-new", type=int, default=400)
    ap.add_argument("--holdings", default="", help="例：2330:1000,3017")
    ap.add_argument("--no-breadth", action="store_true", help="不計算跌停家數比例")
    ap.add_argument("--out-dir", default=RESULT_DIR)
    return ap.parse_args(argv)


def prepend_md(path, block):
    header = "# 恐慌抄底掃描紀錄（最新在最上面）\n\n"
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    if old.startswith(header):
        old = old[len(header):]
    open(path, "w", encoding="utf-8").write(header + block + "\n---\n\n" + old)


def scan_main(argv):
    a = parse_args(argv)
    p = Params(panic_drop=a.panic_drop, touch_tol=a.touch_tol, margin_drop=a.margin_drop,
                 min_price=a.min_price, price_top_pct=a.price_top_pct, max_dist_hi=a.max_dist_hi,
                 max_groups=a.max_groups, per_group=a.per_group, need_bull=not a.no_bull_filter,
                 require_trust=a.require_trust, exclude_disposal=not a.keep_disposal)
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1) 大盤 + 融資
    idx = load_index(years=7)
    if a.update_margin:
        update_margin(idx.index, max_new=a.margin_max_new)
    margin = load_margin()
    f = market_features(idx, margin, p)
    t = f.iloc[-1]
    asof = f.index[-1]
    run = int(t["black_run"])

    # 2) 狀態判讀
    notes = []
    if t["grade"]:
        notes.append(f"🔴 **恐慌買點訊號 等級 {t['grade']}**：大盤第 {run} 根大黑K"
                     + ("（最佳進場日）" if run == 2 else "（第三根：續加碼）"))
    elif run == 1 and t["bull"]:
        notes.append("🟡 今日為第 1 根大黑K。**明日若再出大黑K = 第二根**（盤中可開始分批抄），先把候選名單備好。")
    elif run >= 1 and not t["bull"]:
        notes.append("⚪ 有大黑K，但目前不是多頭年（季線/半年線未同時向上），照方法不操作。")
    else:
        notes.append("⚪ 目前沒有恐慌訊號。")
    if t["touch_valid"]:
        notes.append("• 大盤正在摸季線，且上次摸季線後創過新高 → **有效的季線支撐點**。")
    elif t["touch"]:
        notes.append("• 大盤摸到季線，但自上次摸季線後**未創新高** → 方法認為支撐性較差，不要急著接。")
    if not np.isnan(t["margin_dd"]):
        s = f"• 融資餘額較近一年高點 {t['margin_dd']:.1f}%"
        if t["margin_flush30"]:
            s += "（回落達 30%，斷頭很乾淨）"
        elif t["margin_flush"]:
            s += "（回落達 20%，進入斷頭區）"
        else:
            s += "（尚未達斷頭區）"
        notes.append(s)
    else:
        notes.append("• 融資餘額資料不足（請先執行 --update-margin 回補）。")

    # 3) 個股市場資料
    uni = fetch_universe()
    breadth = ""
    if not a.no_breadth and len(uni):
        v = uni["pct"].dropna()
        breadth = f"跌停(≤-9%)家數占比 {(v <= -9).mean() * 100:.1f}%｜下跌家數占比 {(v < 0).mean() * 100:.1f}%（盤後執行才是當日數字）"

    holdings = {}
    for tok in [x for x in a.holdings.split(",") if x.strip()]:
        code, _, cost = tok.strip().partition(":")
        holdings[code] = float(cost) if cost else None

    want_basket = bool(t["grade"]) or a.force
    cand = basket = core = hold_df = pd.DataFrame()
    thr = p.min_price
    trust = None
    if (want_basket or holdings) and len(uni):
        thr0 = p.min_price
        if p.price_top_pct > 0:
            thr0 = float(uni["close"].quantile(1 - p.price_top_pct / 100))
        pool = uni[uni["close"] >= thr0 * 0.9] if want_basket else uni.iloc[0:0]
        codes = set(pool["code"]) | set(holdings) | {"2330"}
        mk = dict(zip(uni["code"], uni["market"]))
        tickers = [ticker_of(c, mk.get(c, "TWSE")) for c in codes]
        close_w = download_close(tickers, years=2)
        close_w.columns = [c.split(".")[0] for c in close_w.columns]
        try:   # 投信：近 11 個交易日
            trust = trust_matrix(list(f.index[-11:]))
        except Exception as e:
            print("[trust] 抓取失敗", e)
        if want_basket and len(close_w):
            ref_date = f.index[len(f) - 1 - run] if run >= 1 else f.index[-6]
            m = stock_metrics(close_w, f["close"], ref_date)
            trust5 = trust.tail(5).sum(min_count=3) if trust is not None and len(trust) else pd.Series(dtype=float)
            cand, basket, thr = pick_basket(m, uni, trust5, fetch_disposal(asof.date()),
                                              fetch_industry(), load_groups(), p)
            notes.append(f"• 選股基準日（恐慌前一日收盤）：{ref_date.date()}；高價股門檻：{thr:.0f} 元")
            if "2330" in m.index:
                core = m.loc[["2330"]]
        if holdings and len(close_w):
            hold_df = check_holdings(holdings, close_w, f, trust)

    # 4) 輸出
    now = now_tw()
    blk = [f"## {now:%Y-%m-%d %H:%M}（台灣時間）｜資料日 {asof.date()}\n"]
    blk.append(f"**大盤** 收 {t['close']:.0f}（{t['ret']:+.2f}%）｜距240日高 {t['dd_hi']:.1f}%｜"
               f"季線 {t['ma60']:.0f}（距離 {(t['close'] / t['ma60'] - 1) * 100:+.1f}%）｜"
               f"月線 {t['ma20']:.0f}｜連續大黑K {run} 根｜多頭年 {'是' if t['bull'] else '否'}"
               + (f"｜融資餘額 {t['margin'] / 1e8:.0f} 億" if not np.isnan(t["margin"]) else "") + "\n")
    if breadth:
        blk.append(breadth + "\n")
    blk.append("\n".join(notes) + "\n")
    show = ["name", "close", "ret_today", "rs", "ret_win", "dist_hi", "trust5", "group"]
    ren = {"name": "名稱", "close": "收盤", "ret_today": "今日%", "rs": "相對大盤(pp)", "ret_win": "區間漲跌%",
           "dist_hi": "距240高%", "trust5": "投信5日(張)", "group": "族群"}
    if len(basket):
        blk.append("\n### 建議籃子（一族群一檔，最抗跌優先；另加台積電當核心）\n")
        blk.append(md_table(basket[show].rename(columns=ren).reset_index().rename(columns={"index": "代號"})))
    if len(cand):
        blk.append("\n### 全部合格名單（依相對大盤強度排序，前30）\n")
        blk.append(md_table(cand[show].head(30).rename(columns=ren).reset_index().rename(columns={"index": "代號"})))
    elif want_basket:
        blk.append("\n> 沒有任何股票同時符合條件 —— 方法認為這種時候『標的本來就很少』，寧缺勿濫。\n")
    if len(core):
        c0 = core.iloc[0]
        blk.append(f"\n台積電(2330) 核心部位參考：收 {c0['close']:.0f}｜相對大盤 {c0['rs']:+.1f}pp｜距240高 {c0['dist_hi']:.1f}%｜"
                   f"{'站上' if c0['above_q'] else '跌破'}季線\n")
    if len(hold_df):
        blk.append("\n### 持股健檢（汰弱留強 / 投信高檔大賣）\n")
        blk.append(md_table(hold_df))
    prepend_md(os.path.join(a.out_dir, "scan_log.md"), "\n".join(blk))

    # CSV
    sig = pd.DataFrame([dict(run_time=now.strftime("%Y-%m-%d %H:%M"), asof=asof.date(), close=t["close"],
                             ret=t["ret"], black_run=run, bull=bool(t["bull"]), touch_valid=bool(t["touch_valid"]),
                             margin_dd=t["margin_dd"], grade=t["grade"])])
    sp = os.path.join(a.out_dir, "signal_log.csv")
    sig.to_csv(sp, mode="a", header=not os.path.exists(sp), index=False, encoding="utf-8-sig")
    if len(basket):
        out = basket.reset_index().rename(columns={"index": "code"})
        out.insert(0, "asof", asof.date())
        out.to_csv(os.path.join(a.out_dir, "picks_latest.csv"), index=False, encoding="utf-8-sig")
        hp = os.path.join(a.out_dir, "picks_history.csv")
        out.to_csv(hp, mode="a", header=not os.path.exists(hp), index=False, encoding="utf-8-sig")
    print("\n".join(blk))




# ======================================================================
# backtest
# ======================================================================

H = (5, 10, 30)


def stock_event_study(events, mkt_close, p, hp_pct, univ_min_price, years, label):
    """事件日當天：全市場股價前 hp_pct% 的股票中，站上季線且近5日強於大盤者，等權持有 h 日。"""
    cache = os.path.join(DATA_DIR, "prices_cache.pkl")
    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 86400:
        W = pickle.load(open(cache, "rb"))
    else:
        uni = fetch_universe()
        uni = uni[uni["close"] >= univ_min_price]
        tickers = [ticker_of(c, m) for c, m in zip(uni["code"], uni["market"])]
        print(f"[stocks] 下載 {len(tickers)} 檔 {years} 年歷史價 ...")
        W = download_close(tickers, years=years)
        W.columns = [c.split(".")[0] for c in W.columns]
        pickle.dump(W, open(cache, "wb"))
    W = W.reindex(mkt_close.index).ffill(limit=5)
    ma60 = W.rolling(60).mean()
    rows = []
    for d in events:
        if d not in W.index:
            continue
        i = W.index.get_loc(d)
        if i < 65:
            continue
        px = W.iloc[i].dropna()
        if len(px) < 50:
            continue
        thr = px.quantile(1 - hp_pct / 100)
        ret5 = W.iloc[i] / W.iloc[i - 5] - 1
        mret5 = mkt_close.iloc[i] / mkt_close.iloc[i - 5] - 1
        ok = (px >= thr) & (px > ma60.iloc[i].reindex(px.index)) & (ret5.reindex(px.index) > mret5)
        picks = px[ok].index
        row = {"date": d.date(), "n_picks": len(picks)}
        for h in H:
            if i + h < len(W) and len(picks):
                row[f"r{h}"] = (W.iloc[i + h][picks] / W.iloc[i][picks] - 1).mean() * 100
                row[f"mdd{h}"] = (W.iloc[i + 1:i + h + 1][picks].min() / W.iloc[i][picks] - 1).mean() * 100
            else:
                row[f"r{h}"] = row[f"mdd{h}"] = np.nan
            row[f"mkt{h}"] = (mkt_close.iloc[i + h] / mkt_close.iloc[i] - 1) * 100 if i + h < len(W) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def backtest_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks", action="store_true")
    ap.add_argument("--hp-pct", type=float, default=10.0, help="高價股 = 事件日全市場股價前N%%")
    ap.add_argument("--univ-min-price", type=float, default=100.0, help="個股研究的股票池：現價>=此值（減少下載量）")
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--panic-drop", type=float, default=2.0)
    ap.add_argument("--touch-tol", type=float, default=1.5)
    ap.add_argument("--update-margin", action="store_true")
    ap.add_argument("--margin-max-new", type=int, default=400)
    ap.add_argument("--no-regime", action="store_true", help="事件不要求多頭年")
    ap.add_argument("--out-dir", default=RESULT_DIR)
    a = ap.parse_args(argv)
    p = Params(panic_drop=a.panic_drop, touch_tol=a.touch_tol)
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)

    idx = load_index(years=a.years + 1)
    if a.update_margin:
        update_margin(idx.index, max_new=a.margin_max_new)
    margin = load_margin()
    f = market_features(idx, margin, p)
    c = f["close"]
    reg = f["bull"] if not a.no_regime else pd.Series(True, index=f.index)

    events = {
        "A 創高後回檔季線（有效摸線首日）": first_days(f["touch_valid_start"] & reg, 20),
        "A' 摸季線但期間沒創高（對照組）": first_days(f["touch"] & ~f["touch"].shift(1, fill_value=False) & ~f["touch_valid"] & reg, 20),
        "B1 融資自年高回落≥20%（首日）": first_days(f["margin_flush"] & ~f["margin_flush"].shift(1, fill_value=False) & reg, 20),
        "B2 融資自年高回落≥30%（首日）": first_days(f["margin_flush30"] & ~f["margin_flush30"].shift(1, fill_value=False) & reg, 20),
        "C2 恐慌第二根大黑K": first_days(f["panic2"] & reg, 3),
        "C3 恐慌第三根大黑K": first_days(f["panic3"] & reg, 3),
        "D 第二根大黑K ∩ 融資已回落≥20%": first_days(f["panic2"] & f["margin_flush"] & reg, 3),
    }
    md = [f"# 事件研究結果（{c.index[0].date()} ~ {c.index[-1].date()}）\n",
          f"大黑K定義：單日跌幅 ≥ {p.panic_drop}%；摸季線容許誤差 {p.touch_tol}%；"
          f"{'未' if a.no_regime else '已'}限制多頭年。報酬以事件日收盤買進計算（大盤指數，未含成本）。\n"]
    if len(margin) == 0:
        md.append("> ⚠️ 尚無融資餘額資料，B / D 類事件會是空的。請先 `python backtest.py --update-margin --margin-max-new 1500`。\n")
    for name, dates in events.items():
        md.append(f"\n## {name}｜事件 {len(dates)} 次\n")
        if not dates:
            md.append("_（無事件）_\n"); continue
        tb = forward_table(c, dates, H)
        md.append(md_table(summarize(tb, H)))
        md.append("\n<details><summary>逐次明細</summary>\n\n" + md_table(tb) + "\n</details>\n")
        tb.insert(0, "event", name)
        tb.to_csv(os.path.join(a.out_dir, f"events_{name.split()[0].replace(chr(39), 'p')}.csv"), index=False, encoding="utf-8-sig")
        if a.stocks:
            st = stock_event_study(dates, c, p, a.hp_pct, a.univ_min_price, a.years + 1, name)
            if len(st):
                s = summarize(st, H)
                s["同期大盤平均"] = [st[f"mkt{h}"].mean() for h in H][:len(s)]
                md.append(f"\n**個股層級**（事件日股價前 {a.hp_pct:.0f}% ∩ 站上季線 ∩ 近5日強於大盤，等權；平均每次 {st['n_picks'].mean():.1f} 檔）\n\n")
                md.append(md_table(s))
    md.append("\n---\n注意：個股池以『目前仍在市場上的股票』為基礎，有存活者偏誤；事件數不多，樣本小，請當作參考而非保證。\n")
    path = os.path.join(a.out_dir, "backtest_report.md")
    open(path, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md)[:6000])
    print(f"\n完整報告：{path}")




def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("scan", "backtest"):
        print(__doc__); sys.exit(1)
    (scan_main if sys.argv[1] == "scan" else backtest_main)(sys.argv[2:])


if __name__ == "__main__":
    main()
