# -*- coding: utf-8 -*-
"""
panic_buy.py — 每日「大盤現在適不適合進場？」判斷（整理自 YuJie 的方法）

  python panic_buy.py [--capital 1000000] [--force] [--update-margin]

每次執行會在 results/daily_report.md「最上面」新增一段（舊紀錄保留），內容：
  1. 大盤現在適不適合進場（不適合 / 預警 / 適合）
  2. 適合的話：掃出符合條件的股票，並給每檔 買進價格下限、上限、停損價、部位比例與金額
  3. 出場與汰弱留強的提醒

規則來源（對話裡高手說的）：
  * 只在多頭年做；恐慌連續大黑K，第二根最好買，第三根續加碼
  * 大盤「創高後」回檔季線才有支撐；融資餘額從年高點殺 20~30% = 斷頭潮
  * 抄「比大盤抗跌的右上角千金股」，3~5 個族群 + 台積電，網子灑開
  * 停損：虧損不超過 10%；大盤破月線/季線時，只留還站在該均線上的股票
標示【預設】的數字（買進區間、停損、部位大小）是我依對話精神訂的預設值，對話裡高手沒給精確數字，可在下方「參數」區自行調整。
"""
import os, re, time, argparse, datetime as dt
import numpy as np
import pandas as pd
import requests

# ───────────────────────── 參數（可自行調整） ─────────────────────────
PANIC_DROP = 2.0        # 【預設】大盤單日跌幅 >= 2% 算「大黑K」（高手只說「要很大根」）
TOUCH_TOL = 1.5         # 大盤盤中最低價在季線上方 1.5% 內算「摸到季線」
MARGIN_DROP = 20.0      # 融資餘額較近一年高點回落 >= 20% 算斷頭潮
MIN_PRICE = 1000.0      # 千金股門檻（元）
MAX_DIST_HI = 15.0      # 個股離 240 日高點不超過 15%（右上角）
MAX_GROUPS = 5          # 最多挑幾個族群（一族群一檔）
SINGLE_CAP = 0.20       # 單檔不超過總資金 20%
BUY_LOW_PCT = 3.0       # 【預設】買進下限 = 參考收盤價 −3%（但不低於個股季線）
STOP_PCT = 10.0         # 停損：虧損 10%（高手底線）與跌破季線，取較近者
# 部位：基礎 50%，融資已殺 20% 再 +25%，大盤在「創高後」的有效季線 再 +25%（【預設】）
BASE_POS, MARGIN_BONUS, TOUCH_BONUS = 0.50, 0.25, 0.25

DATA_DIR, RESULT_DIR = "data", "results"
TW = dt.timezone(dt.timedelta(hours=8))
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}
MARGIN_CSV = os.path.join(DATA_DIR, "margin_balance.csv")

# 題材族群（可自行增減；沒列到的股票用證交所產業別當族群）
GROUPS = {
    "散熱": ["3017", "3324", "6230"],
    "光學鏡頭": ["3008", "3406"],
    "ABF載板": ["3037", "8046", "3189"],
    "AI伺服器": ["6669", "2345"],
    "被動元件": ["2327", "2492", "6173"],
}
INDUSTRY_NAME = {
    "01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織", "05": "電機機械",
    "06": "電器電纜", "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠",
    "12": "汽車", "14": "建材營造", "15": "航運", "16": "觀光餐旅", "17": "金融保險",
    "18": "貿易百貨", "20": "其他", "21": "化學", "22": "生技醫療", "23": "油電燃氣",
    "24": "半導體", "25": "電腦及週邊", "26": "光電", "27": "通信網路",
    "28": "電子零組件", "29": "電子通路", "30": "資訊服務", "31": "其他電子",
    "35": "文化創意", "36": "運動休閒", "37": "居家生活",
}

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


def load_index(years: int = 7) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download("^TWII", period=f"{years}y", interval="1d",
                     auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[["Open", "High", "Low", "Close"]]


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

# ───────────────────────── 大盤判斷 ─────────────────────────
def market_features(idx, margin):
    c = idx["Close"]
    f = pd.DataFrame(index=idx.index)
    f["close"], f["low"], f["ret"] = c, idx["Low"], c.pct_change() * 100
    for n in (20, 60, 120):
        f[f"ma{n}"] = c.rolling(n).mean()
    hi = c.rolling(240, min_periods=120).max()
    f["dd_hi"] = (c / hi - 1) * 100
    newhigh = ((c >= hi) & hi.notna()).to_numpy()
    # 多頭年：季線、半年線都比 20 天前高（空頭年不做）
    f["bull"] = (f["ma60"] > f["ma60"].shift(20)) & (f["ma120"] > f["ma120"].shift(20))
    # 摸季線；兩次摸線之間必須創過新高才算有效支撐
    touch = (f["low"] <= f["ma60"] * (1 + TOUCH_TOL / 100)).fillna(False).to_numpy()
    valid, seen_high, cur = np.zeros(len(f), bool), False, False
    for i in range(len(f)):
        if newhigh[i]:
            seen_high = True
        if touch[i]:
            if i == 0 or not touch[i - 1]:
                cur, seen_high = seen_high, False
            valid[i] = cur
        else:
            cur = False
    f["touch"], f["touch_valid"] = touch, valid
    # 連續大黑K根數
    bb = (f["ret"] <= -PANIC_DROP).fillna(False)
    f["black_run"] = bb.astype(int).groupby((~bb).cumsum()).cumsum()
    # 融資餘額較近一年高點
    if len(margin):
        m = margin.reindex(f.index.union(margin.index)).ffill().reindex(f.index)
        f["margin"] = m
        f["margin_dd"] = (m / m.rolling(250, min_periods=60).max() - 1) * 100
    else:
        f["margin"], f["margin_dd"] = np.nan, np.nan
    return f


def judge(t):
    """回傳 (狀態, 說明, 目標部位比例 0~1, 本日該買目標部位的幾分之幾)。"""
    run, bull = int(t["black_run"]), bool(t["bull"])
    flush = (not np.isnan(t["margin_dd"])) and t["margin_dd"] <= -MARGIN_DROP
    pos = min(1.0, BASE_POS + MARGIN_BONUS * flush + TOUCH_BONUS * bool(t["touch_valid"]))
    if not bull:
        return "🔴 不適合進場", "目前不是多頭年（季線或半年線未同時向上），這套方法不操作。", 0, 0
    if run == 2:
        return "🟢 適合進場（第二根大黑K：最佳買點）", "先買目標部位的 2/3，保留第三根續跌時再加碼。", pos, 2 / 3
    if run == 3:
        return "🟢 適合進場（第三根大黑K：續加碼）", "補足目標部位（若第二根沒買，這次一次買到全額；第二根買過的補剩下 1/3）。", pos, 1.0
    if run == 1:
        return "🟡 預警，先不進場", "今天是第 1 根大黑K。若『明天又是大黑K』= 第二根，才是買點；今天先把下面的候選名單備好。", 0, 0
    if run >= 4:
        return "🔴 不適合進場", f"已連續 {run} 根大黑K，最佳買點（第二、三根）已過，不追。", 0, 0
    return "🔴 不適合進場", "沒有恐慌殺盤。這套方法等的是『恐慌第二天』，平常以觀察和小額短打為主。", 0, 0


# ───────────────────────── 選股與價位 ─────────────────────────
def build_plan(close_w, f, uni, industry, disposal, run, capital, pos_total, buy_frac):
    c = close_w.ffill()
    ref_date = f.index[len(f) - 1 - max(run, 1)] if run >= 1 else f.index[-6]
    last, ref_c = c.iloc[-1], c.loc[:ref_date].iloc[-1]
    ma20, ma60 = c.rolling(20).mean().iloc[-1], c.rolling(60).mean().iloc[-1]
    hi = c.rolling(240, min_periods=100).max().iloc[-1]
    mk_ret = (f["close"].iloc[-1] / f["close"].loc[:ref_date].iloc[-1] - 1) * 100
    d = pd.DataFrame({"close": last, "ma60": ma60, "ma20": ma20,
                      "ret": (last / ref_c - 1) * 100, "dist_hi": (last / hi - 1) * 100})
    d["rs"] = d["ret"] - mk_ret
    d = d.join(uni.set_index("code")[["name"]], how="left")
    ok = ((d["close"] >= MIN_PRICE) & (d["close"] > d["ma60"]) & (d["ma20"] > d["ma60"]) &
          (d["rs"] > 0) & (d["dist_hi"] >= -MAX_DIST_HI) & ~d.index.isin(disposal))
    cand = d[ok].copy()
    gmap = {code: g for g, codes in GROUPS.items() for code in codes}
    cand["group"] = [gmap.get(x) or industry.get(x, "其他") for x in cand.index]
    cand = cand.sort_values("rs", ascending=False)
    picks = cand.groupby("group", sort=False).head(1).head(MAX_GROUPS)
    picks = picks.drop(index="2330", errors="ignore")
    if "2330" in d.index:   # 台積電：核心部位，不受千金股門檻限制，但仍要站上季線才買
        core = d.loc[["2330"]].copy()
        core["group"] = "核心(台積電)"
        picks = pd.concat([core, picks])
    n = len(picks)
    if n == 0:
        return picks, cand
    w = min(SINGLE_CAP, pos_total / n)               # 每檔占總資金比例
    rows = []
    for code, r in picks.iterrows():
        upper = r["close"]                           # 買進上限：不追高，最多買到參考收盤價
        lower = max(r["close"] * (1 - BUY_LOW_PCT / 100), r["ma60"])   # 下限：−3% 或季線，取較高
        lower = min(lower, upper)
        stop = min(max(upper * (1 - STOP_PCT / 100), r["ma60"] * 0.98), lower * 0.99)
        amt = capital * w * buy_frac
        shares = int(amt // upper)
        rows.append(dict(代號=code, 名稱=r["name"], 族群=r["group"], 收盤=r["close"],
                         買進下限=lower, 買進上限=upper, 停損價=stop,
                         停損幅度=(stop / upper - 1) * 100, 部位占總資金=w * 100,
                         本次買進金額=amt, 約可買股數=shares, 相對大盤=r["rs"], 距240高=r["dist_hi"]))
    return pd.DataFrame(rows), cand


# ───────────────────────── 主程式 ─────────────────────────
def prepend_md(path, block):
    head = "# 每日大盤進場判斷（最新在最上面）\n\n"
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    old = old[len(head):] if old.startswith(head) else old
    open(path, "w", encoding="utf-8").write(head + block + "\n---\n\n" + old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capital", type=float, default=1_000_000, help="可投入總資金（元），用來換算買進金額")
    ap.add_argument("--force", action="store_true", help="不適合進場時，也列出候選名單預覽")
    ap.add_argument("--update-margin", action="store_true", help="更新融資餘額歷史")
    ap.add_argument("--margin-max-new", type=int, default=400, help="本次最多回補幾天融資餘額")
    a = ap.parse_args()
    os.makedirs(RESULT_DIR, exist_ok=True); os.makedirs(DATA_DIR, exist_ok=True)

    idx = load_index(7)
    if a.update_margin:
        update_margin(idx.index, a.margin_max_new)
    f = market_features(idx, load_margin())
    t, asof, run = f.iloc[-1], f.index[-1], int(f["black_run"].iloc[-1])
    status, why, pos_total, buy_frac = judge(t)

    now = now_tw()
    md = [f"## {now:%Y-%m-%d %H:%M}｜資料日 {asof.date()}\n",
          f"# {status}\n", why + "\n",
          "| 大盤項目 | 數值 |\n|---|---|",
          f"| 收盤 / 當日漲跌 | {t['close']:.0f} / {t['ret']:+.2f}% |",
          f"| 連續大黑K（單日跌≥{PANIC_DROP:g}%） | {run} 根 |",
          f"| 多頭年（季線、半年線向上） | {'是' if t['bull'] else '否'} |",
          f"| 月線 / 季線 | {t['ma20']:.0f} / {t['ma60']:.0f}（離季線 {(t['close'] / t['ma60'] - 1) * 100:+.1f}%） |",
          f"| 距 240 日高點 | {t['dd_hi']:.1f}% |",
          f"| 摸季線且上次摸線後創過高（有效支撐） | {'是' if t['touch_valid'] else ('摸到但期間沒創高，支撐較弱' if t['touch'] else '否')} |",
          "| 融資餘額較近一年高點 | " + (f"{t['margin_dd']:.1f}%（{'已達斷頭區' if t['margin_dd'] <= -MARGIN_DROP else '尚未斷頭'}）" if not np.isnan(t['margin_dd']) else "無資料（請先 --update-margin）") + " |",
          ""]
    if pos_total:
        md.append(f"**本次目標總部位：總資金的 {pos_total * 100:.0f}%**（基礎 50%，融資已殺 +25%，創高後回檔有效季線 +25%）；"
                  f"**今天先買其中的 {buy_frac * 100:.0f}%**。單檔上限 {SINGLE_CAP * 100:.0f}%。\n")

    if pos_total or a.force:
        uni = fetch_universe()
        if len(uni):
            hi_pool = uni[uni["close"] >= MIN_PRICE * 0.9]
            codes = set(hi_pool["code"]) | {"2330"}
            mk = dict(zip(uni["code"], uni["market"]))
            cw = download_close([ticker_of(x, mk.get(x, "TWSE")) for x in codes], years=2)
            cw.columns = [x.split(".")[0] for x in cw.columns]
            plan, cand = build_plan(cw, f, uni, fetch_industry(), fetch_disposal(asof.date()), run,
                                    a.capital, pos_total or 0.5, buy_frac or 1.0)
            if not pos_total:
                md.append("> ⚠️ 目前不適合進場，以下只是預覽，不是買進建議。\n")
            if len(plan):
                md.append(f"### 候選名單（總資金 {a.capital:,.0f} 元；一族群一檔，最抗跌優先）\n")
                md.append(md_table(plan.round(1)))
                md.append("**怎麼看**：買進價請掛在『下限～上限』之間，高於上限不追；跌到停損價就出，不凹單。"
                          "千金股一張動輒上百萬，買不起整張可買零股，或改用股票期貨/小型股期。\n")
            else:
                md.append("> 沒有任何股票同時符合條件——標的少是正常的，寧缺勿濫。\n")

    md.append("### 持有後的處理\n"
              "- 停損：虧損 10% 或跌破個股季線先到者，直接出，不攤平。\n"
              "- 汰弱留強：大盤漲、個股不漲就換；大盤跌破月線 → 只留還在月線上的；大盤跌破季線 → 只留還在季線上的（但台積電可留）。\n"
              "- 反彈後若個股弱於大盤、或在高檔被投信大賣，視為獲利了結訊號。\n"
              "- 這套方法一年只出現 1～2 次機會，沒訊號時不用硬做。")
    prepend_md(os.path.join(RESULT_DIR, "daily_report.md"), "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
