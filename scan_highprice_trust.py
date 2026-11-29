#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千元股 + 投信買盤增加 強勢股篩選（適合在 GitHub Actions 執行）

【條件說明】
1. 股價條件：最新收盤價 >= MIN_PRICE（預設 1000 元；設 0 = 不過濾）
2. 投信買盤增加（用百分比，方便套用在所有股票）：
     投信買盤增加% = 近 TRUST_DAYS 個交易日「投信買賣超股數合計」 ÷ 同期「總成交股數」 × 100
   要求 >= MIN_TRUST_PCT（預設 2.0 %；設 0 = 不過濾）
   例：近 5 日成交 10,000 張，投信淨買 200 張 → 2.0 %
3. 排序：距離 HIGH_DAYS(240) 日高點的跌幅 由小到大（跌幅最少的排最前面）
     跌幅% = (240日最高價 - 最新收盤價) / 240日最高價 × 100

【輸出】
- results_YYYYMMDD.csv  ：每次執行各存一個檔（依日期命名）
- results.md            ：每次執行「附加」在檔案最後面，不會覆蓋之前的內容

【參數】可直接改下面的預設值，或用環境變數覆蓋（GitHub Actions 的 inputs 用）
"""
import os
import re
import sys
import time
from datetime import datetime

import pandas as pd
import requests
import yfinance as yf

# ===================== 可調參數 =====================
MIN_PRICE = float(os.getenv("MIN_PRICE", 1000))        # 股價下限；0 = by pass
MIN_TRUST_PCT = float(os.getenv("MIN_TRUST_PCT", 2.0))  # 投信買超佔成交量 %；0 = by pass
TRUST_DAYS = int(os.getenv("TRUST_DAYS", 5))            # 投信統計天數
HIGH_DAYS = int(os.getenv("HIGH_DAYS", 240))            # 高點回看天數
OUT_DIR = os.getenv("OUT_DIR", ".")
MD_FILE = os.path.join(OUT_DIR, "results.md")
SLEEP = 3.0                                             # 對證交所/櫃買的請求間隔（秒），避免被擋
# ====================================================

HEADERS = {"User-Agent": "Mozilla/5.0"}


def get_json(url, params=None, retry=3):
    for i in range(retry):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"  請求失敗({i+1}/{retry}) {url}: {e}", file=sys.stderr)
            time.sleep(SLEEP * (i + 1))
    return None


def to_num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except Exception:
        return None


# ---------- 1. 取得全部上市/上櫃股票與最新收盤價（用來先篩股價）----------
def load_universe():
    rows = []
    # 上市
    j = get_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL")
    for d in j or []:
        code = str(d.get("Code", "")).strip()
        px = to_num(d.get("ClosingPrice"))
        if re.fullmatch(r"\d{4}", code) and px:
            rows.append((code, d.get("Name", ""), "TWSE", px))
    # 上櫃
    j = get_json("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes")
    for d in j or []:
        code = str(d.get("SecuritiesCompanyCode", "")).strip()
        px = to_num(d.get("Close"))
        if re.fullmatch(r"\d{4}", code) and px:
            rows.append((code, d.get("CompanyName", ""), "TPEX", px))
    df = pd.DataFrame(rows, columns=["code", "name", "market", "last_price"])
    print(f"全市場共 {len(df)} 檔")
    return df


# ---------- 2. 投信買賣超（逐日抓全市場，快取）----------
_trust_cache = {}


def trust_twse(date):
    """上市：三大法人買賣超日報 T86，回傳 {code: 投信買賣超股數}"""
    j = get_json("https://www.twse.com.tw/rwd/zh/fund/T86",
                 {"date": date.strftime("%Y%m%d"), "selectType": "ALL", "response": "json"})
    out = {}
    if not j or j.get("stat") != "OK":
        return out
    fields = j["fields"]
    ci = fields.index("證券代號")
    ti = next(i for i, f in enumerate(fields) if "投信買賣超" in f)
    for r in j["data"]:
        v = to_num(r[ti])
        if v is not None:
            out[r[ci].strip()] = v
    return out


def trust_tpex(date):
    """上櫃：三大法人買賣超日報，回傳 {code: 投信買賣超股數}"""
    j = get_json("https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade",
                 {"type": "Daily", "sect": "AL", "date": date.strftime("%Y/%m/%d"),
                  "id": "", "response": "json"})
    out = {}
    try:
        t = j["tables"][0]
        fields = t["fields"]
        ci = next(i for i, f in enumerate(fields) if "代號" in f)
        # 欄位名稱有「投信」且含「買賣超」的那一欄
        ti = next(i for i, f in enumerate(fields) if "投信" in f and "買賣超" in f)
        for r in t["data"]:
            v = to_num(r[ti])
            if v is not None:
                out[str(r[ci]).strip()] = v
    except Exception as e:
        print(f"  櫃買 {date.date()} 解析失敗: {e}", file=sys.stderr)
    return out


def get_trust(date, market):
    key = (date, market)
    if key not in _trust_cache:
        _trust_cache[key] = trust_twse(date) if market == "TWSE" else trust_tpex(date)
        time.sleep(SLEEP)
    return _trust_cache[key]


# ---------- 3. 主流程 ----------
def main():
    today = datetime.now()
    uni = load_universe()

    # 先用股價篩（大幅減少後面要抓的檔數）
    if MIN_PRICE > 0:
        uni = uni[uni["last_price"] >= MIN_PRICE]
    print(f"股價 >= {MIN_PRICE} 的有 {len(uni)} 檔")
    if uni.empty:
        print("沒有符合股價條件的股票")
        return

    # 抓歷史價量（yfinance）
    tickers = [f"{c}.TW" if m == "TWSE" else f"{c}.TWO"
               for c, m in zip(uni["code"], uni["market"])]
    raw = yf.download(tickers, period="2y", auto_adjust=False,
                      group_by="ticker", progress=False, threads=True)

    cand = []
    for (code, name, market, _), tk in zip(uni.itertuples(index=False), tickers):
        try:
            h = raw[tk].dropna(subset=["Close"]) if len(tickers) > 1 else raw.dropna(subset=["Close"])
        except KeyError:
            continue
        if len(h) < 30:
            continue
        w = h.tail(HIGH_DAYS)
        close = float(h["Close"].iloc[-1])
        if MIN_PRICE > 0 and close < MIN_PRICE:
            continue
        high = float(w["High"].max())
        dd = (high - close) / high * 100
        cand.append(dict(code=code, name=name, market=market, tk=tk, close=close,
                         high240=high, drawdown_pct=dd, hist=h))

    # 投信買盤增加 %
    need_trust = MIN_TRUST_PCT > 0
    if need_trust and cand:
        # 用候選股中最完整的一檔當交易日曆，取最近 TRUST_DAYS 個交易日
        ref = max(cand, key=lambda c: len(c["hist"]))["hist"]
        dates = list(ref.index[-TRUST_DAYS:])
        print("投信統計日期:", [d.strftime("%m/%d") for d in dates])
        mkts = {c["market"] for c in cand}
        for d in dates:
            for m in mkts:
                get_trust(d, m)

    results = []
    for c in cand:
        h = c["hist"]
        dates = list(h.index[-TRUST_DAYS:])
        vol = float(h["Volume"].tail(TRUST_DAYS).sum())
        if need_trust:
            net = sum(get_trust(d, c["market"]).get(c["code"], 0) for d in dates)
            pct = net / vol * 100 if vol > 0 else 0
        else:
            net, pct = None, None
        if need_trust and pct < MIN_TRUST_PCT:
            continue
        results.append({
            "代號": c["code"], "名稱": c["name"], "市場": "上市" if c["market"] == "TWSE" else "上櫃",
            "收盤價": round(c["close"], 2),
            f"{HIGH_DAYS}日高點": round(c["high240"], 2),
            f"距{HIGH_DAYS}日高點跌幅%": round(c["drawdown_pct"], 2),
            f"投信{TRUST_DAYS}日買超(張)": None if net is None else round(net / 1000, 1),
            f"投信買超佔成交量%": None if pct is None else round(pct, 2),
        })

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(f"距{HIGH_DAYS}日高點跌幅%", ascending=True).reset_index(drop=True)

    # ---------- 輸出 ----------
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = today.strftime("%Y%m%d")
    csv_path = os.path.join(OUT_DIR, f"results_{stamp}.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # md：附加寫入，不覆蓋
    with open(MD_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n## {today.strftime('%Y-%m-%d %H:%M')} 執行結果\n\n")
        f.write(f"- 條件：股價 >= {MIN_PRICE:g}、投信近 {TRUST_DAYS} 日買超佔成交量 >= {MIN_TRUST_PCT:g}%、"
                f"依距 {HIGH_DAYS} 日高點跌幅由小到大排序\n")
        f.write(f"- 共 {len(df)} 檔\n\n")
        if df.empty:
            f.write("（無符合條件的股票）\n")
        else:
            f.write(df.to_markdown(index=False) + "\n")
        f.write("\n---\n")

    print(df.to_string() if not df.empty else "無符合條件的股票")
    print(f"已輸出 {csv_path}，並附加到 {MD_FILE}")


if __name__ == "__main__":
    main()
