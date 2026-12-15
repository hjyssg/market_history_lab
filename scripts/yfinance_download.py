import os  # 导入用于处理路径的库
import json
import time

import pandas as pd
import yfinance as yf
# os.environ['HTTP_PROXY'] = 'socks5://127.0.0.1:10808'
# os.environ['HTTPS_PROXY'] = 'socks5://127.0.0.1:10808'


current_script_path = os.path.dirname(__file__)
directory = os.path.join(current_script_path, "../data")

# yfinance 重试次数与间隔（Yahoo 经常对同 IP 限流）
DOWNLOAD_RETRY = 2
RETRY_WAIT_SECONDS = 8

# 备用数据源：东方财富美股日线接口
# secid 规则：100.* = 指数，105.* = 纳斯达克，106.* = 纽约证交所，107.* = NYSE Arca
# 这里只是"首选"，取不到会自动换另一个
EASTMONEY_SECID = {
    "QQQ": "105.QQQ",      # 纳斯达克
    "BRK-B": "106.BRK_B",  # 纽交所（伯克希尔 B 类股，注意下划线写法）
    "SPY": "107.SPY",      # NYSE Arca
    "^NDX": "100.NDX",     # 纳斯达克100 指数
}

# 第三备用源（也用于补齐更早的历史）：Sina 美股日线
# 个股代码用点号写法（BRK-B -> BRK.B）；指数在 Sina 用带前导点的专用代码
SINA_US_SYMBOLS = {
    "^NDX": ".NDX",   # 纳斯达克100
    "^SPX": ".INX",   # 标普500
    "^DJI": ".DJI",   # 道琼斯
    "^IXIC": ".IXIC", # 纳斯达克综合
}
# 已知拆股事件：Sina/东财的"不复权"价格不会自动换算，需要手工调整
SINA_SPLITS = {
    "BRK-B": [(pd.Timestamp("2010-01-21"), 50.0)],  # 伯克希尔 B 类股 1:50 拆分
}
# 合并后若历史起点晚于这个日期，就尝试用 Sina 补更早的数据
SINA_EXTEND_BEFORE = pd.Timestamp("2010-01-01")

# 这些标的已有更权威的 Yahoo 历史，新下载的数据只用来"续上尾巴"，
# 不覆盖重叠区间（不同数据源的复权口径/指数口径可能有细微差异）
APPEND_ONLY_TICKERS = {"QQQ", "SPY", "^NDX", "^SPX"}

PRICE_COLUMNS = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]


# 将数据保存为CSV文件的函数
def save_to_csv(data, filename):
    os.makedirs(directory, exist_ok=True)
    full_path = os.path.join(directory, filename)
    data.to_csv(full_path)
    print("数据已保存到", full_path, f"(共 {len(data)} 行)")


def _http_get_json(url):
    """优先用 curl_cffi（yfinance 自带依赖，可绕过部分反爬），失败再退回 requests"""
    try:
        from curl_cffi import requests as cffi_requests
        return cffi_requests.get(url, impersonate="chrome", timeout=30).json()
    except Exception:
        import requests
        return requests.get(url, timeout=30).json()


def _http_get_text(url):
    try:
        from curl_cffi import requests as cffi_requests
        return cffi_requests.get(url, impersonate="chrome", timeout=60).text
    except Exception:
        import requests
        return requests.get(url, timeout=60).text



def _flatten_price_columns(df):
    """把 MultiIndex(Price, Ticker) 列压平成单层列名，返回副本"""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _read_existing_csv(filename):
    """读取 data/ 下已有 CSV（yfinance 风格的 Price/Ticker 双层表头），失败返回 None"""
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, header=[0, 1], index_col=0)
    except Exception:
        return None
    if not isinstance(df.columns, pd.MultiIndex):
        return None
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()].sort_index()
    return _flatten_price_columns(df)


def merge_price_history(new_data, filename):
    """
    把新下载的数据与已有 CSV 合并，避免"新数据起点较晚"时把更早的历史覆盖丢失。
    规则：重叠区间以新数据为准；更早的历史保留，且把老数据的 Adj Close 按重叠首日的比例
    缩放到新数据的复权基准（不同数据源的前复权基准日不同，必须对齐）。
    """
    new_df = _flatten_price_columns(new_data)
    new_df.index = pd.to_datetime(new_df.index)
    new_df = new_df.sort_index()

    old_df = _read_existing_csv(filename)
    if old_df is None or old_df.empty or old_df.index.min() >= new_df.index.min():
        return new_df

    older = old_df.loc[old_df.index < new_df.index.min()].copy()
    common = old_df.index.intersection(new_df.index)
    if len(common) and "Adj Close" in older.columns and "Adj Close" in new_df.columns:
        ref = common[0]
        old_adj, new_adj = old_df.at[ref, "Adj Close"], new_df.at[ref, "Adj Close"]
        if pd.notna(old_adj) and pd.notna(new_adj) and old_adj:
            scale = new_adj / old_adj
            older["Adj Close"] = older["Adj Close"] * scale
            print(f"  合并已有历史: 保留 {older.index.min().date()} 起的 {len(older)} 行，"
                  f"复权系数 x{scale:.6f}")

    merged = pd.concat([older, new_df]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    print(f"  合并后区间: {merged.index.min().date()} ~ {merged.index.max().date()}")
    return merged


def _first_divergence(rel_diff, tolerance, run=3):
    """返回第一段连续 run 个交易日相对偏差都超过 tolerance 的起始日期，没有则返回 None"""
    bad = (rel_diff > tolerance).to_numpy()
    for i in range(len(bad) - run + 1):
        if bad[i:i + run].all():
            return rel_diff.index[i]
    return None


def append_new_tail(new_data, filename, tolerance=0.002, strict=False):
    """
    "只续尾巴"模式：保留已有 CSV 的全部历史，只把比它更新的那几天接上去。
    新数据在接缝处按价格比例缩放到已有数据的口径，保证曲线连续。

    strict=True（用于无复权问题的指数）：新旧数据应当逐日一致，若发现连续 3 个交易日
    相对偏差 > tolerance，说明已有 CSV 的尾巴是此前用不同口径接错的，接缝回退到
    偏离前最后一个一致的交易日再重接，避免把错误的尾巴当历史保留。
    """
    new_df = _flatten_price_columns(new_data)
    new_df.index = pd.to_datetime(new_df.index)
    new_df = new_df.sort_index()

    old_df = _read_existing_csv(filename)
    if old_df is None or old_df.empty:
        return new_df

    ref = old_df.index.max()
    common = old_df.index.intersection(new_df.index)
    if strict and len(common) and "Adj Close" in old_df.columns and "Adj Close" in new_df.columns:
        old_adj = old_df.loc[common, "Adj Close"]
        new_adj = new_df.loc[common, "Adj Close"].replace(0, float("nan"))
        rel_diff = (old_adj / new_adj - 1).abs()
        divergence = _first_divergence(rel_diff, tolerance)
        if divergence is not None:
            fixed_ref = old_df.index[old_df.index < divergence].max()
            if pd.notna(fixed_ref) and fixed_ref < ref:
                print(f"  已有尾巴与新数据口径不一致（从 {divergence.date()} 起偏离），"
                      f"接缝从 {ref.date()} 回退到 {fixed_ref.date()}")
                ref = fixed_ref

    if ref == old_df.index.max() and old_df.index.max() >= new_df.index.max():
        print(f"  已有数据 {old_df.index.max().date()} 不早于新数据，保持原文件")
        return old_df

    keep = old_df.loc[old_df.index <= ref]
    scale = 1.0
    common = keep.index.intersection(new_df.index)
    if len(common) and "Adj Close" in keep.columns and "Adj Close" in new_df.columns:
        boundary = common[-1]
        old_adj, new_adj = keep.at[boundary, "Adj Close"], new_df.at[boundary, "Adj Close"]
        if pd.notna(old_adj) and pd.notna(new_adj) and new_adj:
            scale = old_adj / new_adj

    tail = new_df.loc[new_df.index > ref].copy()
    for col in ["Adj Close", "Close", "High", "Low", "Open"]:
        if col in tail.columns:
            tail[col] = tail[col] * scale
    print(f"  只续新数据: 保留 {len(keep)} 行历史，新增 {len(tail)} 行"
          f"（{tail.index.min().date()} ~ {tail.index.max().date()}，接缝系数 x{scale:.6f}）")

    merged = pd.concat([keep, tail]).sort_index()
    return merged[~merged.index.duplicated(keep="last")]


def _fetch_sina_us_daily(stock_symbol):
    """Sina 美股日线（不复权）。个股用点号：BRK-B -> BRK.B；指数用 .NDX / .INX。失败返回 None"""
    symbol = SINA_US_SYMBOLS.get(stock_symbol, stock_symbol.replace("-", ".").replace("^", ""))
    url = ("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/x/"
           f"US_MinKService.getDailyK?symbol={symbol}")
    try:
        text = _http_get_text(url)
        payload = json.loads(text[text.index("(") + 1: text.rindex(")")])
        df = pd.DataFrame(payload)
    except Exception as e:
        print("  Sina 数据获取失败:", stock_symbol, e)
        return None
    if df.empty or "d" not in df.columns:
        return None

    df = df.rename(columns={"d": "Date", "o": "Open", "h": "High", "l": "Low",
                            "c": "Close", "v": "Volume"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 拆股调整：拆股日之前的原始价格需要除以拆分比例，成交量乘以拆分比例
    for split_date, ratio in SINA_SPLITS.get(stock_symbol, []):
        mask = df.index < split_date
        for col in ["Open", "High", "Low", "Close"]:
            df.loc[mask, col] = df.loc[mask, col] / ratio
        df.loc[mask, "Volume"] = df.loc[mask, "Volume"] * ratio
        print(f"  Sina 数据已按 {split_date.date()} 的 1:{ratio:g} 拆股调整")
    return df


def extend_history_with_sina(df, stock_symbol):
    """若 df 的历史起点太晚，用 Sina 的不复权日线补齐更早部分（按重叠首日对齐价格基准）"""
    if df is None or df.empty or df.index.min() <= SINA_EXTEND_BEFORE:
        return df
    sina = _fetch_sina_us_daily(stock_symbol)
    if sina is None or sina.empty or sina.index.min() >= df.index.min():
        return df

    older = sina.loc[sina.index < df.index.min()].copy()
    common = sina.index.intersection(df.index)
    if len(common):
        ref = common[0]
        if pd.notna(sina.at[ref, "Close"]) and pd.notna(df.at[ref, "Close"]) and df.at[ref, "Close"]:
            scale = df.at[ref, "Close"] / sina.at[ref, "Close"]
            for col in ["Open", "High", "Low", "Close"]:
                older[col] = older[col] * scale
            print(f"  用 Sina 补齐历史: {older.index.min().date()} 起 {len(older)} 行，"
                  f"对齐系数 x{scale:.6f}")

    # Sina 不含分红，用调整后的收盘价近似 Adj Close（伯克希尔不分红，误差为零）
    older["Adj Close"] = older["Close"]
    older = older[PRICE_COLUMNS]
    merged = pd.concat([older, df[PRICE_COLUMNS]]).sort_index()
    return merged[~merged.index.duplicated(keep="last")]


def _fetch_eastmoney_klines(secid, fqt):
    """获取东方财富日线，fqt=0 不复权，fqt=1 前复权。返回以 Date 为索引的 DataFrame，失败返回 None"""
    url = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
           f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2=f51,f52,f53,f54,f55,f56&klt=101&fqt={fqt}&beg=19900101&end=20500101")
    try:
        payload = _http_get_json(url)
    except Exception as e:
        print(f"  东方财富请求失败: {secid} fqt={fqt}: {e}")
        return None
    klines = ((payload or {}).get("data") or {}).get("klines") or []
    if not klines:
        return None
    rows = [line.split(",") for line in klines]
    df = pd.DataFrame(rows, columns=["Date", "Open", "Close", "High", "Low", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    for col in ["Open", "Close", "High", "Low", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["Open", "High", "Low", "Close", "Volume"]]


def download_from_eastmoney(stock_symbol):
    """
    yfinance 不可用时的备用下载通道。
    输出列与 yfinance(auto_adjust=False) 保持一致：Open/High/Low/Close/Adj Close/Volume，
    其中 Adj Close 使用前复权收盘价（相当于含分红再投资的总回报价格）。
    """
    candidates = [EASTMONEY_SECID[stock_symbol]] if stock_symbol in EASTMONEY_SECID else []
    converted = stock_symbol.replace("-", "_").replace(".", "_").replace("^", "")
    for prefix in ["105", "106", "107"]:
        code = f"{prefix}.{converted}"
        if code not in candidates:
            candidates.append(code)

    raw = None
    secid = None
    for candidate in candidates:
        raw = _fetch_eastmoney_klines(candidate, fqt=0)   # 不复权 OHLC，展示真实成交价
        if raw is not None and not raw.empty:
            secid = candidate
            print(f"  使用东方财富数据源: {stock_symbol} -> {secid}")
            break
    if raw is None or raw.empty:
        print("东方财富也未取到数据:", stock_symbol)
        return None

    adj = _fetch_eastmoney_klines(secid, fqt=1)  # 前复权收盘价 -> Adj Close
    data = raw.copy()
    data["Adj Close"] = adj["Close"].reindex(data.index) if adj is not None else data["Close"]
    data["Adj Close"] = data["Adj Close"].fillna(data["Close"])

    # 与 yfinance 单票下载一致：外层 Price / 内层 Ticker 的 MultiIndex 列
    data = data[PRICE_COLUMNS]
    data.columns = pd.MultiIndex.from_product([data.columns, [stock_symbol]], names=["Price", "Ticker"])
    return data


def download_from_sina(stock_symbol):
    """
    第三备用下载通道：Sina 美股日线（不复权 OHLCV）。
    对指数来说不存在分红/拆股，Adj Close 直接取 Close 即可；
    个股若用此通道，Adj Close 仅为近似值（除权除息未处理）。
    """
    df = _fetch_sina_us_daily(stock_symbol)
    if df is None or df.empty:
        return None
    data = df.copy()
    data["Adj Close"] = data["Close"]
    data = data[PRICE_COLUMNS]
    data.columns = pd.MultiIndex.from_product([data.columns, [stock_symbol]], names=["Price", "Ticker"])
    print(f"  使用 Sina 数据源: {stock_symbol} -> {SINA_US_SYMBOLS.get(stock_symbol, stock_symbol)}")
    return data


# 通过股票代码获取数据的函数
def download_stock_data(stock_symbol):
    """下载并更新 data/ 下的历史数据：yfinance -> 东财 -> 合并已有历史 -> Sina 补更早历史"""
    filename = stock_symbol + ".csv"
    data = None

    for attempt in range(1, DOWNLOAD_RETRY + 1):
        try:
            data = yf.download(stock_symbol, period='max', auto_adjust=False)
        except Exception as e:
            print(f"yfinance 下载异常({attempt}/{DOWNLOAD_RETRY}):", stock_symbol, e)
            data = None
        # 下载失败（如被限流/网络异常）时 yfinance 会返回空 DataFrame，
        # 此时绝不写文件，避免把已有的历史数据覆盖成空表
        if data is not None and not data.empty:
            break
        data = None
        if attempt < DOWNLOAD_RETRY:
            time.sleep(RETRY_WAIT_SECONDS)

    if data is None:
        print("yfinance 下载失败(返回空数据，可能是被限流)，改用备用数据源:", stock_symbol)
        data = download_from_eastmoney(stock_symbol)
    if data is None or data.empty:
        print("东方财富未取到数据，改用第三备用源 Sina:", stock_symbol)
        data = download_from_sina(stock_symbol)
    if data is None or data.empty:
        print("所有数据源都失败，保留原文件不动:", stock_symbol)
        return

    # 新数据起点较晚时（如东财美股只到 2001 年），合并而不是覆盖已有历史
    if stock_symbol in APPEND_ONLY_TICKERS:
        data = append_new_tail(data, filename, strict=stock_symbol in SINA_US_SYMBOLS)
    else:
        data = merge_price_history(data, filename)
    # 历史太短时再用 Sina 的不复权日线补齐更早部分
    data = extend_history_with_sina(data, stock_symbol)

    data = data[PRICE_COLUMNS]
    data.columns = pd.MultiIndex.from_product([data.columns, [stock_symbol]], names=["Price", "Ticker"])
    save_to_csv(data, filename)

# 主程序，用于下载股票列表中的数据
if __name__ == "__main__":
    # stock_list = ["CNY=X"]
    # stock_list = ["159941.SZ", "513650.SS"]
    # stock_list = ["^NDX", "^SPX"]
    # stock_list = ["^RUT", "^N225", "^HSI"]
    # stock_list = ["SMH", "SOXX", "SSO"]
    # stock_list =  ["sso", "upro", "qqq"]
    # stock_list =  ["NVDA"]
    # stock_list = ["tqqq", "qld", "qqq"]
    # stock_list = ["IOO", "OEF"]
    # QQQ / SPY 及相关衍生产品（杠杆 ETF，不含反向）
    # SMH = 半导体 ETF，用于半导体板块分析
    # stock_list = ["QQQ", "SPY", "TQQQ", "QLD", "SSO", "UPRO", "SPXL", "SMH"]
    # QQQ（纳斯达克100 ETF）vs BRK-B（伯克希尔哈撒韦 B 类股）
    # 注意：Yahoo Finance 上伯克希尔 B 类股的代码是 "BRK-B"（早期是 "BRK.B"）
    # stock_list = ["QQQ", "BRK-B"]
    # 本次：更新 ^NDX（纳斯达克100）与 ^SPX（标普500）到最新交易日
    # （Yahoo 限流时自动走 Sina：^NDX -> .NDX，^SPX -> .INX；只续尾巴，保留原历史）
    stock_list = ["^NDX", "^SPX"]
    for stock_symbol in stock_list:
        download_stock_data(stock_symbol)
