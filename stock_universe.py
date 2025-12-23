import yfinance as yf
import pandas as pd
import requests
from bs4 import BeautifulSoup
from io import StringIO
import time

# ----------------------------- 配置区 -----------------------------
FETCH_SP500 = True
FETCH_RUSSELL1000 = True
FETCH_RUSSELL2000 = False

CLASSIFY_BY = 'industry'  # 推荐 'industry'，细分更适合配对交易；或 'sector' 大类

DELAY = 0.5  # 防 Yahoo 限流
# ---------------------------------------------------------------

def fetch_sp500_tickers():
    print("拉取 S&P 500 成分股（使用 SlickCharts，稳定来源）...")
    url = "https://www.slickcharts.com/sp500"
    headers = {'User-Agent': 'Mozilla/5.0'}  # 加个浏览器头，避免被挡
    resp = requests.get(url, headers=headers)
    resp.raise_for_status()  # 如果请求失败抛异常
    
    soup = BeautifulSoup(resp.text, 'html.parser')
    table = soup.find('table', {'class': 'table'})  # SlickCharts 的表格 class
    if not table:
        raise ValueError("SlickCharts 页面未找到表格，请检查网络或页面结构")
    
    df = pd.read_html(StringIO(str(table)))[0]
    tickers = df['Symbol'].tolist()
    
    # 处理特殊 ticker（如 BRK.B）
    tickers = [t.replace('.', '-') if isinstance(t, str) and '.' in t else t for t in tickers]
    tickers = [t.replace('-', '.') for t in tickers]
    
    print(f"成功获取 {len(tickers)} 只 S&P 500 股票")
    return set(tickers)

# 如果你仍想用 Wikipedia，可作为备用（但不推荐主用）
def fetch_sp500_tickers_wiki_backup():
    print("拉取 S&P 500（Wikipedia 备用）...")
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, 'html.parser')
    table = soup.find('table', {'id': 'constituents'})
    if not table:
        raise ValueError("Wikipedia 未找到 id='constituents' 表格")
    df = pd.read_html(StringIO(str(table)))[0]
    tickers = df['Symbol'].tolist()
    tickers = [t.replace('.', '-') if '.' in t else t for t in tickers]
    tickers = [t.replace('-', '.') for t in tickers]
    return set(tickers)

# Russell 函数保持不变（SlickCharts 也很稳定）
def fetch_russell1000():
    print("拉取 Russell 1000...")
    url = "https://slickcharts.com/russell1000"
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, 'html.parser')
    table = soup.find('table', {'class': 'table'})
    df = pd.read_html(StringIO(str(table)))[0]
    tickers = df['Symbol'].tolist()
    return set(tickers)

def fetch_russell2000():
    print("拉取 Russell 2000...")
    url = "https://slickcharts.com/russell2000"
    resp = requests.get(url)
    soup = BeautifulSoup(resp.text, 'html.parser')
    table = soup.find('table', {'class': 'table'})
    df = pd.read_html(StringIO(str(table)))[0]
    tickers = df['Symbol'].tolist()
    return set(tickers)

def get_sector_industry(ticker):
    try:
        info = yf.Ticker(ticker).info
        sector = info.get('sector', 'Unknown')
        industry = info.get('industry', 'Unknown')
        return sector, industry
    except Exception as e:
        print(f"查询 {ticker} 失败: {e}")
        return 'Unknown', 'Unknown'

def main():
    all_tickers = set()

    if FETCH_SP500:
        try:
            all_tickers.update(fetch_sp500_tickers())
        except Exception as e:
            print(f"SlickCharts 失败: {e}，尝试 Wikipedia...")
            all_tickers.update(fetch_sp500_tickers_wiki_backup())
    
    if FETCH_RUSSELL1000:
        all_tickers.update(fetch_russell1000())
    if FETCH_RUSSELL2000:
        all_tickers.update(fetch_russell2000())

    tickers_list = sorted(all_tickers)
    print(f"\n总共 {len(tickers_list)} 只独特股票，开始自动分类（需要几分钟）...")

    classification = {}
    for ticker in tickers_list:
        sector, industry = get_sector_industry(ticker)
        key = industry if CLASSIFY_BY == 'industry' else sector
        if key not in classification:
            classification[key] = []
        classification[key].append(ticker)
        time.sleep(DELAY)

    stock_pool = {cat: sorted(tickers) for cat, tickers in classification.items() if tickers}

    print("\n\n# 自动生成的股票池（基于 Yahoo Finance {}）".format(CLASSIFY_BY))
    print("stock_pool = {")
    for category, tickers in stock_pool.items():
        print(f"    '{category}': [")
        for i in range(0, len(tickers), 10):
            chunk = tickers[i:i+10]
            print("        " + ', '.join(f"'{t}'" for t in chunk) + ',')
        print("    ],")
    print("}")

    if 'Unknown' in classification:
        print("\n# 未分类股票：")
        print(classification['Unknown'])

if __name__ == "__main__":
    main()