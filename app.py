"""
모바일 & PC 겸용 실시간 '코스피 대비 주도 섹터 & 눌림목 지지선 스캐너' Streamlit 웹앱
+ '224일선 스윙' 탭 (224일선 돌파 초입 · 꽃샘추위 눌림목 교집합 스캔)

로컬 테스트 실행:
    pip install -r requirements.txt
    streamlit run app.py
무료 클라우드 배포:
    GitHub에 app.py + requirements.txt 업로드 -> share.streamlit.io 연결 -> 폰 Chrome '홈 화면에 추가'
"""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import streamlit as st

# 서버 시간대(UTC)와 무관하게 한국시간(KST) 기준으로 동작하도록 통일
KST = ZoneInfo("Asia/Seoul")

# fdr.StockListing()이 장중에 실패할 때 사용할 일자별 캐시 CSV 위치
KRX_CACHE_BASE = (
    "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing"
)
# 오늘 캐시가 아직 없으면 최대 10일 전까지 거슬러 올라가며 찾습니다
KRX_CACHE_LOOKBACK_DAYS = 10
# 장중 코스피 실시간 지수(네이버 금융). 하루 단위 지수 데이터는 장 마감 후에나 당일 행이 들어옵니다
NAVER_KOSPI_REALTIME_URL = "https://polling.finance.naver.com/api/realtime/domestic/index/KOSPI"
UNIVERSE_COLUMNS = ["Code", "Name", "Marcap", "Market", "Sector", "Industry"]

# 224일선 스윙 스캔: 224일선(약 224거래일) + 돌파 전 60거래일 구간을 확보하기 위해 넉넉히 받아옵니다
SWING_CAL_DAYS = 480
SWING_MIN_BARS = 270
SWING_FETCH_WORKERS = 8

st.set_page_config(
    page_title="코스피 주도 섹터 · 눌림목 · 224일선 스윙",
    page_icon="📈",
    layout="wide",
)


def now_kst() -> datetime:
    """한국시간(Asia/Seoul) 기준 현재 시각"""
    return datetime.now(KST)


def is_market_hours_now() -> bool:
    now = now_kst()
    if now.weekday() >= 5:
        return False
    return dtime(9, 0) <= now.time() <= dtime(15, 25)


def intraday_volume_factor() -> float:
    """장중이면 당일 봉의 거래량이 아직 일부만 쌓여 있으므로, 하루치로 환산할 배수를 돌려줍니다."""
    now = now_kst()
    if not is_market_hours_now():
        return 1.0
    minutes = (now.hour - 9) * 60 + now.minute - 0
    if now.time() < dtime(9, 0):
        return 1.0
    elapsed = max(15.0, min(390.0, float(minutes)))
    return min(3.0, 390.0 / elapsed)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_kospi_realtime():
    """장중 코스피 실시간 지수. 실패하면 None을 돌려주고 일별 종가로 대체합니다."""
    try:
        req = urllib.request.Request(
            NAVER_KOSPI_REALTIME_URL,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.naver.com/"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload["datas"][0]
        price = float(str(data.get("closePriceRaw") or data.get("closePrice", "")).replace(",", ""))
        ratio = float(str(data.get("fluctuationsRatioRaw") or data.get("fluctuationsRatio", "0")).replace(",", ""))
        traded_at = data.get("localTradedAt") or ""
        traded_date = datetime.fromisoformat(traded_at).astimezone(KST).date() if traded_at else None
        if price <= 0 or traded_date is None:
            return None
        return {
            "price": price,
            "change_pct": ratio,
            "date": traded_date,
            "time": traded_at[11:16],
            "status": data.get("marketStatus", ""),
        }
    except Exception:
        return None


def _as_codes(df: pd.DataFrame) -> pd.Series:
    """종목코드를 6자리 문자열로 정규화 (005930, '5930', '005930.0' 등 모두 대응)"""
    return (
        df["Code"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
    )


def _build_universe(marcap: pd.DataFrame, desc: pd.DataFrame, limit: int) -> pd.DataFrame:
    """시가총액 리스트(krx)와 업종 리스트(desc)를 병합해 스캔 대상 유니버스를 만듭니다."""
    empty = pd.DataFrame(columns=UNIVERSE_COLUMNS)
    if marcap is None or desc is None or marcap.empty or desc.empty:
        return empty
    if not set(["Code", "Name", "Marcap", "Market"]).issubset(marcap.columns):
        return empty
    if "Code" not in desc.columns:
        return empty

    base = marcap[["Code", "Name", "Marcap", "Market"]].copy()
    base["Code"] = _as_codes(base)
    base["Name"] = base["Name"].astype(str).str.strip()
    base["Marcap"] = pd.to_numeric(base["Marcap"], errors="coerce")
    base = base[base["Code"].str.match(r"^\d{6}$", na=False)]
    base = base.dropna(subset=["Marcap"])
    base = base.drop_duplicates(subset="Code")

    desc_cols = ["Code"] + [c for c in ("Sector", "Industry") if c in desc.columns]
    sector = desc[desc_cols].copy()
    sector["Code"] = _as_codes(sector)
    sector = sector.drop_duplicates(subset="Code")
    base = base.merge(sector, on="Code", how="left")

    for col in ("Sector", "Industry"):
        if col not in base.columns:
            base[col] = None
    # 업종(Sector)이 비어 있으면 Industry로, 그것도 없으면 '기타'
    base["Sector"] = base["Sector"].where(base["Sector"].notna(), base["Industry"])
    base["Sector"] = (
        base["Sector"].fillna("기타").astype(str).str.strip().replace({"": "기타", "nan": "기타", "None": "기타"})
    )

    base = base.sort_values(by="Marcap", ascending=False).head(limit).reset_index(drop=True)
    return base if not base.empty else empty


@st.cache_data(ttl=600, show_spinner=False)
def _read_krx_cache_csv(kind: str, date_str: str) -> pd.DataFrame:
    """fdr_krx_data_cache의 일자별 CSV(desc / krx)를 읽습니다. 없으면 HTTPError가 납니다."""
    url = f"{KRX_CACHE_BASE}/{kind}/{date_str}.csv"
    df = pd.read_csv(url, dtype={"Code": str, "Dept": str, "ChangeCode": str, "MarketId": str})
    # 캐시 CSV에 저장된 이름 없는 인덱스 컬럼 제거
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed:")])
    # 등락률 컬럼 레거시 오타(ChagesRatio) -> ChangesRatio 로 통일
    if "ChangesRatio" not in df.columns and "ChagesRatio" in df.columns:
        df = df.rename(columns={"ChagesRatio": "ChangesRatio"})
    return df


def load_krx_universe(universe_limit: int = 150):
    """
    KRX 종목 리스트(시총·업종)를 안정적으로 불러옵니다.

    1) 먼저 fdr.StockListing("KRX") / ("KRX-DESC") 를 사용합니다.
    2) 장중에는 KRX가 알려주는 최신 영업일의 캐시 CSV가 아직 생성되지 않아
       HTTPError(404)가 나므로, 오늘(KST)부터 최대 10일 전까지 하루씩 거슬러 올라가며
       krx/{날짜}.csv 와 desc/{날짜}.csv 가 둘 다 존재하는 가장 최근 영업일 CSV를 읽습니다.

    반환: (유니버스 DataFrame, 데이터 기준일 'YYYY-MM-DD' 또는 None)
    """
    fallback_reason = ""

    try:
        marcap = fdr.StockListing("KRX")
        desc = fdr.StockListing("KRX-DESC")
        universe = _build_universe(marcap, desc, universe_limit)
        if not universe.empty:
            return universe, None
        fallback_reason = "KRX 종목 리스트가 비어 있습니다"
    except Exception as exc:  # HTTPError(404) 등
        fallback_reason = f"{type(exc).__name__}: {exc}"

    today = now_kst().date()
    for days_back in range(KRX_CACHE_LOOKBACK_DAYS + 1):
        date_str = (today - timedelta(days=days_back)).strftime("%Y-%m-%d")
        try:
            marcap = _read_krx_cache_csv("krx", date_str)
            desc = _read_krx_cache_csv("desc", date_str)
        except Exception as exc:
            fallback_reason = f"{date_str} 캐시 CSV 없음 ({type(exc).__name__})"
            continue
        universe = _build_universe(marcap, desc, universe_limit)
        if not universe.empty:
            return universe, date_str
        fallback_reason = f"{date_str} 캐시 CSV에 유효한 종목 데이터가 없습니다"

    raise RuntimeError(f"KRX 종목 목록을 불러오지 못했습니다. (마지막 오류: {fallback_reason})")


def _clean_price_frame(df) -> pd.DataFrame:
    """DataReader 결과를 Close/Volume 숫자형으로 정리하고 날짜 인덱스를 중복 없이 정렬합니다."""
    if df is None or not isinstance(df, pd.DataFrame) or "Close" not in df.columns:
        return pd.DataFrame()

    frame = pd.DataFrame({"Close": pd.to_numeric(df["Close"], errors="coerce")})
    if "Volume" in df.columns:
        frame["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    else:
        frame["Volume"] = float("nan")

    frame = frame.dropna(subset=["Close"])
    if frame.empty:
        return frame

    idx = pd.to_datetime(frame.index, errors="coerce")
    valid = ~pd.isna(idx)
    frame = frame.loc[valid]
    idx = idx[valid]
    try:
        idx = idx.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    frame.index = idx.normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def _value_on(series: pd.Series, target):
    """해당 날짜(없으면 그 이전 가장 가까운 영업일)의 값을 안전하게 가져옵니다."""
    if series is None or series.empty:
        return None
    if target in series.index:
        return float(series.loc[target])
    pos = int(series.index.searchsorted(target, side="right")) - 1
    if pos < 0:
        return None
    return float(series.iloc[pos])


@st.cache_data(ttl=300, show_spinner=False)
def run_scan(universe_limit: int = 150, min_stocks_per_sector: int = 2):
    end_date = now_kst().date()
    start_date = end_date - timedelta(days=120)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    kospi = _clean_price_frame(fdr.DataReader("KS11", start_str, end_str))
    if kospi.empty or len(kospi) < 3:
        return {"error": "코스피 지수 데이터를 불러오지 못했습니다."}, pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), {}

    k_recent = kospi["Close"].iloc[-60:]

    peak_idx = k_recent.idxmax()
    after_peak = k_recent.loc[peak_idx:]
    trough_idx = after_peak.idxmin()

    k_peak = float(k_recent.loc[peak_idx])
    k_trough = float(k_recent.loc[trough_idx])
    k_now = float(k_recent.iloc[-1])
    k_prev = float(k_recent.iloc[-2]) if len(k_recent) >= 2 else k_now
    k_first = float(k_recent.iloc[0])

    k_3m_pct = (k_now / k_first - 1) * 100 if k_first else 0.0
    k_today_pct = (k_now / k_prev - 1) * 100 if k_prev else 0.0
    k_drop_pct = (k_trough / k_peak - 1) * 100 if k_peak else 0.0
    k_rebound_pct = (k_now / k_trough - 1) * 100 if k_trough else 0.0
    k_recovery_pct = (k_now / k_peak) * 100 if k_peak else 0.0
    now_date = k_recent.index[-1].strftime("%m/%d")
    kospi_source = "일별 종가"

    # 일별 지수 데이터에 당일 행이 아직 없으면(장중) 네이버 실시간 지수로 대체
    live = fetch_kospi_realtime()
    if live and live["date"] > k_recent.index[-1].date():
        k_now = live["price"]
        k_today_pct = live["change_pct"]
        k_3m_pct = (k_now / k_first - 1) * 100 if k_first else 0.0
        k_rebound_pct = (k_now / k_trough - 1) * 100 if k_trough else 0.0
        k_recovery_pct = (k_now / k_peak) * 100 if k_peak else 0.0
        now_date = live["date"].strftime("%m/%d")
        kospi_source = f"네이버 실시간({live['time']})"

    market_info = {
        "peak_date": peak_idx.strftime("%m/%d"),
        "trough_date": trough_idx.strftime("%m/%d"),
        "now_date": now_date,
        "kospi_source": kospi_source,
        "k_peak": k_peak,
        "k_trough": k_trough,
        "k_now": k_now,
        "k_3m_pct": k_3m_pct,
        "k_today_pct": k_today_pct,
        "k_drop_pct": k_drop_pct,
        "k_rebound_pct": k_rebound_pct,
        "k_recovery_pct": k_recovery_pct,
    }

    # KRX 종목 리스트: 장중 404가 나면 최근 영업일 캐시 CSV로 자동 폴백
    try:
        merged, listing_asof = load_krx_universe(universe_limit)
    except Exception as exc:
        market_info["error"] = str(exc)
        return market_info, pd.DataFrame(), pd.DataFrame(), k_recent, {}
    market_info["listing_asof"] = listing_asof

    intraday = is_market_hours_now()
    stock_rows = []
    price_series_map = {}

    for _, row in merged.iterrows():
        code = str(row["Code"]).zfill(6)
        name = row["Name"]
        sector = str(row["Sector"]).strip()
        if not sector or sector == "nan":
            sector = "기타"

        try:
            prices = _clean_price_frame(fdr.DataReader(code, start_str, end_str))
            if prices.empty or len(prices) < 60:
                continue

            close_all = prices["Close"]
            close_60 = close_all.iloc[-60:]
            s_start = float(close_60.iloc[0])
            s_now = float(close_all.iloc[-1])
            s_prev = float(close_all.iloc[-2])

            # 장중에는 지수/종목에 오늘 행이 아직 없을 수 있으므로 고점·저점 날짜는
            # '해당일 또는 직전 영업일' 값으로 안전하게 매칭
            s_peak = _value_on(close_all, peak_idx)
            s_trough = _value_on(close_all, trough_idx)
            if s_peak is None or s_trough is None:
                continue
            if s_start <= 0 or s_prev <= 0:
                continue

            # 1) 지수 대비 강도 (%p): 3개월 누적 격차 & 오늘 당일 격차
            s_3m_pct = (s_now / s_start - 1) * 100
            vs_kospi_3m = s_3m_pct - k_3m_pct

            s_today_pct = (s_now / s_prev - 1) * 100
            vs_kospi_today = s_today_pct - k_today_pct

            # 2) 하락 방어 & 반등 탄력
            s_drop_pct = (s_trough / s_peak - 1) * 100 if s_peak else 0.0
            drop_defense_alpha = s_drop_pct - k_drop_pct

            s_rebound_pct = (s_now / s_trough - 1) * 100 if s_trough else 0.0
            rebound_alpha = s_rebound_pct - k_rebound_pct

            # 3) 전고점 회복률 & 선행 돌파 여부
            s_high_60 = float(close_60.max())
            s_recovery_pct = (s_now / s_high_60) * 100 if s_high_60 else 0.0
            is_pre_recovered = 1 if s_recovery_pct >= 98.0 else 0

            # 4) 장중 보정 거래대금 수급 강도
            amount = (prices["Close"] * prices["Volume"]).dropna()
            if amount.empty:
                vol_surge = 1.0
            else:
                amount_calc = amount.iloc[:-1] if (intraday and len(amount) > 21) else amount
                vol_5d = float(amount_calc.iloc[-5:].mean())
                vol_20d = float(amount_calc.iloc[-20:].mean())
                vol_surge = (vol_5d / vol_20d) if (pd.notna(vol_20d) and vol_20d > 0) else 1.0

            # 5) 눌림목 지지반등선 & 손절 기준선 계산
            # 1차 지지반등선: 20일 이동평균선과 최근 상승 파동(저점->최근고점) 38.2% 되돌림선 중 높은 지지 가격
            ma20 = float(close_60.iloc[-20:].mean())
            recent_low_20 = float(close_60.iloc[-20:].min())
            fib_382 = s_high_60 - (s_high_60 - s_trough) * 0.382
            support_line_1 = int(max(ma20, min(fib_382, s_now * 0.99)))
            # 2차 지지/손절 기준선: 최근 20일 저점 또는 -10% 중 높은 가격
            worst_case_price = max(int(s_now * 0.90), int(recent_low_20))

            # 현재가와 1차 지지반등선 이격도 (%)
            dist_to_support = ((s_now / support_line_1) - 1) * 100 if support_line_1 > 0 else 0.0

            # 6) 5대 조건 기반 상승 우위 확률 점수 (최대 95%로 제한하여 현실적 승률 지표 제공)
            prob_score = 20.0  # 기본 베이스
            if vs_kospi_3m > 0:
                prob_score += min(20.0, vs_kospi_3m * 0.5)
            if drop_defense_alpha > 0:
                prob_score += min(15.0, drop_defense_alpha * 1.2)
            if rebound_alpha > 0:
                prob_score += min(15.0, rebound_alpha * 1.0)
            if is_pre_recovered:
                prob_score += 10.0
            if vol_surge >= 1.1:
                prob_score += min(10.0, (vol_surge - 1.0) * 10.0)
            # 건강한 눌림목 자리(지지선 위 0~7% 이내)일수록 가점, 과열(+15% 이상)이면 소폭 감점
            if 0.0 <= dist_to_support <= 7.0:
                prob_score += 10.0
            elif dist_to_support > 15.0:
                prob_score -= 5.0

            rise_prob = int(max(15, min(95, round(prob_score))))

            stock_rows.append(
                {
                    "섹터": sector,
                    "종목코드": code,
                    "종목명": name,
                    "현재가": int(s_now),
                    "지수대비_3M(%p)": round(vs_kospi_3m, 1),
                    "지수대비_오늘(%p)": round(vs_kospi_today, 2),
                    "1차_지지반등선": support_line_1,
                    "지지선_이격(%)": round(dist_to_support, 1),
                    "손절기준가": worst_case_price,
                    "상승우위(%)": rise_prob,
                    "하락방어(%p)": round(drop_defense_alpha, 2),
                    "반등탄력(%p)": round(rebound_alpha, 2),
                    "선행돌파여부": is_pre_recovered,
                    "수급강도": round(vol_surge, 2),
                }
            )
            price_series_map[name] = {
                "close": close_60,
                "support": support_line_1,
                "stop": worst_case_price,
            }
        except Exception:
            continue

    df_stocks = pd.DataFrame(stock_rows)
    if df_stocks.empty:
        return market_info, pd.DataFrame(), pd.DataFrame(), k_recent, {}

    df_sector = (
        df_stocks.groupby("섹터", as_index=False)
        .agg(
            종목수=("종목명", "count"),
            지수대비_강도_3M=("지수대비_3M(%p)", "mean"),
            평균_상승우위=("상승우위(%)", "mean"),
            평균_반등탄력=("반등탄력(%p)", "mean"),
            고점선행돌파=("선행돌파여부", "mean"),
            평균_수급강도=("수급강도", "mean"),
            대표종목=("종목명", lambda x: ", ".join(list(x.head(3)))),
        )
    )
    df_sector = df_sector[df_sector["종목수"] >= min_stocks_per_sector].copy()
    df_sector["선행돌파비율(%)"] = (df_sector["고점선행돌파"] * 100).round(1)
    df_sector = df_sector.drop(columns=["고점선행돌파"])

    for col in ["지수대비_강도_3M", "평균_상승우위", "평균_반등탄력", "평균_수급강도"]:
        df_sector[col] = df_sector[col].round(1)

    df_sector = df_sector.sort_values(by=["평균_상승우위", "지수대비_강도_3M"], ascending=False).reset_index(drop=True)
    df_stocks = df_stocks.drop(columns=["선행돌파여부"]).sort_values(by=["상승우위(%)", "지수대비_3M(%p)"], ascending=False).reset_index(drop=True)

    return market_info, df_sector, df_stocks, k_recent, price_series_map


# ============================================================================
# 224일선 스윙 스캔 (224일선 돌파 초입 · 꽃샘추위 눌림목 교집합)
# ============================================================================
# 일봉 OHLCV는 종목마다 한 번만 받아두고(프로세스 메모리 캐시) 조건만 바꿔 재분석합니다.
_DAILY_CACHE: dict = {}
_DAILY_CACHE_TTL = 1800


def _clean_ohlcv_frame(df) -> pd.DataFrame:
    """DataReader 결과를 Open/High/Low/Close/Volume 숫자형으로 정리하고 날짜 인덱스를 정렬합니다."""
    if df is None or not isinstance(df, pd.DataFrame) or "Close" not in df.columns:
        return pd.DataFrame()

    frame = pd.DataFrame(index=df.index)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in df.columns:
            frame[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            frame[col] = float("nan")
    frame["Open"] = frame["Open"].fillna(frame["Close"])
    frame["High"] = frame["High"].fillna(frame["Close"])
    frame["Low"] = frame["Low"].fillna(frame["Close"])
    frame["Volume"] = frame["Volume"].fillna(0.0)
    frame = frame.dropna(subset=["Close"])
    if frame.empty:
        return frame

    idx = pd.to_datetime(frame.index, errors="coerce")
    valid = ~pd.isna(idx)
    frame = frame.loc[valid]
    idx = idx[valid]
    try:
        idx = idx.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    frame.index = idx.normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame


def _fetch_daily_ohlcv(code: str, cal_days: int = SWING_CAL_DAYS) -> pd.DataFrame:
    """일봉 OHLCV를 받아 정리합니다. 같은 종목은 30분간 메모리 캐시를 씁니다(스레드 공용)."""
    key = (str(code).zfill(6), cal_days)
    hit = _DAILY_CACHE.get(key)
    if hit is not None and (time.time() - hit[0]) < _DAILY_CACHE_TTL:
        return hit[1]

    end = now_kst().date()
    start = end - timedelta(days=cal_days)
    try:
        raw = fdr.DataReader(key[0], start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        frame = _clean_ohlcv_frame(raw)
    except Exception:
        frame = pd.DataFrame()

    if not frame.empty:
        _DAILY_CACHE[key] = (time.time(), frame)
    return frame


def _fetch_kospi_close(cal_days: int = 130) -> pd.Series:
    """상대강도 계산용 코스피 일별 종가(최근 130일). 30분 캐시."""
    key = ("KS11", cal_days)
    hit = _DAILY_CACHE.get(key)
    if hit is not None and (time.time() - hit[0]) < _DAILY_CACHE_TTL:
        return hit[1]

    end = now_kst().date()
    start = end - timedelta(days=cal_days)
    try:
        frame = _clean_ohlcv_frame(fdr.DataReader("KS11", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
        series = frame["Close"] if not frame.empty else pd.Series(dtype=float)
    except Exception:
        series = pd.Series(dtype=float)

    if not series.empty:
        _DAILY_CACHE[key] = (time.time(), series)
    return series


def _analyze_swing(
    name: str,
    code: str,
    sector: str,
    df: pd.DataFrame,
    kospi_close: pd.Series,
    breakout_window: int,
    min_below_ratio: float,
    vol_mult: float,
    max_ext_pct: float,
    vol_scale: float,
):
    """
    224일선 스윙 교집합 조건 판정. 조건에 맞으면 결과 dict, 아니면 None.

    1) 바닥 탈출 초입: 돌파 직전 60거래일 중 min_below_ratio 이상 224일선 아래에 머물렀고,
       최근 breakout_window 거래일 안에 양봉 + 거래량 급증으로 224일선을 상향 돌파.
       현재가가 224일선 대비 max_ext_pct% 넘게 급등한 고점권은 제외.
    2) 타점 분류: '돌파 초입'(1~3거래일 내 전고점까지 강하게 돌파) /
       '눌림목 지지'(3~breakout_window 거래일 전 돌파 후 거래량·변동폭 축소하며 224일선 위 지지)
    """
    if df is None or len(df) < SWING_MIN_BARS:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    opn = df["Open"].astype(float)
    vol = df["Volume"].astype(float).copy()

    last = len(df) - 1
    # 장중이면 당일 봉 거래량이 일부만 쌓여 있으므로 하루치로 환산해 비교
    if vol_scale > 1.0 and vol.iloc[last] > 0:
        vol.iloc[last] = vol.iloc[last] * vol_scale

    ma224 = close.rolling(224).mean()
    ma20 = close.rolling(20).mean()
    ma5 = close.rolling(5).mean()

    c_now = float(close.iloc[last])
    ma_now = float(ma224.iloc[last])
    if not np.isfinite(ma_now) or ma_now <= 0:
        return None

    ext_pct = (c_now / ma_now - 1) * 100
    if ext_pct > max_ext_pct:  # 이미 고점권까지 급등한 종목 제외
        return None

    # --- 1) 최근 breakout_window 거래일 안의 '224일선 상향 돌파' 봉 찾기 ---
    breakout_idx = None
    for i in range(last, 223, -1):
        if last - i >= breakout_window:
            break
        c, m, c_prev, m_prev = close.iloc[i], ma224.iloc[i], close.iloc[i - 1], ma224.iloc[i - 1]
        if not all(np.isfinite([c, m, c_prev, m_prev])):
            continue
        if float(c) > float(m) and float(c_prev) <= float(m_prev) and float(c) > float(opn.iloc[i]):
            base_vol = float(vol.iloc[max(0, i - 20):i].mean())
            if base_vol > 0 and float(vol.iloc[i]) >= vol_mult * base_vol:
                breakout_idx = i
                break
    if breakout_idx is None:
        return None

    bi = breakout_idx
    days_since = last - bi

    # --- 돌파 직전 60거래일 동안 224일선 아래 체류 비율 ---
    win_lo = max(224, bi - 59)
    win_close = close.iloc[win_lo:bi]
    win_ma = ma224.iloc[win_lo:bi]
    valid = win_ma.notna()
    if not valid.any():
        return None
    below_ratio = float((win_close[valid] < win_ma[valid]).mean())
    if below_ratio < min_below_ratio:
        return None

    breakout_close = float(close.iloc[bi])
    breakout_vol = float(vol.iloc[bi])
    base_vol_20 = float(vol.iloc[max(0, bi - 20):bi].mean())
    vol_ratio = breakout_vol / base_vol_20 if base_vol_20 > 0 else 0.0

    box_close_high = float(close.iloc[max(0, bi - 60):bi].max())  # 돌파 전 20~60일 박스권 전고점
    box_break = breakout_close > box_close_high

    recent_vol_5 = float(vol.iloc[max(0, last - 4):last + 1].mean())
    vol_decay = (1 - recent_vol_5 / breakout_vol) * 100 if breakout_vol > 0 else 0.0

    body_top = max(breakout_close, float(opn.iloc[bi]))
    day_range = float(high.iloc[bi]) - float(low.iloc[bi])
    upper_wick = (float(high.iloc[bi]) - body_top) / day_range if day_range > 0 else 0.0

    range_pct = ((high - low) / close.replace(0, np.nan)) * 100
    recent_range = float(range_pct.iloc[max(0, last - 4):last + 1].mean())
    pre_range = float(range_pct.iloc[max(0, bi - 20):bi].mean())
    range_shrink = recent_range < pre_range

    # 눌림 중 224일선 위에서 지지: 종가가 224일선을 지키고, 최근 5일 저가도 크게 이탈하지 않아야 함
    low_5 = float(low.iloc[max(0, last - 4):last + 1].min())
    support_ok = c_now >= ma_now * 0.99 and low_5 >= ma_now * 0.95

    # --- 2) 타점 분류 ---
    kind = None
    if days_since <= 3 and c_now > box_close_high * 0.98 and upper_wick <= 0.55:
        kind = "돌파 초입"
    elif 3 <= days_since <= breakout_window and vol_decay >= 25 and range_shrink and support_ok:
        kind = "눌림목 지지"
    if kind is None:
        return None

    # --- 3) 코스피 대비 상대강도(최근 10거래일) ---
    rs_10d = np.nan
    if kospi_close is not None and len(kospi_close) > 11 and len(close) > 11:
        stock_ret = (c_now / float(close.iloc[-11]) - 1) * 100
        index_ret = (float(kospi_close.iloc[-1]) / float(kospi_close.iloc[-11]) - 1) * 100
        rs_10d = stock_ret - index_ret

    ma5_now = float(ma5.iloc[last]) if np.isfinite(ma5.iloc[last]) else ma_now
    ma20_now = float(ma20.iloc[last]) if np.isfinite(ma20.iloc[last]) else ma_now
    align = "정배열" if ma5_now > ma20_now else ("수렴" if ma5_now > ma20_now * 0.995 else "역배열")

    # --- 종합 점수(정렬용, 0~100) ---
    score = 45.0
    if 0 <= ext_pct <= 10:
        score += 12
    elif ext_pct <= 20:
        score += 6
    elif ext_pct > 25:
        score -= 6
    if np.isfinite(rs_10d):
        score += max(-10.0, min(12.0, rs_10d * 0.8))
    if ma5_now > ma20_now:
        score += 8
    elif align == "수렴":
        score += 3
    if box_break:
        score += 6
    if days_since <= 3:
        score += 4
    if kind == "눌림목 지지":
        score += max(0.0, min(10.0, vol_decay / 10))
    if vol_ratio >= 2.0:
        score += 4
    score = int(max(0, min(100, round(score))))

    # --- 선정 사유 한 줄 ---
    reasons = [f"60일 중 {below_ratio * 100:.0f}% 224선 아래"]
    reasons.append(f"{days_since}일 전 거래량 {vol_ratio:.1f}배 양봉 돌파")
    if box_break:
        reasons.append("60일 전고점 돌파")
    if kind == "눌림목 지지":
        reasons.append(f"눌림 중 거래량 {vol_decay:.0f}% 감소")
    elif upper_wick <= 0.3:
        reasons.append("짧은 윗꼬리")

    return {
        "타점유형": kind,
        "종목코드": code,
        "종목명": name,
        "섹터": sector,
        "현재가": int(round(c_now)),
        "224선이격(%)": round(ext_pct, 1),
        "경과일": int(days_since),
        "거래량감소(%)": round(max(0.0, vol_decay), 0),
        "상대강도(%p)": round(float(rs_10d), 1) if np.isfinite(rs_10d) else np.nan,
        "224일선": int(round(ma_now)),
        "이평배열": align,
        "점수": score,
        "사유": " · ".join(reasons),
    }


@st.cache_data(ttl=600, show_spinner=False)
def run_swing_scan(
    universe_limit: int = 150,
    breakout_window: int = 20,
    min_below_ratio: float = 0.5,
    vol_mult: float = 1.5,
    max_ext_pct: float = 35.0,
    min_marcap: float = 0.0,
    min_value: float = 2e9,
):
    """224일선 스윙 교집합 조건에 맞는 종목을 병렬로 훑습니다."""
    started = time.time()
    info = {"elapsed": 0.0, "error": None, "asof": None, "scanned": 0, "listing_asof": None, "failed": 0}

    try:
        universe, listing_asof = load_krx_universe(universe_limit)
    except Exception as exc:
        info["error"] = str(exc)
        return info, pd.DataFrame()

    info["listing_asof"] = listing_asof
    universe = universe.copy()
    universe["Marcap"] = pd.to_numeric(universe["Marcap"], errors="coerce")
    if min_marcap > 0:
        universe = universe[universe["Marcap"].fillna(0) >= min_marcap]
    info["scanned"] = int(len(universe))
    if universe.empty:
        return info, pd.DataFrame()

    kospi_close = _fetch_kospi_close()
    intraday = is_market_hours_now()
    vol_scale = intraday_volume_factor()
    today = now_kst().date()
    rows = []
    asof_dates = []

    tasks = [(str(r["Code"]).zfill(6), str(r["Name"]), str(r["Sector"])) for _, r in universe.iterrows()]

    def worker(task):
        code, name, sector = task
        try:
            frame = _fetch_daily_ohlcv(code)
        except Exception:
            return None, None, True
        if frame is None or frame.empty:
            return None, None, True
        return (name, code, sector, frame), frame.index[-1].date(), False

    with ThreadPoolExecutor(max_workers=SWING_FETCH_WORKERS) as pool:
        fetched = list(pool.map(worker, tasks))

    info["failed"] = int(sum(1 for _, _, failed in fetched if failed))

    latest_bar = None
    for payload, bar_date, _failed in fetched:
        if bar_date is not None and (latest_bar is None or bar_date > latest_bar):
            latest_bar = bar_date
    if latest_bar is not None:
        info["asof"] = str(latest_bar)

    for payload, bar_date, _failed in fetched:
        if payload is None:
            continue
        name, code, sector, frame = payload
        try:
            row = _analyze_swing(
                name,
                code,
                sector,
                frame,
                kospi_close,
                breakout_window=int(breakout_window),
                min_below_ratio=min_below_ratio,
                vol_mult=vol_mult,
                max_ext_pct=max_ext_pct,
                vol_scale=vol_scale if (bar_date is not None and bar_date == today) else 1.0,
            )
        except Exception:
            row = None
        if not row:
            continue
        recent_value = float((frame["Close"].astype(float).iloc[-20:] * frame["Volume"].astype(float).iloc[-20:]).mean())
        if min_value > 0 and (not np.isfinite(recent_value) or recent_value < min_value):
            continue
        row["20일평균거래대금(억)"] = int(round(recent_value / 1e8))
        rows.append(row)

    df_result = pd.DataFrame(rows)
    if df_result.empty:
        info["elapsed"] = time.time() - started
        info["intraday"] = intraday
        return info, df_result

    kind_rank = {"돌파 초입": 0, "눌림목 지지": 1}
    df_result["_kind"] = df_result["타점유형"].map(kind_rank).fillna(9)
    df_result = (
        df_result.sort_values(by=["_kind", "점수", "상대강도(%p)"], ascending=[True, False, False])
        .drop(columns=["_kind"])
        .reset_index(drop=True)
    )
    df_result.insert(0, "순번", range(1, len(df_result) + 1))

    info["elapsed"] = time.time() - started
    info["intraday"] = intraday
    return info, df_result


def _swing_chart_frame(frame: pd.DataFrame, bars: int = 260) -> pd.DataFrame:
    """선택 종목의 최근 일봉 종가 + 224일선 + 20일선 차트 데이터."""
    close = frame["Close"].astype(float)
    out = pd.DataFrame(
        {
            "종가": close,
            "224일선": close.rolling(224).mean(),
            "20일선": close.rolling(20).mean(),
        },
        index=frame.index,
    )
    return out.dropna(how="all").tail(bars)


# ===== UI =====
st.title("📈 코스피 대비 주도 섹터 · 눌림목 · 224일선 스윙 스캐너")
st.caption(
    "지수보다 강한 주도 섹터/눌림목 지지선과, 224일선(1년선)을 거래량과 함께 탈출한 "
    "돌파 초입·꽃샘추위 눌림목 타점을 계산합니다."
)

view = st.radio(
    "화면 선택",
    ["📊 주도 섹터 · 눌림목", "🚀 224일선 스윙"],
    horizontal=True,
    label_visibility="collapsed",
    key="view_mode",
)


if view == "📊 주도 섹터 · 눌림목":
    # 상단 컨트롤
    col_a, col_b, col_c = st.columns([2, 2, 1])
    with col_a:
        universe_limit = st.selectbox("스캔 대상 (시가총액 상위)", [100, 150, 200], index=1)
    with col_b:
        min_stocks = st.selectbox("섹터 최소 종목 수", [2, 3, 4], index=0)
    with col_c:
        st.write("")
        if st.button("🔄 새로고침", use_container_width=True, key="refresh_main"):
            st.cache_data.clear()
            _DAILY_CACHE.clear()

    with st.spinner("코스피 지수와 눌림목 지지선·상승 우위를 계산 중입니다 (약 20~40초)..."):
        market_info, df_sector, df_stocks, k_recent, price_series_map = run_scan(
            universe_limit=universe_limit,
            min_stocks_per_sector=min_stocks,
        )

    if df_sector.empty:
        if market_info.get("error"):
            st.warning(f"데이터를 불러오지 못했습니다: {market_info['error']}")
        else:
            st.warning("조건에 맞는 데이터를 불러오지 못했습니다. 잠시 후 새로고침해 주세요.")
        st.stop()

    # 1. 코스피 현황 요약 카드
    m1, m2, m3 = st.columns(3)
    m1.metric("코스피 현재가", f"{market_info['k_now']:,.1f}", f"{market_info['now_date']} {market_info['k_today_pct']:+.2f}% (3개월 {market_info['k_3m_pct']:+.1f}%)")
    m2.metric(f"최근 하락폭 ({market_info['peak_date']}→{market_info['trough_date']})", f"{market_info['k_drop_pct']:.2f}%", f"저점대비 +{market_info['k_rebound_pct']:.2f}%")
    m3.metric("코스피 고점 회복률", f"{market_info['k_recovery_pct']:.1f}%")
    st.caption(
        f"※ 코스피 기준: {market_info.get('kospi_source', '일별 종가')}"
        f" · 종목 목록·시가총액 기준 영업일: {market_info.get('listing_asof') or '오늘(장 마감 후 확정)'}"
    )
    st.subheader("1. 지수보다 강한 차기 주도 섹터 TOP 10")
    st.dataframe(df_sector.head(10), use_container_width=True, hide_index=True)

    st.subheader("2. 개별 종목 지수 비교 & 눌림목 지지반등선 차트")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        selected_sector = st.selectbox("섹터 선택", df_sector["섹터"].head(15).tolist())
    sector_stock_list = df_stocks[df_stocks["섹터"] == selected_sector]["종목명"].tolist()
    with col_s2:
        selected_stock = st.selectbox("종목 선택 (지지선 상세 보기)", sector_stock_list) if sector_stock_list else None

    if selected_stock and selected_stock in price_series_map:
        info = price_series_map[selected_stock]
        row_match = df_stocks[df_stocks["종목명"] == selected_stock]

        if not row_match.empty:
            row_data = row_match.iloc[0]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("지수대비 강도(3M)", f"{row_data['지수대비_3M(%p)']:+.1f}%p", f"오늘 {row_data['지수대비_오늘(%p)']:+.2f}%p")
            c2.metric("1차 눌림목 지지반등선", f"{row_data['1차_지지반등선']:,}원", f"현재가와 {row_data['지지선_이격(%)']:+.1f}%")
            c3.metric("손절 기준선", f"{row_data['손절기준가']:,}원")
            c4.metric("상승 우위 점수", f"{row_data['상승우위(%)']}%")

        ser = info["close"].reindex(k_recent.index).ffill().dropna()
        if len(ser) >= 2:
            # 1) 코스피 vs 종목 누적 수익률 비교 차트
            k_aligned = k_recent.reindex(ser.index)
            comp_df = pd.DataFrame(
                {
                    "코스피(기준 %)": (k_aligned / k_aligned.iloc[0] - 1) * 100,
                    f"{selected_stock} (%)": (ser / ser.iloc[0] - 1) * 100,
                }
            )
            st.line_chart(comp_df, height=260)

            # 2) 종목 주가 vs 1차 지지반등선 vs 손절선 차트
            support_df = pd.DataFrame(
                {
                    f"{selected_stock} 주가": ser,
                    "1차 지지반등선": info["support"],
                    "손절 기준선": info["stop"],
                },
                index=ser.index,
            )
            st.line_chart(support_df, height=260)

    st.subheader("3. 상승 우위 · 눌림목 대장주 TOP 20")
    st.dataframe(df_stocks.head(20), use_container_width=True, hide_index=True)
    st.caption("※ '상승우위(%)'는 과거 60거래일 상대강도·방어력·수급·눌림목 지지선 근접도를 수치화한 참고 지표이며, 미래 수익을 보장하지 않습니다.")


else:
    st.markdown(
        "**224일선 스윙**은 ① 224일선(1년선) 아래에서 오래 횡보하다 ② 거래량을 동반한 양봉으로 "
        "224일선을 탈출한 종목만 남기고, 그 자리를 **돌파 초입**(박스권까지 강하게 뚫는 첫 자리)과 "
        "**눌림목 지지**(거래량·변동폭이 줄며 224일선 위에서 버티는 자리)로 나눠 보여줍니다."
    )

    with st.expander("⚙️ 스캔 조건 조정 (기본값은 실전용으로 설정됨)", expanded=False):
        r1c1, r1c2, r1c3 = st.columns(3)
        swing_limit = r1c1.selectbox("스캔 대상 (시가총액 상위)", [100, 150, 200], index=1, key="sw_limit")
        swing_window = r1c2.slider("돌파 인정 기간 (거래일)", 5, 30, 20, 1, key="sw_window")
        below_ratio_pct = r1c3.slider("224일선 아래 체류 비율 (돌파 전 60일)", 30, 90, 50, 5, key="sw_below", format="%d%%")

        r2c1, r2c2, r2c3 = st.columns(3)
        swing_vol = r2c1.slider("돌파 거래량 배수 (20일 평균 대비)", 1.2, 3.0, 1.5, 0.1, key="sw_vol")
        swing_ext = r2c2.slider("과열 제외 (224선 대비 +%)", 20, 60, 35, 5, key="sw_ext", format="+%d%%")
        min_value_label = r2c3.selectbox(
            "최소 20일 평균 거래대금",
            ["5억 이상", "20억 이상", "50억 이상", "제한 없음"],
            index=1,
            key="sw_value",
        )

        r3c1, r3c2 = st.columns(2)
        min_marcap_label = r3c1.selectbox(
            "최소 시가총액 (초소형주 제외)",
            ["1,000억 이상", "3,000억 이상", "5,000억 이상", "제한 없음"],
            index=1,
            key="sw_marcap",
        )
        r3c2.caption(
            "수급(외국인·기관) 데이터는 지연·차단 위험이 있어 넣지 않았습니다. "
            "가격·거래량·시가총액만으로 100% 동작합니다."
        )

    _value_map = {"5억 이상": 5e8, "20억 이상": 2e9, "50억 이상": 5e9, "제한 없음": 0.0}
    _marcap_map = {"1,000억 이상": 1e11, "3,000억 이상": 3e11, "5,000억 이상": 5e11, "제한 없음": 0.0}

    if st.button("🔄 새로고침 (강제 재스캔)", width="stretch", key="sw_refresh"):
        st.cache_data.clear()
        _DAILY_CACHE.clear()

    with st.spinner("224일선 돌파 초입·눌림목 타점을 찾는 중입니다 (첫 실행 20~40초, 이후 캐시)..."):
        swing_info, df_swing = run_swing_scan(
            universe_limit=swing_limit,
            breakout_window=swing_window,
            min_below_ratio=below_ratio_pct / 100.0,
            vol_mult=swing_vol,
            max_ext_pct=float(swing_ext),
            min_marcap=_marcap_map[min_marcap_label],
            min_value=_value_map[min_value_label],
        )

    asof = swing_info.get("asof") or "-"
    intraday_note = " · 장중이라 당일 봉은 잠정치(예상 거래량 환산)" if swing_info.get("intraday") else ""
    failed = int(swing_info.get("failed") or 0)
    failed_note = f" · 수집 실패 {failed}종목" if failed else ""
    st.caption(
        f"※ 일봉 기준일: {asof}{intraday_note} · 스캔 {swing_info.get('scanned', 0)}종목"
        f"{failed_note} · 계산 {swing_info.get('elapsed', 0):.0f}초"
    )

    if swing_info.get("error"):
        st.error(f"데이터를 불러오지 못했습니다: {swing_info['error']}")
        st.stop()

    if df_swing.empty:
        st.info(
            "**오늘은 두 기법의 교집합 조건을 모두 만족하는 종목이 없습니다.**\n\n"
            "이런 날은 억지로 종목을 고르지 않는 것도 기법의 일부입니다. 아래처럼 기준을 조금 풀어 다시 볼 수 있어요.\n"
            "- **돌파 인정 기간**을 20 → 30거래일로 늘리기 (한 달 전 돌파 후 눌리는 종목까지)\n"
            "- **돌파 거래량 배수**를 1.5 → 1.2배로 낮추기\n"
            "- **224일선 아래 체류 비율**을 50% → 30%로 낮추기\n"
            "- **스캔 대상**을 200종목으로 넓히기 (위 ⚙️ 스캔 조건 조정)"
        )
    else:
        n_break = int((df_swing["타점유형"] == "돌파 초입").sum())
        n_pull = int((df_swing["타점유형"] == "눌림목 지지").sum())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("포착 종목", f"{len(df_swing)}개")
        k2.metric("돌파 초입형", f"{n_break}개")
        k3.metric("눌림목 지지형", f"{n_pull}개")
        k4.metric("일봉 기준일", asof)

        # 모바일에서 읽기 쉽게 단위까지 붙여 문자열로 보여줍니다(정렬·차트는 원본 숫자 사용)
        df_view = pd.DataFrame(
            {
                "순번": df_swing["순번"].astype(int),
                "타점유형": df_swing["타점유형"],
                "종목명": df_swing["종목명"],
                "종목코드": df_swing["종목코드"],
                "현재가": df_swing["현재가"].map(lambda v: f"{int(v):,}"),
                "224선 대비": df_swing["224선이격(%)"].map(lambda v: f"{v:+.1f}%"),
                "경과": df_swing["경과일"].map(lambda v: f"{int(v)}일"),
                "이평": df_swing["이평배열"],
                "거래량감소": df_swing["거래량감소(%)"].map(lambda v: "0%" if int(v) == 0 else f"-{int(v)}%"),
                "코스피 대비": df_swing["상대강도(%p)"].map(lambda v: "—" if pd.isna(v) else f"{v:+.1f}%p"),
                "점수": df_swing["점수"].map(lambda v: f"{int(v)}점"),
                "사유": df_swing["사유"],
            }
        )
        st.dataframe(df_view, hide_index=True, width="stretch")
        st.caption("※ '코스피 대비'는 최근 10거래일 수익률에서 코스피 수익률을 뺀 값(%p)입니다. 위에서부터 돌파 초입형 → 눌림목 지지형 순, 같은 유형은 점수 순입니다.")

        st.markdown("##### 🔍 종목별 선정 사유와 224일선 차트")
        pick = st.selectbox(
            "종목 선택",
            df_swing["종목명"].tolist(),
            format_func=lambda n: n,
            key="sw_pick",
        )
        picked = df_swing[df_swing["종목명"] == pick].iloc[0]

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("현재가", f"{int(picked['현재가']):,}원", f"224선 {int(picked['224일선']):,}원")
        p2.metric("224선 이격", f"{picked['224선이격(%)']:+.1f}%", picked["이평배열"])
        p3.metric("돌파 후 경과", f"{int(picked['경과일'])}거래일", picked["타점유형"])
        rs_txt = "—" if pd.isna(picked["상대강도(%p)"]) else f"{picked['상대강도(%p)']:+.1f}%p"
        p4.metric("코스피 대비(10일)", rs_txt, f"20일 거래대금 {int(picked['20일평균거래대금(억)']):,}억")

        st.markdown(f"**{picked['타점유형']}** · {picked['사유']}")

        pk_frame = _fetch_daily_ohlcv(str(picked["종목코드"]))
        if not pk_frame.empty:
            chart_df = _swing_chart_frame(pk_frame, bars=260)
            if len(chart_df) >= 2:
                st.line_chart(chart_df, height=300)

        st.caption(
            "※ 점수는 224선 이격도·상대강도·이평 배열·거래량·전고점 돌파를 합산한 정렬용 참고 지표입니다. "
            "기법의 핵심은 '224일선 아래에서 오래 버틴 뒤 거래량과 함께 탈출한 첫 자리'이므로, "
            "돌파 봉의 종가(224일선)를 이탈하면 손절 기준으로 삼습니다. 매매 판단과 책임은 본인에게 있습니다."
        )
