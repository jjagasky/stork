"""
모바일 & PC 겸용 실시간 '코스피 대비 주도 섹터 & 눌림목 지지선 스캐너' Streamlit 웹앱
로컬 테스트 실행:
    pip install -r requirements.txt
    streamlit run app.py
무료 클라우드 배포:
    GitHub에 app.py + requirements.txt 업로드 -> share.streamlit.io 연결 -> 폰 Chrome '홈 화면에 추가'
"""

import json
import urllib.request
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

import FinanceDataReader as fdr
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

st.set_page_config(
    page_title="코스피 주도 섹터 · 눌림목 스캐너",
    page_icon="📈",
    layout="wide",
)

st.title("📈 코스피 대비 주도 섹터 · 눌림목 스캐너")
st.caption("지수보다 강한 주도 섹터와 눌림목 지지반등선, 5대 조건 기반 상승 우위 점수를 실시간으로 계산합니다.")


def now_kst() -> datetime:
    """한국시간(Asia/Seoul) 기준 현재 시각"""
    return datetime.now(KST)


def is_market_hours_now() -> bool:
    now = now_kst()
    if now.weekday() >= 5:
        return False
    return dtime(9, 0) <= now.time() <= dtime(15, 25)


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


# ===== UI =====
# 상단 컨트롤
col_a, col_b, col_c = st.columns([2, 2, 1])
with col_a:
    universe_limit = st.selectbox("스캔 대상 (시가총액 상위)", [100, 150, 200], index=1)
with col_b:
    min_stocks = st.selectbox("섹터 최소 종목 수", [2, 3, 4], index=0)
with col_c:
    st.write("")
    if st.button("🔄 새로고침", use_container_width=True):
        st.cache_data.clear()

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
