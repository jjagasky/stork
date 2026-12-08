"""
모바일 & PC 겸용 실시간 '코스피 대비 주도 섹터 & 눌림목 지지선 스캐너' Streamlit 웹앱
로컬 테스트 실행:
    pip install -r requirements.txt
    streamlit run app.py
무료 클라우드 배포:
    GitHub에 app.py + requirements.txt 업로드 -> share.streamlit.io 연결 -> 폰 Chrome '홈 화면에 추가'
"""

from datetime import datetime, time as dtime, timedelta
import FinanceDataReader as fdr
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="코스피 주도 섹터 · 눌림목 스캐너",
    page_icon="📈",
    layout="wide",
)

st.title("📈 코스피 대비 주도 섹터 · 눌림목 스캐너")
st.caption("지수보다 강한 주도 섹터와 눌림목 지지반등선, 5대 조건 기반 상승 우위 점수를 실시간으로 계산합니다.")


def is_market_hours_now() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    return dtime(9, 0) <= now.time() <= dtime(15, 25)


@st.cache_data(ttl=300, show_spinner=False)
def run_scan(universe_limit: int = 150, min_stocks_per_sector: int = 2):
    end_date = datetime.today()
    start_date = end_date - timedelta(days=120)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    kospi = fdr.DataReader("KS11", start_str, end_str)["Close"].dropna()
    k_recent = kospi.iloc[-60:]

    peak_idx = k_recent.idxmax()
    after_peak = k_recent.loc[peak_idx:]
    trough_idx = after_peak.idxmin()

    k_peak = float(k_recent.loc[peak_idx])
    k_trough = float(k_recent.loc[trough_idx])
    k_now = float(k_recent.iloc[-1])
    k_prev = float(k_recent.iloc[-2])

    k_3m_pct = (k_now / float(k_recent.iloc[0]) - 1) * 100
    k_today_pct = (k_now / k_prev - 1) * 100
    k_drop_pct = (k_trough / k_peak - 1) * 100
    k_rebound_pct = (k_now / k_trough - 1) * 100
    k_recovery_pct = (k_now / k_peak) * 100

    market_info = {
        "peak_date": peak_idx.strftime("%m/%d"),
        "trough_date": trough_idx.strftime("%m/%d"),
        "now_date": k_recent.index[-1].strftime("%m/%d"),
        "k_peak": k_peak,
        "k_trough": k_trough,
        "k_now": k_now,
        "k_3m_pct": k_3m_pct,
        "k_today_pct": k_today_pct,
        "k_drop_pct": k_drop_pct,
        "k_rebound_pct": k_rebound_pct,
        "k_recovery_pct": k_recovery_pct,
    }

    krx_desc = fdr.StockListing("KRX-DESC")
    krx_marcap = fdr.StockListing("KRX")
    merged = pd.merge(
        krx_marcap[["Code", "Name", "Marcap", "Market"]],
        krx_desc[["Code", "Sector", "Industry"]],
        on="Code",
        how="left",
    )
    merged["Sector"] = merged["Sector"].fillna(merged["Industry"]).fillna("기타")
    merged = merged.sort_values(by="Marcap", ascending=False).head(universe_limit)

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
            df = fdr.DataReader(code, start_str, end_str)
            if df is None or len(df) < 60:
                continue
            if peak_idx not in df.index or trough_idx not in df.index:
                continue

            close_60 = df["Close"].iloc[-60:]
            s_start = float(close_60.iloc[0])
            s_peak = float(df.loc[peak_idx, "Close"])
            s_trough = float(df.loc[trough_idx, "Close"])
            s_now = float(close_60.iloc[-1])
            s_prev = float(close_60.iloc[-2])

            # 1) 지수 대비 강도 (%p): 3개월 누적 격차 & 오늘 당일 격차
            s_3m_pct = (s_now / s_start - 1) * 100
            vs_kospi_3m = s_3m_pct - k_3m_pct

            s_today_pct = (s_now / s_prev - 1) * 100
            vs_kospi_today = s_today_pct - k_today_pct

            # 2) 하락 방어 & 반등 탄력
            s_drop_pct = (s_trough / s_peak - 1) * 100
            drop_defense_alpha = s_drop_pct - k_drop_pct

            s_rebound_pct = (s_now / s_trough - 1) * 100
            rebound_alpha = s_rebound_pct - k_rebound_pct

            # 3) 전고점 회복률 & 선행 돌파 여부
            s_high_60 = float(close_60.max())
            s_recovery_pct = (s_now / s_high_60) * 100
            is_pre_recovered = 1 if s_recovery_pct >= 98.0 else 0

            # 4) 장중 보정 거래대금 수급 강도
            amount = df["Close"] * df["Volume"]
            amount_calc = amount.iloc[:-1] if (intraday and len(amount) > 21) else amount
            vol_5d = float(amount_calc.iloc[-5:].mean())
            vol_20d = float(amount_calc.iloc[-20:].mean())
            vol_surge = (vol_5d / vol_20d) if vol_20d > 0 else 1.0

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
        return market_info, pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float), {}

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
    st.warning("조건에 맞는 데이터를 불러오지 못했습니다. 잠시 후 새로고침해 주세요.")
    st.stop()

# 1. 코스피 현황 요약 카드
m1, m2, m3 = st.columns(3)
m1.metric("코스피 현재가", f"{market_info['k_now']:,.1f}", f"오늘 {market_info['k_today_pct']:+.2f}% (3개월 {market_info['k_3m_pct']:+.1f}%)")
m2.metric(f"최근 하락폭 ({market_info['peak_date']}→{market_info['trough_date']})", f"{market_info['k_drop_pct']:.2f}%", f"저점대비 +{market_info['k_rebound_pct']:.2f}%")
m3.metric("코스피 고점 회복률", f"{market_info['k_recovery_pct']:.1f}%")

st.subheader("1. 지수보다 강한 차기 주도 섹터 TOP 10")
st.dataframe(df_sector.head(10), use_container_width=True, hide_index=True)

st.subheader("2. 개별 종목 지수 비교 & 눌림목 지지반등선 차트")
col_s1, col_s2 = st.columns(2)
with col_s1:
    selected_sector = st.selectbox("섹터 선택", df_sector["섹터"].head(15).tolist())
sector_stock_list = df_stocks[df_stocks["섹터"] == selected_sector]["종목명"].tolist()
with col_s2:
    selected_stock = st.selectbox("종목 선택 (지지선 상세 보기)", sector_stock_list)

if selected_stock and selected_stock in price_series_map:
    info = price_series_map[selected_stock]
    row_data = df_stocks[df_stocks["종목명"] == selected_stock].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("지수대비 강도(3M)", f"{row_data['지수대비_3M(%p)']:+.1f}%p", f"오늘 {row_data['지수대비_오늘(%p)']:+.2f}%p")
    c2.metric("1차 눌림목 지지반등선", f"{row_data['1차_지지반등선']:,}원", f"현재가와 {row_data['지지선_이격(%)']:+.1f}%")
    c3.metric("손절 기준선", f"{row_data['손절기준가']:,}원")
    c4.metric("상승 우위 점수", f"{row_data['상승우위(%)']}%")

    ser = info["close"].reindex(k_recent.index).ffill()
    # 1) 코스피 vs 종목 누적 수익률 비교 차트
    comp_df = pd.DataFrame(
        {
            "코스피(기준 %)": (k_recent / k_recent.iloc[0] - 1) * 100,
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
        index=k_recent.index,
    )
    st.line_chart(support_df, height=260)

st.subheader("3. 상승 우위 · 눌림목 대장주 TOP 20")
st.dataframe(df_stocks.head(20), use_container_width=True, hide_index=True)
st.caption("※ '상승우위(%)'는 과거 60거래일 상대강도·방어력·수급·눌림목 지지선 근접도를 수치화한 참고 지표이며, 미래 수익을 보장하지 않습니다.")