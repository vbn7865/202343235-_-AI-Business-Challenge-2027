import base64
import math
import os
import unicodedata
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ==============================================================================
# 1. 페이지 기본 설정
# ==============================================================================
st.set_page_config(
    page_title="동네미리보기 | 부울경 2030 주거·생활 탐색",
    page_icon="🏠",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ==========================================
# 비밀번호 인증
# ==========================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("서비스 접속 인증")
    password = st.text_input("비밀번호를 입력해 주세요.", type="password")

    if st.button("접속하기"):
        if password == st.secrets["APP_PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")

    st.stop()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 2. 파일 탐색 및 데이터 로드 유틸리티 (한글 NFC/NFD 및 파일명 자동 호환)
# ==============================================================================
def find_existing_file(candidates: List[str]) -> Optional[str]:
    search_dirs = [
        BASE_DIR,
        os.getcwd(),
        os.path.join(BASE_DIR, "assets"),
        os.path.join(BASE_DIR, "processed_data"),
    ]
    norm_candidates = [unicodedata.normalize("NFC", c.strip()) for c in candidates]

    for directory in search_dirs:
        if not os.path.isdir(directory):
            continue
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        norm_map = {unicodedata.normalize("NFC", e): os.path.join(directory, e) for e in entries}
        for cand in norm_candidates:
            if cand in norm_map and os.path.isfile(norm_map[cand]):
                return norm_map[cand]
    return None


@st.cache_data(show_spinner=False)
def load_image_base64(candidates: List[str]) -> Optional[str]:
    path = find_existing_file(candidates)
    if not path:
        return None
    try:
        with open(path, "rb") as fp:
            encoded = base64.b64encode(fp.read()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    master_path = find_existing_file([
        "dong_master_bug (1).csv",
        "dong_master_bug.csv",
        "dong_master_bug(1).csv",
    ])
    if not master_path:
        raise FileNotFoundError(
            "마스터 데이터 파일('dong_master_bug (1).csv' 또는 'dong_master_bug.csv')을 찾을 수 없습니다."
        )

    park_path = find_existing_file([
        "clean_park_bug.csv",
        "clean_park_bug (1).csv",
    ])

    df_master = pd.read_csv(master_path)
    for col in ["지역키", "시도", "시군구", "법정동"]:
        df_master[col] = df_master[col].astype(str).str.strip()

    if "표시_지역명" not in df_master.columns:
        df_master["표시_지역명"] = df_master["시도"] + " " + df_master["시군구"] + " " + df_master["법정동"]

    if park_path:
        df_park = pd.read_csv(park_path)
        df_park["지역키"] = df_park["지역키"].astype(str).str.strip()
    else:
        df_park = pd.DataFrame(columns=["지역키", "시도", "시군구", "법정동", "공원명", "공원구분", "공원면적"])

    return df_master, df_park


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> Optional[dict]:
    pkl_path = find_existing_file(["housing_nn_bundle.pkl", "housing_nn_bundle (1).pkl"])
    if not pkl_path:
        return None
    try:
        return joblib.load(pkl_path)
    except Exception:
        return None


def render_html(html_str: str) -> None:
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip() != "")
    st.markdown(cleaned, unsafe_allow_html=True)


def bordered_container():
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


# ==============================================================================
# 3. 벡터 라인 아이콘 세트 (크기 및 시인성 강화 SVG)
# ==============================================================================
SVG_ICONS: Dict[str, str] = {
    "transit": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="15" rx="3"/><path d="M4 11h16"/><path d="M8 15h.01"/><path d="M16 15h.01"/><path d="M6 18l-1 3"/><path d="M18 18l1 3"/></svg>',
    "car": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 17h14v-5l-2-5H7l-2 5v5z"/><path d="M3 17h18"/><circle cx="7.5" cy="17.5" r="1.8"/><circle cx="16.5" cy="17.5" r="1.8"/><path d="M5 12h14"/></svg>',
    "bus_lg": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="15" rx="3"/><path d="M4 10h16"/><circle cx="8" cy="14.5" r="1"/><circle cx="16" cy="14.5" r="1"/><path d="M7 18v2"/><path d="M17 18v2"/></svg>',
    "subway_lg": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0284C7" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="2" width="14" height="16" rx="4"/><path d="M5 9h14"/><path d="M12 2v7"/><circle cx="8.5" cy="14" r="1"/><circle cx="15.5" cy="14" r="1"/><path d="M8 18l-2 4"/><path d="M16 18l2 4"/></svg>',
    "park_lg": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22v-7"/><path d="M9 15c-3 0-5-2.2-5-5 0-2.3 1.6-4.3 3.8-4.8C8.5 3.3 10.1 2 12 2s3.5 1.3 4.2 3.2C18.4 5.7 20 7.7 20 10c0 2.8-2 5-5 5H9z"/></svg>',
    "store_lg": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l1.5-5h15L21 9"/><path d="M3 9c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3"/><path d="M5 12v8h14v-8"/><path d="M10 20v-5h4v5"/></svg>',
    "대중형마트": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/><path d="M2 3h3l2.6 12.4a2 2 0 0 0 2 1.6h8.8a2 2 0 0 0 2-1.6L22 7H6"/></svg>',
    "동네슈퍼": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M6 10l3-6"/><path d="M18 10l-3-6"/><path d="M3 10h18l-1.8 9.4a2 2 0 0 1-2 1.6H6.8a2 2 0 0 1-2-1.6L3 10z"/><path d="M10 14v3"/><path d="M14 14v3"/></svg>',
    "편의점": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l1.5-5h15L21 9"/><path d="M3 9c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3"/><path d="M5 12v8h14v-8"/><path d="M10 20v-5h4v5"/></svg>',
    "종합_일반병원": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M12 7v6"/><path d="M9 10h6"/><path d="M9 21v-4h6v4"/></svg>',
    "일상병원_의원": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3"/><path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4"/><circle cx="20" cy="10" r="2"/></svg>',
    "약국": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/></svg>',
    "헬스_필라테스": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M6.5 6.5v11"/><path d="M17.5 6.5v11"/><path d="M3.5 9v6"/><path d="M20.5 9v6"/><path d="M6.5 12h11"/></svg>',
    "미용실": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M20 4 8.12 15.88"/><path d="M14.47 14.48 20 20"/><path d="M8.12 8.12 12 12"/></svg>',
    "세탁_빨래방": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="2" width="16" height="20" rx="2"/><circle cx="12" cy="13" r="5"/><path d="M8 6h.01"/><path d="M11 6h.01"/><path d="M9.5 13c1-1.2 2-1.2 2.5 0s1.5 1.2 2.5 0"/></svg>',
    "일상식당": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 3v7a3 3 0 0 0 3 3v8"/><path d="M7 3v7"/><path d="M10 3v7a3 3 0 0 1-3 3"/><path d="M16 3v18"/><path d="M16 3c2.5 0 4 2.5 4 6h-4"/></svg>',
    "카페_베이커리": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v7a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4V8z"/><path d="M6 2v3"/><path d="M10 2v3"/><path d="M14 2v3"/></svg>',
    "sparkle": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/><path d="M19 16l.9 2.1L22 19l-2.1.9L19 22l-.9-2.1L16 19l2.1-.9L19 16z"/></svg>',
}

COMMERCE_DISPLAY_LIST: List[Tuple[str, str]] = [
    ("대중형마트", "대중형마트"),
    ("동네슈퍼", "동네슈퍼"),
    ("편의점", "편의점"),
    ("종합_일반병원", "종합·일반병원"),
    ("일상병원_의원", "일상병원·의원"),
    ("약국", "약국"),
    ("헬스_필라테스", "헬스·필라테스"),
    ("미용실", "미용실"),
    ("세탁_빨래방", "세탁·빨래방"),
    ("일상식당", "일상식당"),
    ("카페_베이커리", "카페·베이커리"),
]


# ==============================================================================
# 4. 글로벌 CSS 디자인 시스템
# ==============================================================================
def inject_custom_css() -> None:
    render_html(
        """
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        :root {
            color-scheme: light !important;
        }
        html, body, [class*="css"] {
            font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, 'Noto Sans KR', sans-serif;
            color: #1E293B;
        }
        .stApp {
            background-color: #F4F9F9 !important;
            color: #1E293B !important;
        }
        .block-container {
            max-width: 860px !important;
            padding-top: 1.8rem !important;
            padding-bottom: 4rem !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        /* 드롭다운 및 입력 위젯 라이트 테마 고정 */
        label[data-testid="stWidgetLabel"] p {
            color: #334155 !important;
            font-weight: 700 !important;
            font-size: 13.5px !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1.4px solid #CBD5E1 !important;
            border-radius: 12px !important;
        }
        div[data-baseweb="select"] span {
            color: #0F172A !important;
            font-weight: 600 !important;
        }

        /* Streamlit 컨테이너 카드 */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #E2E8F0 !important;
            border-radius: 22px !important;
            padding: 24px 26px !important;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.input-section-marker) {
            border: 1.5px solid #CCFBF1 !important;
            box-shadow: 0 8px 24px rgba(13, 148, 136, 0.06) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.ai-section-marker) {
            background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%) !important;
            border: 2px solid #14B8A6 !important;
            box-shadow: 0 10px 26px rgba(13, 148, 136, 0.11) !important;
        }

        /* 상단 탭 네비게이션 컨테이너 */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.tab-bar-marker) {
            background-color: #E6F4F3 !important;
            border: 1px solid #CCFBF1 !important;
            border-radius: 16px !important;
            padding: 8px 10px !important;
            margin-bottom: 18px !important;
            box-shadow: none !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.tab-bar-marker) div[data-testid="stVerticalBlock"] {
            gap: 0 !important;
        }
        div[data-testid="stElementContainer"]:has(.tab-bar-marker),
        div.element-container:has(.tab-bar-marker) {
            display: none !important;
        }

        /* Expander 스타일 */
        div[data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 13px !important;
        }
        div[data-testid="stExpander"] summary p {
            color: #1E293B !important;
            font-weight: 700 !important;
            font-size: 14px !important;
        }

        /* 상단 브랜드 헤더 (가운데 정렬 & 간결화) */
        .hero-box {
            background: linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #14B8A6 100%);
            border-radius: 22px;
            padding: 28px 28px;
            color: #FFFFFF;
            margin-bottom: 16px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center !important;
            box-shadow: 0 10px 26px rgba(13, 148, 136, 0.16);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #F0FDFA;
            font-size: 12.5px;
            font-weight: 700;
            padding: 4px 14px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        .hero-title {
            font-size: 34px;
            font-weight: 800;
            letter-spacing: -0.8px;
            margin-bottom: 6px;
            color: #FFFFFF;
        }
        .hero-slogan {
            font-size: 17px;
            font-weight: 600;
            color: #CCFBF1;
            margin-bottom: 0;
        }

        /* 입력창 내부 타이포그래피 (군더더기 문구 제거) */
        .input-main-title {
            font-size: 22px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.4px;
            margin-bottom: 14px;
        }
        .step-label-row {
            display: flex;
            align-items: center;
            gap: 9px;
            margin-top: 8px;
            margin-bottom: 10px;
        }
        .step-num-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            border-radius: 50%;
            background: #CCFBF1;
            color: #0F766E;
            font-size: 12.5px;
            font-weight: 800;
        }
        .step-label-title {
            font-size: 16.5px;
            font-weight: 800;
            color: #0F172A;
        }

        /* 이동수단 선택 비주얼 카드 */
        .mode-card {
            border-radius: 14px;
            padding: 14px 12px 11px 12px;
            text-align: center;
            border: 1.8px solid #E2E8F0;
            background: #F8FAFC;
            margin-bottom: 6px;
        }
        .mode-card.active {
            border: 2px solid #0D9488;
            background: #F0FDFA;
            box-shadow: 0 4px 12px rgba(13, 148, 136, 0.10);
        }
        .mode-icon {
            color: #64748B;
            margin-bottom: 4px;
        }
        .mode-card.active .mode-icon {
            color: #0D9488;
        }
        .mode-name {
            font-size: 16px;
            font-weight: 800;
            color: #334155;
        }
        .mode-card.active .mode-name {
            color: #0F766E;
        }

        /* 버튼 스타일 */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.7rem 1.3rem !important;
            font-size: 15.5px !important;
            font-weight: 700 !important;
            box-shadow: 0 5px 14px rgba(13, 148, 136, 0.20) !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 100%) !important;
        }
        div.stButton > button[kind="secondary"] {
            background: #FFFFFF !important;
            color: #334155 !important;
            border: 1.4px solid #CBD5E1 !important;
            border-radius: 11px !important;
            padding: 0.65rem 1.2rem !important;
            font-weight: 700 !important;
            font-size: 14.5px !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #0D9488 !important;
            color: #0F766E !important;
            background: #F0FDFA !important;
        }

        /* 결과 탭 상단 요약 */
        .result-page-header {
            margin-top: 4px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }
        .result-page-title {
            font-size: 25px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.6px;
        }
        .summary-bar {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin-bottom: 20px;
        }
        .summary-chip-card {
            background: #FFFFFF;
            border: 1.5px solid #CCFBF1;
            border-radius: 14px;
            padding: 12px 15px;
        }
        .summary-chip-label {
            font-size: 12px;
            font-weight: 700;
            color: #0D9488;
            margin-bottom: 3px;
        }
        .summary-chip-val {
            font-size: 15px;
            font-weight: 800;
            color: #0F172A;
            word-break: keep-all;
        }

        /* 공통 섹션 카드 */
        .section-card {
            background: #FFFFFF;
            border-radius: 22px;
            padding: 24px 26px;
            margin-bottom: 20px;
            border: 1.5px solid #E2E8F0;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
        }
        .sec-head-between {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 16px;
        }
        .sec-head {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .sec-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: #0D9488;
            color: #FFFFFF;
            font-size: 13px;
            font-weight: 800;
            padding: 4px 11px;
            border-radius: 999px;
        }
        .sec-title {
            font-size: 21px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.4px;
        }
        .sec-pill-meta {
            background: #F0FDFA;
            color: #0F766E;
            border: 1px solid #CCFBF1;
            font-size: 12.5px;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
        }

        /* 01 주거비 카드 (군더더기 설명 제거, 핵심 숫자 집중) */
        .rent-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 12px;
        }
        .rent-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-bottom: 12px;
        }
        .metric-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 18px 18px;
        }
        .metric-box.highlight {
            background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%);
            border: 1.5px solid #99F6E4;
        }
        .metric-label {
            font-size: 14.5px;
            font-weight: 700;
            color: #334155;
            margin-bottom: 8px;
        }
        .metric-label span.small-tag {
            font-size: 12px;
            font-weight: 600;
            color: #0F766E;
            margin-left: 4px;
        }
        .metric-value {
            font-size: 28px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.6px;
        }
        .metric-box.highlight .metric-value {
            color: #0F766E;
            font-size: 30px;
        }
        .metric-value.no-data {
            color: #94A3B8;
            font-size: 21px;
        }
        .type-summary-bar {
            background: #F8FAFC;
            border-radius: 11px;
            padding: 10px 14px;
            font-size: 13px;
            color: #475569;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }
        .warn-banner {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
            padding: 11px 15px;
            border-radius: 11px;
            font-size: 13.5px;
            font-weight: 600;
            margin-bottom: 14px;
        }

        /* 02 이동시간 */
        .travel-hero {
            background: linear-gradient(135deg, #F0FDFA 0%, #E0F2FE 100%);
            border: 1.5px solid #99F6E4;
            border-radius: 18px;
            padding: 24px 22px;
            text-align: center;
            margin-bottom: 12px;
        }
        .travel-route {
            display: inline-block;
            background: #FFFFFF;
            color: #1E293B;
            font-size: 14px;
            font-weight: 700;
            padding: 6px 16px;
            border-radius: 999px;
            border: 1px solid #CCFBF1;
            margin-bottom: 12px;
        }
        .travel-main-row {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            margin-bottom: 6px;
        }
        .travel-icon-circle {
            width: 52px;
            height: 52px;
            border-radius: 50%;
            background: #0D9488;
            color: #FFFFFF;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .travel-time-big {
            font-size: 42px;
            font-weight: 900;
            color: #0F766E;
            letter-spacing: -1px;
        }
        .travel-dist-sub {
            font-size: 14px;
            color: #334155;
            font-weight: 700;
        }
        .travel-notice-box {
            background: #F8FAFC;
            border-left: 4px solid #0D9488;
            border-radius: 10px;
            padding: 11px 15px;
            font-size: 13.3px;
            color: #334155;
            font-weight: 500;
        }

        /* 03 생활 인프라 서브 카드 (제목+아이콘 확대 & 빈 공간 압축) */
        .infra-sub-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }
        .infra-sub-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
        }
        .infra-sub-title-left {
            display: flex;
            align-items: center;
            gap: 11px;
        }
        .infra-header-icon-badge {
            width: 48px;
            height: 48px;
            border-radius: 14px;
            background: #E6FFFA;
            border: 1.5px solid #99F6E4;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .infra-sub-title-txt {
            font-size: 21px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.4px;
        }
        .infra-count-pill {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            color: #0F766E;
            font-size: 13px;
            font-weight: 800;
            padding: 4px 12px;
            border-radius: 999px;
        }

        /* ① 교통 카드 (여백 압축) */
        .transit-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
        }
        .transit-grid-1 {
            display: grid;
            grid-template-columns: minmax(240px, 380px);
        }
        .transit-stat-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 15px 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }
        .transit-left-group {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .transit-icon-box {
            width: 46px;
            height: 46px;
            border-radius: 12px;
            background: #F0FDFA;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .transit-stat-label {
            font-size: 15px;
            color: #1E293B;
            font-weight: 700;
        }
        .transit-stat-num {
            font-size: 24px;
            font-weight: 900;
            color: #0F766E;
            white-space: nowrap;
        }
        .station-inline-box {
            margin-top: 10px;
            background: #FFFFFF;
            border: 1px solid #BAE6FD;
            border-radius: 12px;
            padding: 10px 14px;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .station-tag-pill {
            display: inline-block;
            background: #E0F2FE;
            color: #0369A1;
            font-size: 13.5px;
            font-weight: 800;
            padding: 4px 12px;
            border-radius: 999px;
        }

        /* ② 공원 2열 컴팩트 그리드 (가운데 빈 공간 완벽 제거) */
        .park-scroll-box {
            max-height: 270px;
            overflow-y: auto;
            padding-right: 2px;
        }
        .park-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
        }
        .park-item-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 13px;
            padding: 13px 16px;
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .park-top-row {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .park-name {
            font-size: 15.5px;
            font-weight: 800;
            color: #0F172A;
        }
        .park-type-badge {
            background: #ECFDF5;
            color: #047857;
            font-size: 12px;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
        }
        .park-area-txt {
            font-size: 13.5px;
            color: #475569;
            font-weight: 700;
        }
        .empty-info-box {
            background: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            font-size: 14px;
            color: #64748B;
            font-weight: 600;
        }

        /* ③ 브랜드 2종 & 상권 11종 컴팩트 그리드 */
        .brand-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-bottom: 12px;
        }
        .brand-card {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            border-radius: 14px;
            padding: 13px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .brand-card.present {
            border-color: #2DD4BF;
            background: #FFFFFF;
        }
        .brand-left {
            display: flex;
            align-items: center;
            gap: 11px;
        }
        .brand-logo-img {
            width: 44px;
            height: 44px;
            border-radius: 10px;
            object-fit: contain;
            background: #FFFFFF;
            border: 1px solid #F1F5F9;
            padding: 2px;
        }
        .brand-name-txt {
            font-size: 16px;
            font-weight: 800;
            color: #0F172A;
        }
        .brand-status-yes {
            background: #CCFBF1;
            color: #0F766E;
            font-size: 13.5px;
            font-weight: 800;
            padding: 5px 14px;
            border-radius: 999px;
        }
        .brand-status-no {
            background: #F1F5F9;
            color: #94A3B8;
            font-size: 13.5px;
            font-weight: 700;
            padding: 5px 14px;
            border-radius: 999px;
        }
        .commerce-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
        }
        .comm-item-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 13px;
            padding: 12px 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .comm-item-card.zero {
            background: #F8FAFC;
            opacity: 0.68;
        }
        .comm-left {
            display: flex;
            align-items: center;
            gap: 9px;
        }
        .comm-name {
            font-size: 14px;
            font-weight: 700;
            color: #1E293B;
        }
        .comm-count {
            font-size: 18.5px;
            font-weight: 800;
            color: #0F766E;
            white-space: nowrap;
        }
        .comm-item-card.zero .comm-count {
            color: #94A3B8;
            font-size: 15px;
        }
        .footnote-txt {
            font-size: 11.8px;
            color: #94A3B8;
            margin-top: 10px;
            text-align: right;
        }

        /* 04 AI 가성비 진단 */
        .ai-score-banner {
            background: #FFFFFF;
            border-radius: 16px;
            padding: 20px 22px;
            border: 1.5px solid #E2E8F0;
            margin-top: 10px;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 14px;
        }
        .ai-score-big {
            font-size: 38px;
            font-weight: 900;
            letter-spacing: -1px;
        }
        .ai-grade-pill {
            display: inline-block;
            font-size: 15px;
            font-weight: 800;
            padding: 7px 18px;
            border-radius: 999px;
        }
        .ai-ab-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin-bottom: 12px;
        }
        .ai-ab-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 14px;
            text-align: center;
        }
        .ai-ab-label {
            font-size: 12.5px;
            font-weight: 700;
            color: #64748B;
            margin-bottom: 5px;
        }
        .ai-ab-val {
            font-size: 22px;
            font-weight: 800;
            color: #0F172A;
        }

        /* TOP 3 추천 카드 */
        .top3-card {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 18px;
            margin-top: 8px;
            margin-bottom: 5px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .top3-card.rank1 {
            background: linear-gradient(90deg, #F0FDFA 0%, #FFFFFF 100%);
            border: 2px solid #0D9488;
        }
        .rank-badge {
            display: inline-block;
            font-size: 12px;
            font-weight: 800;
            padding: 3px 10px;
            border-radius: 999px;
            background: #E2E8F0;
            color: #334155;
            margin-right: 9px;
        }
        .top3-card.rank1 .rank-badge {
            background: #0D9488;
            color: #FFFFFF;
        }
        .top3-dong-name {
            font-size: 16.5px;
            font-weight: 800;
            color: #0F172A;
        }
        .top3-score-val {
            font-size: 22px;
            font-weight: 900;
            color: #0F766E;
        }

        @media (max-width: 768px) {
            .summary-bar, .rent-grid-3, .rent-grid-2, .ai-ab-grid, .brand-grid-2, .transit-grid-2, .park-grid {
                grid-template-columns: 1fr;
            }
            .commerce-grid-3 {
                grid-template-columns: repeat(2, 1fr);
            }
            .hero-title {
                font-size: 27px;
            }
            .travel-time-big {
                font-size: 34px;
            }
        }
        </style>
        """
    )


# ==============================================================================
# 5. 수치 포맷팅 및 이동시간·AI 등급 판정 함수
# ==============================================================================
def fmt_money(val: float, suffix: str = "만 원") -> Tuple[str, bool]:
    if pd.isna(val):
        return "정보 없음", True
    fval = float(val)
    if fval.is_integer():
        return f"{int(round(fval)):,}{suffix}", False
    return f"{fval:,.1f}{suffix}", False


def calc_distance_and_time(
    home_row: pd.Series, dest_row: pd.Series, transport_mode: str
) -> Tuple[float, int, bool]:
    lat1, lon1 = math.radians(float(home_row["중심_위도"])), math.radians(float(home_row["중심_경도"]))
    lat2, lon2 = math.radians(float(dest_row["중심_위도"])), math.radians(float(dest_row["중심_경도"]))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    dist_km = 6371.0 * 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))

    is_same_dong = (str(home_row["지역키"]) == str(dest_row["지역키"])) or (dist_km < 0.2)
    if is_same_dong:
        est_min = 10 if transport_mode == "대중교통" else 5
        return dist_km, est_min, True

    if transport_mode == "대중교통":
        est_min = int(round(5.0 + (dist_km / 20.0) * 60.0 + 5.0))
    else:
        est_min = max(1, int(round((dist_km / 30.0) * 60.0)))

    return dist_km, est_min, False


def classify_ai_score(score: float) -> Tuple[str, str, str, str]:
    if score >= 10.0:
        return ("가성비 우수", "#0F766E", "#CCFBF1", "🌟")
    if score <= -10.0:
        return ("인프라 대비 고비용", "#C2410C", "#FFEDD5", "⚠️")
    return ("적정 균형", "#1D4ED8", "#DBEAFE", "⚖️")


# ==============================================================================
# 6. 세션 상태 관리 (탭 전환 시에도 사용자 선택값 영구 보존)
# ==============================================================================
def init_session_state(df_master: pd.DataFrame) -> None:
    sido_order = [s for s in ["부산광역시", "울산광역시", "경상남도"] if s in df_master["시도"].unique()]

    defaults = {
        "has_analyzed": False,
        "active_tab": "input",  # "input" | "result"
        "ai_revealed": False,
        "scroll_to_top": False,
        "sel_home_sido": sido_order[0],
        "sel_home_sgg": "금정구",
        "sel_home_dong": "장전동",
        "sel_dest_sido": sido_order[0],
        "sel_dest_sgg": "부산진구",
        "sel_dest_dong": "부전동",
        "sel_mode": "대중교통",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def switch_tab(tab_name: str) -> None:
    st.session_state.active_tab = tab_name
    st.session_state.scroll_to_top = True


def set_transport_mode(mode: str) -> None:
    st.session_state.sel_mode = mode


def switch_to_recommended_dong(sido: str, sgg: str, dong: str, region_key: str) -> None:
    st.session_state.sel_home_sido = sido
    st.session_state.sel_home_sgg = sgg
    st.session_state.sel_home_dong = dong
    for wk in ("w_home_sido", "w_home_sgg", "w_home_dong"):
        if wk in st.session_state:
            del st.session_state[wk]

    if "analyzed_params" in st.session_state:
        prev = st.session_state.analyzed_params
        st.session_state.analyzed_params = {
            "home_key": region_key,
            "dest_key": prev["dest_key"],
            "transport_mode": prev["transport_mode"],
        }
    st.session_state.has_analyzed = True
    st.session_state.active_tab = "result"
    st.session_state.ai_revealed = False
    st.session_state.scroll_to_top = True


# ==============================================================================
# 7. 화면 렌더링: [탭 1] 동네 조건 입력
# ==============================================================================
def render_input_tab(df_master: pd.DataFrame) -> None:
    sido_list = [s for s in ["부산광역시", "울산광역시", "경상남도"] if s in df_master["시도"].unique()]

    with bordered_container():
        render_html(
            """
            <div class="input-section-marker"></div>
            <div class="input-main-title">어떤 동네를 알아볼까요?</div>
            <div class="step-label-row">
                <span class="step-num-pill">01</span>
                <span class="step-label-title">거주 예정 지역</span>
            </div>
            """
        )

        # 01 거주 예정 지역 (시·도 -> 시·군·구 -> 동)
        hc1, hc2, hc3 = st.columns(3)
        if st.session_state.get("w_home_sido") not in sido_list:
            st.session_state.w_home_sido = (
                st.session_state.sel_home_sido if st.session_state.sel_home_sido in sido_list else sido_list[0]
            )
        with hc1:
            h_sido = st.selectbox("시·도", sido_list, key="w_home_sido")
        st.session_state.sel_home_sido = h_sido

        h_sgg_list = sorted(df_master[df_master["시도"] == h_sido]["시군구"].unique().tolist())
        if st.session_state.get("w_home_sgg") not in h_sgg_list:
            st.session_state.w_home_sgg = (
                st.session_state.sel_home_sgg if st.session_state.sel_home_sgg in h_sgg_list else h_sgg_list[0]
            )
        with hc2:
            h_sgg = st.selectbox("시·군·구", h_sgg_list, key="w_home_sgg")
        st.session_state.sel_home_sgg = h_sgg

        h_dong_list = sorted(
            df_master[(df_master["시도"] == h_sido) & (df_master["시군구"] == h_sgg)]["법정동"].unique().tolist()
        )
        if st.session_state.get("w_home_dong") not in h_dong_list:
            st.session_state.w_home_dong = (
                st.session_state.sel_home_dong if st.session_state.sel_home_dong in h_dong_list else h_dong_list[0]
            )
        with hc3:
            h_dong = st.selectbox("동", h_dong_list, key="w_home_dong")
        st.session_state.sel_home_dong = h_dong

        selected_home_key = f"{h_sido}_{h_sgg}_{h_dong}"

        # 02 주요 이동수단
        render_html(
            """
            <div class="step-label-row" style="margin-top: 18px;">
                <span class="step-num-pill">02</span>
                <span class="step-label-title">주요 이동수단</span>
            </div>
            """
        )

        cur_mode = st.session_state.sel_mode
        mc1, mc2 = st.columns(2)
        with mc1:
            is_pub = cur_mode == "대중교통"
            render_html(
                f"""
                <div class="mode-card {'active' if is_pub else ''}">
                    <div class="mode-icon">{SVG_ICONS['transit']}</div>
                    <div class="mode-name">대중교통</div>
                </div>
                """
            )
            st.button(
                "✓ 대중교통 선택됨" if is_pub else "대중교통 선택",
                key="btn_mode_transit",
                use_container_width=True,
                on_click=set_transport_mode,
                args=("대중교통",),
            )
        with mc2:
            is_car = cur_mode == "자동차"
            render_html(
                f"""
                <div class="mode-card {'active' if is_car else ''}">
                    <div class="mode-icon">{SVG_ICONS['car']}</div>
                    <div class="mode-name">자동차</div>
                </div>
                """
            )
            st.button(
                "✓ 자동차 선택됨" if is_car else "자동차 선택",
                key="btn_mode_car",
                use_container_width=True,
                on_click=set_transport_mode,
                args=("자동차",),
            )

        # 03 자주 방문하는 지역 (시·도 -> 시·군·구 -> 동)
        render_html(
            """
            <div class="step-label-row" style="margin-top: 18px;">
                <span class="step-num-pill">03</span>
                <span class="step-label-title">자주 방문하는 지역</span>
            </div>
            """
        )

        dc1, dc2, dc3 = st.columns(3)
        if st.session_state.get("w_dest_sido") not in sido_list:
            st.session_state.w_dest_sido = (
                st.session_state.sel_dest_sido if st.session_state.sel_dest_sido in sido_list else sido_list[0]
            )
        with dc1:
            d_sido = st.selectbox("방문지 시·도", sido_list, key="w_dest_sido")
        st.session_state.sel_dest_sido = d_sido

        d_sgg_list = sorted(df_master[df_master["시도"] == d_sido]["시군구"].unique().tolist())
        if st.session_state.get("w_dest_sgg") not in d_sgg_list:
            st.session_state.w_dest_sgg = (
                st.session_state.sel_dest_sgg if st.session_state.sel_dest_sgg in d_sgg_list else d_sgg_list[0]
            )
        with dc2:
            d_sgg = st.selectbox("방문지 시·군·구", d_sgg_list, key="w_dest_sgg")
        st.session_state.sel_dest_sgg = d_sgg

        d_dong_list = sorted(
            df_master[(df_master["시도"] == d_sido) & (df_master["시군구"] == d_sgg)]["법정동"].unique().tolist()
        )
        if st.session_state.get("w_dest_dong") not in d_dong_list:
            st.session_state.w_dest_dong = (
                st.session_state.sel_dest_dong if st.session_state.sel_dest_dong in d_dong_list else d_dong_list[0]
            )
        with dc3:
            d_dong = st.selectbox("방문지 동", d_dong_list, key="w_dest_dong")
        st.session_state.sel_dest_dong = d_dong

        selected_dest_key = f"{d_sido}_{d_sgg}_{d_dong}"

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        if st.button("분석하기", type="primary", use_container_width=True):
            st.session_state.analyzed_params = {
                "home_key": selected_home_key,
                "dest_key": selected_dest_key,
                "transport_mode": st.session_state.sel_mode,
            }
            st.session_state.has_analyzed = True
            st.session_state.ai_revealed = False
            st.session_state.active_tab = "result"
            st.session_state.scroll_to_top = True
            st.rerun()


# ==============================================================================
# 8. 화면 렌더링: [탭 2] 분석 결과 전용 탭
# ==============================================================================
def render_result_tab(
    df_master: pd.DataFrame,
    df_park: pd.DataFrame,
    daiso_img_uri: Optional[str],
    olive_img_uri: Optional[str],
    park_img_uri: Optional[str],
) -> None:
    params = st.session_state.analyzed_params
    home_row = df_master[df_master["지역키"] == params["home_key"]].iloc[0]
    dest_row = df_master[df_master["지역키"] == params["dest_key"]].iloc[0]
    mode_used = params["transport_mode"]

    home_display = str(home_row["표시_지역명"])
    dest_display = str(dest_row["표시_지역명"])

    # [결과 탭 상단] 제목 및 선택 조건 요약 카드
    render_html(
        f"""
        <div class="result-page-header">
            <div class="result-page-title">우리 동네, 살기 괜찮을까?</div>
        </div>
        <div class="summary-bar">
            <div class="summary-chip-card">
                <div class="summary-chip-label">거주 예정 동</div>
                <div class="summary-chip-val">{home_display}</div>
            </div>
            <div class="summary-chip-card">
                <div class="summary-chip-label">방문 예정 동</div>
                <div class="summary-chip-val">{dest_display}</div>
            </div>
            <div class="summary-chip-card">
                <div class="summary-chip-label">이동수단</div>
                <div class="summary-chip-val">{'🚌 대중교통' if mode_used == '대중교통' else '🚗 자동차'}</div>
            </div>
        </div>
        """
    )

    # --------------------------------------------------------------------------
    # [도출 결과 01] 우리 동네 주거비
    # --------------------------------------------------------------------------
    has_rent_data = int(home_row["실거래_보유_여부"]) == 1 and pd.notna(home_row["전체_거래건수"])

    dep_txt, dep_na = fmt_money(home_row.get("월세매물_평균보증금", np.nan))
    mon_txt, mon_na = fmt_money(home_row.get("월세매물_평균월세", np.nan))
    age_txt, age_na = (
        (f"{float(home_row['평균_건물연식']):.1f}년", False)
        if pd.notna(home_row.get("평균_건물연식", np.nan))
        else ("정보 없음", True)
    )
    avg_conv_txt, avg_conv_na = fmt_money(home_row.get("평균_환산월주거비", np.nan))
    med_conv_txt, med_conv_na = fmt_money(home_row.get("중위_환산월주거비", np.nan))

    rent_notice_html = ""
    if not has_rent_data:
        rent_notice_html = """
        <div class="warn-banner">
            최근 1년 소형 주택 전월세 실거래 데이터가 없는 동입니다.
        </div>
        """
    elif dep_na and pd.notna(home_row.get("전세매물_평균보증금", np.nan)):
        jeonse_only_dep, _ = fmt_money(home_row["전세매물_평균보증금"])
        rent_notice_html = f"""
        <div class="warn-banner">
            최근 1년 월세 거래 없이 전세 계약(평균 보증금 {jeonse_only_dep})만 등록된 동입니다.
        </div>
        """

    tx_pill = f"60㎡ 이하 · 실거래 {int(home_row['전체_거래건수']):,}건" if has_rent_data else "60㎡ 이하 소형 주택"

    render_html(
        f"""
        <div class="section-card">
            <div class="sec-head-between">
                <div class="sec-head">
                    <span class="sec-num">01</span>
                    <span class="sec-title">우리 동네 주거비는 어느 정도일까?</span>
                </div>
                <span class="sec-pill-meta">{tx_pill}</span>
            </div>
            {rent_notice_html}

            <div class="rent-grid-3">
                <div class="metric-box">
                    <div class="metric-label">평균 보증금</div>
                    <div class="metric-value {'no-data' if dep_na else ''}">{dep_txt}</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">평균 월세</div>
                    <div class="metric-value {'no-data' if mon_na else ''}">{mon_txt}</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">평균 건물 연식</div>
                    <div class="metric-value {'no-data' if age_na else ''}">{age_txt}</div>
                </div>
            </div>

            <div class="rent-grid-2">
                <div class="metric-box highlight">
                    <div class="metric-label">
                        평균 환산 월주거비<span class="small-tag">(보증금 월 환산 + 명목 월세)</span>
                    </div>
                    <div class="metric-value {'no-data' if avg_conv_na else ''}">{avg_conv_txt}</div>
                </div>
                <div class="metric-box highlight">
                    <div class="metric-label">
                        중위 환산 월주거비<span class="small-tag">(보증금 월 환산 + 명목 월세)</span>
                    </div>
                    <div class="metric-value {'no-data' if med_conv_na else ''}">{med_conv_txt}</div>
                </div>
            </div>

            <div class="type-summary-bar">
                <span>대상 주택 유형: 단독·다가구 · 연립·다세대 · 오피스텔</span>
            </div>
        </div>
        """
    )

    # --------------------------------------------------------------------------
    # [도출 결과 02] 자주 방문하는 지역까지 이동시간
    # --------------------------------------------------------------------------
    dist_km, est_min, is_same_dong = calc_distance_and_time(home_row, dest_row, mode_used)
    mode_svg = SVG_ICONS["transit"] if mode_used == "대중교통" else SVG_ICONS["car"]
    dist_caption = "같은 동 내 이동" if is_same_dong else f"직선거리 약 {dist_km:.1f}km"

    if mode_used == "대중교통":
        caution_msg = "대중교통 운행 간격 및 환승 대기시간에 따라 실제 이동시간은 약 5분 이상 차이가 발생할 수 있습니다."
    else:
        caution_msg = "출퇴근 시간대 및 도로 혼잡 상황에 따라 실제 이동시간은 달라질 수 있습니다."

    render_html(
        f"""
        <div class="section-card">
            <div class="sec-head-between">
                <div class="sec-head">
                    <span class="sec-num">02</span>
                    <span class="sec-title">자주 방문하는 곳까지 얼마나 걸릴까?</span>
                </div>
                <span class="sec-pill-meta">{mode_used} 기준</span>
            </div>

            <div class="travel-hero">
                <div class="travel-route">{home_display} &nbsp;➜&nbsp; {dest_display}</div>
                <div class="travel-main-row">
                    <span class="travel-icon-circle">{mode_svg}</span>
                    <span class="travel-time-big">약 {est_min}분</span>
                </div>
                <div class="travel-dist-sub">{dist_caption}</div>
            </div>

            <div class="travel-notice-box">
                • {caution_msg}
            </div>
        </div>
        """
    )

    # --------------------------------------------------------------------------
    # [도출 결과 03] 우리 동네 생활 인프라 (제목·아이콘 확대 및 여백 압축)
    # --------------------------------------------------------------------------
    # ① 교통 정보
    bus_cnt = int(home_row["버스정류장_수"])
    show_subway = int(home_row["지하철_표시대상_여부"]) == 1
    sub_cnt = int(home_row["지하철역_수"])
    station_names_raw = str(home_row.get("보유_지하철역명", "-")).strip()

    subway_card_html = ""
    station_detail_html = ""
    if show_subway:
        subway_card_html = f"""
        <div class="transit-stat-card">
            <div class="transit-left-group">
                <div class="transit-icon-box" style="background:#E0F2FE;">{SVG_ICONS['subway_lg']}</div>
                <span class="transit-stat-label">동 내 지하철역</span>
            </div>
            <span class="transit-stat-num" style="color:#0284C7;">{sub_cnt:,}개</span>
        </div>
        """
        if sub_cnt > 0 and station_names_raw and station_names_raw != "-":
            st_pills = "".join(
                f'<span class="station-tag-pill">🚇 {s.strip()}역</span>'
                if not s.strip().endswith("역")
                else f'<span class="station-tag-pill">🚇 {s.strip()}</span>'
                for s in station_names_raw.split(",")
                if s.strip()
            )
            station_detail_html = f"""
            <div class="station-inline-box">
                <span style="font-size:13px; font-weight:800; color:#0369A1; margin-right:4px;">역 이름</span>
                {st_pills}
            </div>
            """

    transit_grid_cls = "transit-grid-2" if show_subway else "transit-grid-1"

    # ② 공원 정보 (2열 컴팩트 카드 배치로 가운데 빈 공간 제거)
    park_title_icon = (
        f'<img src="{park_img_uri}" style="width:32px; height:32px; object-fit:contain;" alt="공원"/>'
        if park_img_uri
        else SVG_ICONS["park_lg"]
    )
    dong_parks = df_park[df_park["지역키"] == params["home_key"]].copy()
    if "공원면적" in dong_parks.columns:
        dong_parks = dong_parks.sort_values("공원면적", ascending=False)

    park_count_pill = f'<span class="infra-count-pill">총 {len(dong_parks)}곳</span>' if len(dong_parks) > 0 else ""

    if len(dong_parks) > 0:
        park_items = []
        for _, prow in dong_parks.iterrows():
            p_name = str(prow["공원명"]) if pd.notna(prow.get("공원명")) else "이름 정보 없음"
            p_type = str(prow["공원구분"]) if pd.notna(prow.get("공원구분")) else "공원"
            raw_p_area = prow.get("공원면적", np.nan)
            p_area_str = (
                f"{float(raw_p_area):,.0f}㎡"
                if pd.notna(raw_p_area) and float(raw_p_area) > 0
                else "면적 정보 없음"
            )
            park_items.append(
                f"""
                <div class="park-item-card">
                    <div class="park-top-row">
                        <span class="park-name">{p_name}</span>
                        <span class="park-type-badge">{p_type}</span>
                    </div>
                    <div class="park-area-txt">면적 {p_area_str}</div>
                </div>
                """
            )
        park_body_html = f"""
        <div class="park-scroll-box">
            <div class="park-grid">
                {''.join(park_items)}
            </div>
        </div>
        """
    else:
        park_body_html = """
        <div class="empty-info-box">
            해당 동 내 등록된 공원 정보가 없습니다.
        </div>
        """

    # ③ 상권 정보
    daiso_has = int(home_row["다이소_유무"]) == 1
    olive_has = int(home_row["올리브영_유무"]) == 1

    daiso_logo_html = (
        f'<img src="{daiso_img_uri}" class="brand-logo-img" alt="다이소"/>'
        if daiso_img_uri
        else '<div class="brand-logo-img" style="background:#E11D48;color:#FFF;font-weight:900;display:flex;align-items:center;justify-content:center;font-size:11px;">DAISO</div>'
    )
    olive_logo_html = (
        f'<img src="{olive_img_uri}" class="brand-logo-img" alt="올리브영"/>'
        if olive_img_uri
        else '<div class="brand-logo-img" style="background:#65A30D;color:#FFF;font-weight:900;display:flex;align-items:center;justify-content:center;font-size:11px;">OLIVE</div>'
    )

    comm_cards_html = []
    for col_key, disp_name in COMMERCE_DISPLAY_LIST:
        raw_val = home_row.get(col_key, np.nan)
        icon_svg = SVG_ICONS.get(col_key, SVG_ICONS["편의점"])
        if pd.isna(raw_val):
            val_str = "정보 없음"
            zero_cls = "zero"
        else:
            cnt_val = int(raw_val)
            val_str = f"{cnt_val:,}개"
            zero_cls = "zero" if cnt_val == 0 else ""

        comm_cards_html.append(
            f"""
            <div class="comm-item-card {zero_cls}">
                <div class="comm-left">
                    <span>{icon_svg}</span>
                    <span class="comm-name">{disp_name}</span>
                </div>
                <div class="comm-count">{val_str}</div>
            </div>
            """
        )

    render_html(
        f"""
        <div class="section-card">
            <div class="sec-head-between">
                <div class="sec-head">
                    <span class="sec-num">03</span>
                    <span class="sec-title">주변에는 어떤 생활 인프라가 있을까?</span>
                </div>
            </div>

            <!-- ① 교통 정보 -->
            <div class="infra-sub-card">
                <div class="infra-sub-header">
                    <div class="infra-sub-title-left">
                        <span class="infra-header-icon-badge">{SVG_ICONS['bus_lg']}</span>
                        <span class="infra-sub-title-txt">교통 정보</span>
                    </div>
                </div>
                <div class="{transit_grid_cls}">
                    <div class="transit-stat-card">
                        <div class="transit-left-group">
                            <div class="transit-icon-box">{SVG_ICONS['bus_lg']}</div>
                            <span class="transit-stat-label">동 내 버스정류장</span>
                        </div>
                        <span class="transit-stat-num">{bus_cnt:,}개</span>
                    </div>
                    {subway_card_html}
                </div>
                {station_detail_html}
            </div>

            <!-- ② 공원 정보 -->
            <div class="infra-sub-card">
                <div class="infra-sub-header">
                    <div class="infra-sub-title-left">
                        <span class="infra-header-icon-badge">{park_title_icon}</span>
                        <span class="infra-sub-title-txt">공원 정보</span>
                    </div>
                    {park_count_pill}
                </div>
                {park_body_html}
            </div>

            <!-- ③ 상권 정보 -->
            <div class="infra-sub-card" style="margin-bottom: 0;">
                <div class="infra-sub-header">
                    <div class="infra-sub-title-left">
                        <span class="infra-header-icon-badge">{SVG_ICONS['store_lg']}</span>
                        <span class="infra-sub-title-txt">상권 정보</span>
                    </div>
                </div>

                <div class="brand-grid-2">
                    <div class="brand-card {'present' if daiso_has else ''}">
                        <div class="brand-left">
                            {daiso_logo_html}
                            <span class="brand-name-txt">다이소</span>
                        </div>
                        <span class="{'brand-status-yes' if daiso_has else 'brand-status-no'}">{'있음' if daiso_has else '없음'}</span>
                    </div>
                    <div class="brand-card {'present' if olive_has else ''}">
                        <div class="brand-left">
                            {olive_logo_html}
                            <span class="brand-name-txt">올리브영</span>
                        </div>
                        <span class="{'brand-status-yes' if olive_has else 'brand-status-no'}">{'있음' if olive_has else '없음'}</span>
                    </div>
                </div>

                <div class="commerce-grid-3">
                    {''.join(comm_cards_html)}
                </div>
                <div class="footnote-txt">
                    ※ 공공데이터 기준 (일부 직영 매장 미포함)
                </div>
            </div>
        </div>
        """
    )

    # --------------------------------------------------------------------------
    # [도출 결과 04] 최하단 독립 영역: 인공신경망 기반 AI 가성비 진단
    # --------------------------------------------------------------------------
    with bordered_container():
        render_html(
            f"""
            <div class="ai-section-marker"></div>
            <div class="sec-head" style="margin-bottom: 10px;">
                <span class="sec-num" style="background:#0F766E;">04</span>
                <span>{SVG_ICONS['sparkle']}</span>
                <span class="sec-title">AI가 분석한 우리 동네 가성비는?</span>
            </div>
            """
        )

        if not st.session_state.ai_revealed:
            render_html(
                """
                <div style="font-size:14px; color:#334155; margin-bottom:14px; font-weight:500;">
                    생활 인프라 수준과 실제 주거 시세를 비교해 우리 동네의 주거 가성비를 진단해 드려요.
                </div>
                """
            )
            if st.button("✨ AI 가성비 진단 확인하기", type="primary", use_container_width=True, key="btn_reveal_ai"):
                st.session_state.ai_revealed = True
                st.rerun()
        else:
            ai_score = home_row.get("AI_가성비점수", np.nan)
            ai_exp = home_row.get("AI_인프라기대_고비용확률", np.nan)
            ai_act = home_row.get("실제_고비용매물비율", np.nan)

            if not has_rent_data or pd.isna(ai_score) or pd.isna(ai_act):
                render_html(
                    """
                    <div class="empty-info-box" style="background:#FFFFFF; border:1.5px solid #CBD5E1; margin-bottom:14px;">
                        분석 가능한 데이터가 없습니다.
                    </div>
                    """
                )
            else:
                score_f = float(ai_score)
                exp_f = float(ai_exp)
                act_f = float(ai_act)
                grade_label, txt_color, bg_color, grade_emoji = classify_ai_score(score_f)
                sign_str = f"+{score_f:.1f}점" if score_f > 0 else f"{score_f:.1f}점"
                diff_formula = f"{exp_f:.1f}% - {act_f:.1f}% = {sign_str}"

                render_html(
                    f"""
                    <div class="ai-score-banner" style="border-color:{txt_color}45;">
                        <div>
                            <div style="font-size:13px; font-weight:700; color:#64748B; margin-bottom:3px;">
                                AI 가성비 점수 ({home_row['법정동']})
                            </div>
                            <div class="ai-score-big" style="color:{txt_color};">{sign_str}</div>
                        </div>
                        <div style="text-align:right;">
                            <span class="ai-grade-pill" style="background:{bg_color}; color:{txt_color};">
                                {grade_emoji} {grade_label}
                            </span>
                        </div>
                    </div>

                    <div class="ai-ab-grid">
                        <div class="ai-ab-card">
                            <div class="ai-ab-label">AI 인프라 기대 고비용확률 (A)</div>
                            <div class="ai-ab-val" style="color:#0D9488;">{exp_f:.1f}%</div>
                        </div>
                        <div class="ai-ab-card">
                            <div class="ai-ab-label">실제 고비용 매물 비율 (B)</div>
                            <div class="ai-ab-val" style="color:#334155;">{act_f:.1f}%</div>
                        </div>
                        <div class="ai-ab-card" style="background:#F8FAFC;">
                            <div class="ai-ab-label">가성비 점수 (A - B)</div>
                            <div class="ai-ab-val" style="color:{txt_color}; font-size:17.5px; line-height:1.45;">{diff_formula}</div>
                        </div>
                    </div>

                    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:11px; padding:10px 14px;
                                font-size:12.5px; color:#475569; margin-bottom:12px; display:flex; flex-wrap:wrap; gap:14px;">
                        <span style="color:#0F766E; font-weight:700;">● +10점 이상: 가성비 우수</span>
                        <span style="color:#1D4ED8; font-weight:700;">● -10점 초과 ~ +10점 미만: 적정 균형</span>
                        <span style="color:#C2410C; font-weight:700;">● -10점 이하: 인프라 대비 고비용</span>
                    </div>
                    """
                )

            with st.expander("AI는 어떻게 가성비를 판단할까요?"):
                render_html(
                    """
                    <div style="font-size:13.5px; color:#334155; line-height:1.6;">
                        교통·공원·상권 등 생활 인프라를 바탕으로 AI가 예상한 주거비 수준과 실제 계약된 주거비 수준을 비교합니다.
                        인프라 대비 실제 주거비가 낮을수록 점수가 높아집니다.
                        <ul style="margin-top:8px; margin-bottom:2px; padding-left:18px; color:#475569; font-size:13px;">
                            <li><b>AI 예상 고비용 확률:</b> 생활 인프라 기준으로 AI가 예상한 고비용 매물 비율</li>
                            <li><b>실제 고비용 매물 비율:</b> 최근 1년 실제 계약 중 중위 시세 이상 매물 비율</li>
                            <li><b>가성비 점수:</b> AI 예상 비율에서 실제 비율을 뺀 값</li>
                        </ul>
                    </div>
                    """
                )

            # 최하단 보너스 영역: 같은 시군구 TOP 3 추천
            cur_sido = str(home_row["시도"])
            cur_sgg = str(home_row["시군구"])
            top3_df = (
                df_master[
                    (df_master["시도"] == cur_sido)
                    & (df_master["시군구"] == cur_sgg)
                    & (df_master["지역키"] != params["home_key"])
                    & (df_master["실거래_보유_여부"] == 1)
                    & (df_master["AI_가성비점수"].notna())
                    & (df_master["AI_가성비점수"] >= 0.0)
                ]
                .sort_values("AI_가성비점수", ascending=False)
                .head(3)
            )

            render_html(
                f"""
                <div style="margin-top: 20px; margin-bottom: 8px; padding-top: 16px; border-top: 1px dashed #99F6E4;">
                    <div style="font-size:18px; font-weight:800; color:#0F172A;">
                        같은 시군구({cur_sgg})에서 가성비 좋은 동네 TOP 3
                    </div>
                </div>
                """
            )

            if len(top3_df) == 0:
                render_html(
                    f"""
                    <div class="empty-info-box">
                        {cur_sgg} 내 추가 추천 가능한 동이 없습니다.
                    </div>
                    """
                )
            else:
                for rank_idx, (_, trow) in enumerate(top3_df.iterrows(), start=1):
                    t_dong = str(trow["법정동"])
                    t_key = str(trow["지역키"])
                    t_score = float(trow["AI_가성비점수"])
                    t_score_str = f"+{t_score:.1f}점" if t_score > 0 else f"{t_score:.1f}점"
                    t_grade, t_color, _, _ = classify_ai_score(t_score)
                    rank1_cls = "rank1" if rank_idx == 1 else ""

                    render_html(
                        f"""
                        <div class="top3-card {rank1_cls}">
                            <div>
                                <span class="rank-badge">{rank_idx}위</span>
                                <span class="top3-dong-name">{t_dong}</span>
                                <span style="font-size:12.5px; color:{t_color}; font-weight:700; margin-left:8px;">{t_grade}</span>
                            </div>
                            <div class="top3-score-val">{t_score_str}</div>
                        </div>
                        """
                    )

                    t_conv, _ = fmt_money(trow.get("평균_환산월주거비", np.nan))
                    t_mon, _ = fmt_money(trow.get("월세매물_평균월세", np.nan))
                    t_dep, _ = fmt_money(trow.get("월세매물_평균보증금", np.nan))

                    with st.expander(f"{rank_idx}위 '{t_dong}' 상세 보기"):
                        render_html(
                            f"""
                            <div style="font-size:13.4px; color:#334155; line-height:1.65; margin-bottom:10px;">
                                • <b>주거비:</b> 평균 환산 월주거비 <b>{t_conv}</b> (보증금 {t_dep} / 월세 {t_mon})<br>
                                • <b>인프라:</b> 버스정류장 <b>{int(trow['버스정류장_수'])}개</b> · 공원 <b>{int(trow['산책공원_수'])}곳</b> · 편의점 <b>{int(trow['편의점'])}개</b> · 일상식당 <b>{int(trow['일상식당'])}개</b><br>
                                • <b>AI 비교:</b> 기대 고비용확률 <b>{float(trow['AI_인프라기대_고비용확률']):.1f}%</b> vs 실제 고비용 비율 <b>{float(trow['실제_고비용매물비율']):.1f}%</b>
                            </div>
                            """
                        )
                        st.button(
                            f"'{cur_sgg} {t_dong}' 전체 결과로 전환",
                            key=f"btn_switch_{t_key}",
                            use_container_width=True,
                            on_click=switch_to_recommended_dong,
                            args=(str(trow["시도"]), str(trow["시군구"]), t_dong, t_key),
                        )


# ==============================================================================
# 9. 메인 엔트리포인트
# ==============================================================================
def main() -> None:
    inject_custom_css()

    try:
        df_master, df_park = load_datasets()
    except Exception as err:
        st.error(f"데이터 파일을 불러오는 중 오류가 발생했습니다: {err}")
        st.stop()

    _ = load_model_bundle()
    init_session_state(df_master)

    # 탭 전환 시 화면 최상단으로 자동 스크롤
    if st.session_state.get("scroll_to_top", False):
        components.html(
            """
            <script>
                try {
                    window.parent.scrollTo({top: 0, behavior: 'instant'});
                    const mainSec = window.parent.document.querySelector('section.main');
                    if (mainSec) { mainSec.scrollTo({top: 0, behavior: 'instant'}); }
                    const appView = window.parent.document.querySelector('[data-testid="stAppViewContainer"]');
                    if (appView) { appView.scrollTo({top: 0, behavior: 'instant'}); }
                } catch (e) {}
            </script>
            """,
            height=0,
        )
        st.session_state.scroll_to_top = False

    daiso_img_uri = load_image_base64(["다이소 png.png", "다이소.png", "daiso.png"])
    olive_img_uri = load_image_base64(["올리브영.png", "oliveyoung.png"])
    park_img_uri = load_image_base64(["공원.png", "park.png"])

    # [상단 헤더] 가운데 정렬 & 하단 부연 문구 제거
    render_html(
        """
        <div class="hero-box">
            <div class="hero-badge">부울경 2030 1인 가구 주거·인프라 탐색 서비스</div>
            <div class="hero-title">동네미리보기</div>
            <div class="hero-slogan">월세부터 출퇴근까지, 내 생활에 맞는 동네를 찾다.</div>
        </div>
        """
    )

    # [탭 네비게이션] 분석하기 클릭 후 새로운 '분석 결과' 탭이 생성되고 자동 활성화됨
    if st.session_state.has_analyzed and "analyzed_params" in st.session_state:
        cur_home_key = st.session_state.analyzed_params["home_key"]
        cur_dong_name = str(df_master[df_master["지역키"] == cur_home_key].iloc[0]["법정동"])
        is_input_tab = st.session_state.active_tab == "input"

        with bordered_container():
            render_html('<div class="tab-bar-marker"></div>')
            tc1, tc2 = st.columns(2)
            with tc1:
                st.button(
                    "🔍 조건 선택",
                    key="tab_btn_input",
                    type="primary" if is_input_tab else "secondary",
                    use_container_width=True,
                    on_click=switch_tab,
                    args=("input",),
                )
            with tc2:
                st.button(
                    f"📊 분석 결과 ({cur_dong_name})",
                    key="tab_btn_result",
                    type="primary" if not is_input_tab else "secondary",
                    use_container_width=True,
                    on_click=switch_tab,
                    args=("result",),
                )

    # 현재 활성 탭에 따라 화면 분리 렌더링
    if st.session_state.active_tab == "result" and st.session_state.has_analyzed:
        render_result_tab(df_master, df_park, daiso_img_uri, olive_img_uri, park_img_uri)
    else:
        render_input_tab(df_master)


if __name__ == "__main__":
    main()
