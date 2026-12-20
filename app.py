import base64
import math
import os
import unicodedata
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# 1. 페이지 기본 설정
# ==============================================================================
st.set_page_config(
    page_title="동네미리보기 | 부울경 2030 주거·생활환경 탐색",
    page_icon="🏠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 2. 파일 탐색 및 데이터 로드 유틸리티 (한글 NFC/NFD 및 파일명 자동 호환)
# ==============================================================================
def find_existing_file(candidates: List[str]) -> Optional[str]:
    """GitHub / Linux / macOS 환경 간 한글 파일명(NFC/NFD) 및 사본 번호 자동 매칭"""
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
    """업로드된 PNG 이미지를 Base64 데이터 URI로 변환"""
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
    """마스터 데이터(dong_master_bug) 및 공원 상세 데이터(clean_park_bug) 로드"""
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
    """사전 학습된 인공신경망(MLP) 모델 번들(.pkl) 로드"""
    pkl_path = find_existing_file(["housing_nn_bundle.pkl", "housing_nn_bundle (1).pkl"])
    if not pkl_path:
        return None
    try:
        return joblib.load(pkl_path)
    except Exception:
        return None


def render_html(html_str: str) -> None:
    """Markdown 들여쓰기 코드블록 변환을 방지하여 깔끔한 HTML만 렌더링"""
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip() != "")
    st.markdown(cleaned, unsafe_allow_html=True)


def bordered_container():
    """Streamlit 버전 호환 카드 컨테이너"""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


# ==============================================================================
# 3. 벡터 라인 아이콘 세트 (청록·민트 테마 통일 SVG)
# ==============================================================================
SVG_ICONS: Dict[str, str] = {
    "transit": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="15" rx="3"/><path d="M4 11h16"/><path d="M8 15h.01"/><path d="M16 15h.01"/><path d="M6 18l-1 3"/><path d="M18 18l1 3"/></svg>',
    "car": '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M5 17h14v-5l-2-5H7l-2 5v5z"/><path d="M3 17h18"/><circle cx="7.5" cy="17.5" r="1.8"/><circle cx="16.5" cy="17.5" r="1.8"/><path d="M5 12h14"/></svg>',
    "bus": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="15" rx="3"/><path d="M4 10h16"/><circle cx="8" cy="14.5" r="1"/><circle cx="16" cy="14.5" r="1"/><path d="M7 18v2"/><path d="M17 18v2"/></svg>',
    "subway": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0284C7" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="2" width="14" height="16" rx="4"/><path d="M5 9h14"/><path d="M12 2v7"/><circle cx="8.5" cy="14" r="1"/><circle cx="15.5" cy="14" r="1"/><path d="M8 18l-2 4"/><path d="M16 18l2 4"/></svg>',
    "park": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22v-7"/><path d="M9 15c-3 0-5-2.2-5-5 0-2.3 1.6-4.3 3.8-4.8C8.5 3.3 10.1 2 12 2s3.5 1.3 4.2 3.2C18.4 5.7 20 7.7 20 10c0 2.8-2 5-5 5H9z"/></svg>',
    "store": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l1.5-5h15L21 9"/><path d="M3 9c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3"/><path d="M5 12v8h14v-8"/><path d="M10 20v-5h4v5"/></svg>',
    "대중형마트": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/><path d="M2 3h3l2.6 12.4a2 2 0 0 0 2 1.6h8.8a2 2 0 0 0 2-1.6L22 7H6"/></svg>',
    "동네슈퍼": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 10l3-6"/><path d="M18 10l-3-6"/><path d="M3 10h18l-1.8 9.4a2 2 0 0 1-2 1.6H6.8a2 2 0 0 1-2-1.6L3 10z"/><path d="M10 14v3"/><path d="M14 14v3"/></svg>',
    "편의점": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l1.5-5h15L21 9"/><path d="M3 9c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3c0 1.7 1.3 3 3 3s3-1.3 3-3"/><path d="M5 12v8h14v-8"/><path d="M10 20v-5h4v5"/></svg>',
    "종합_일반병원": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="3" width="16" height="18" rx="2"/><path d="M12 7v6"/><path d="M9 10h6"/><path d="M9 21v-4h6v4"/></svg>',
    "일상병원_의원": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3"/><path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4"/><circle cx="20" cy="10" r="2"/></svg>',
    "약국": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/></svg>',
    "헬스_필라테스": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6.5 6.5v11"/><path d="M17.5 6.5v11"/><path d="M3.5 9v6"/><path d="M20.5 9v6"/><path d="M6.5 12h11"/></svg>',
    "미용실": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M20 4 8.12 15.88"/><path d="M14.47 14.48 20 20"/><path d="M8.12 8.12 12 12"/></svg>',
    "세탁_빨래방": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="2" width="16" height="20" rx="2"/><circle cx="12" cy="13" r="5"/><path d="M8 6h.01"/><path d="M11 6h.01"/><path d="M9.5 13c1-1.2 2-1.2 2.5 0s1.5 1.2 2.5 0"/></svg>',
    "일상식당": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 3v7a3 3 0 0 0 3 3v8"/><path d="M7 3v7"/><path d="M10 3v7a3 3 0 0 1-3 3"/><path d="M16 3v18"/><path d="M16 3c2.5 0 4 2.5 4 6h-4"/></svg>',
    "카페_베이커리": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v7a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4V8z"/><path d="M6 2v3"/><path d="M10 2v3"/><path d="M14 2v3"/></svg>',
    "sparkle": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/><path d="M19 16l.9 2.1L22 19l-2.1.9L19 22l-.9-2.1L16 19l2.1-.9L19 16z"/></svg>',
}

# dong_commerce_summary의 다이소·올리브영·영화관 제외 11개 생활업종 매핑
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
# 4. 글로벌 CSS 디자인 시스템 (청록·연민트·화이트 카드·다크모드 방어·모바일 반응형)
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
            background-color: #F5FAFA !important;
            color: #1E293B !important;
        }
        .block-container {
            max-width: 880px !important;
            padding-top: 2rem !important;
            padding-bottom: 4.5rem !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }

        /* 다크모드 브라우저에서도 입력 드롭다운과 라벨이 화이트·딥그레이로 선명히 보이도록 고정 */
        label[data-testid="stWidgetLabel"] p {
            color: #334155 !important;
            font-weight: 600 !important;
            font-size: 13.3px !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1.4px solid #CBD5E1 !important;
            border-radius: 12px !important;
        }
        div[data-baseweb="select"] span {
            color: #0F172A !important;
            font-weight: 500 !important;
        }

        /* Streamlit 컨테이너 카드 스타일링 (입력창 & 최하단 AI 영역) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #E2E8F0 !important;
            border-radius: 22px !important;
            padding: 26px 28px !important;
            box-shadow: 0 6px 22px rgba(15, 23, 42, 0.04) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.input-section-marker) {
            border: 1.5px solid #CCFBF1 !important;
            box-shadow: 0 8px 24px rgba(13, 148, 136, 0.06) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.ai-section-marker) {
            background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%) !important;
            border: 2px solid #14B8A6 !important;
            box-shadow: 0 10px 28px rgba(13, 148, 136, 0.11) !important;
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

        /* 상단 브랜드 헤더 */
        .hero-box {
            background: linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #14B8A6 100%);
            border-radius: 22px;
            padding: 30px 32px;
            color: #FFFFFF;
            margin-bottom: 22px;
            box-shadow: 0 10px 28px rgba(13, 148, 136, 0.17);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            color: #F0FDFA;
            font-size: 12.5px;
            font-weight: 700;
            padding: 5px 13px;
            border-radius: 999px;
            margin-bottom: 11px;
        }
        .hero-title {
            font-size: 32px;
            font-weight: 800;
            letter-spacing: -0.8px;
            margin-bottom: 6px;
            color: #FFFFFF;
        }
        .hero-slogan {
            font-size: 18px;
            font-weight: 600;
            color: #CCFBF1;
            margin-bottom: 5px;
        }
        .hero-sub {
            font-size: 13.5px;
            color: rgba(255, 255, 255, 0.88);
            font-weight: 400;
        }

        /* 입력창 내부 타이포그래피 */
        .input-main-title {
            font-size: 22px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.4px;
            margin-bottom: 4px;
        }
        .input-main-sub {
            font-size: 14px;
            color: #64748B;
            margin-bottom: 14px;
        }
        .step-label-row {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-top: 10px;
            margin-bottom: 3px;
        }
        .step-num-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 25px;
            height: 25px;
            border-radius: 50%;
            background: #CCFBF1;
            color: #0F766E;
            font-size: 12px;
            font-weight: 800;
        }
        .step-label-title {
            font-size: 15.5px;
            font-weight: 700;
            color: #1E293B;
        }
        .step-label-help {
            font-size: 13px;
            color: #64748B;
            margin-bottom: 8px;
            margin-left: 33px;
        }

        /* 이동수단 선택 비주얼 카드 */
        .mode-card {
            border-radius: 14px;
            padding: 16px 14px 12px 14px;
            text-align: center;
            border: 1.8px solid #E2E8F0;
            background: #F8FAFC;
            margin-bottom: 6px;
        }
        .mode-card.active {
            border: 2px solid #0D9488;
            background: #F0FDFA;
            box-shadow: 0 4px 14px rgba(13, 148, 136, 0.10);
        }
        .mode-icon {
            color: #64748B;
            margin-bottom: 5px;
        }
        .mode-card.active .mode-icon {
            color: #0D9488;
        }
        .mode-name {
            font-size: 15.5px;
            font-weight: 700;
            color: #334155;
        }
        .mode-card.active .mode-name {
            color: #0F766E;
        }
        .mode-pill {
            display: inline-block;
            margin-top: 5px;
            padding: 2px 11px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 700;
            background: #E2E8F0;
            color: #64748B;
        }
        .mode-card.active .mode-pill {
            background: #CCFBF1;
            color: #0F766E;
        }

        /* 버튼 스타일 */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 13px !important;
            padding: 0.75rem 1.4rem !important;
            font-size: 16px !important;
            font-weight: 700 !important;
            box-shadow: 0 6px 16px rgba(13, 148, 136, 0.22) !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 100%) !important;
        }
        div.stButton > button[kind="secondary"] {
            background: #FFFFFF !important;
            color: #334155 !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 11px !important;
            font-weight: 600 !important;
            font-size: 13.5px !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #0D9488 !important;
            color: #0F766E !important;
            background: #F0FDFA !important;
        }

        /* 결과 페이지 최상단 요약 */
        .result-page-header {
            margin-top: 30px;
            margin-bottom: 16px;
        }
        .result-page-title {
            font-size: 26px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.6px;
            margin-bottom: 4px;
        }
        .result-page-sub {
            font-size: 14.5px;
            color: #475569;
        }
        .summary-bar {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 24px;
        }
        .summary-chip-card {
            background: #FFFFFF;
            border: 1.5px solid #CCFBF1;
            border-radius: 15px;
            padding: 14px 16px;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.03);
        }
        .summary-chip-label {
            font-size: 12px;
            font-weight: 700;
            color: #0D9488;
            margin-bottom: 4px;
        }
        .summary-chip-val {
            font-size: 15px;
            font-weight: 700;
            color: #0F172A;
            word-break: keep-all;
        }

        /* 공통 분석 결과 섹션 카드 */
        .section-card {
            background: #FFFFFF;
            border-radius: 22px;
            padding: 28px 28px;
            margin-bottom: 24px;
            border: 1.5px solid #E2E8F0;
            box-shadow: 0 6px 22px rgba(15, 23, 42, 0.04);
        }
        .sec-head {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 6px;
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
        .sec-caption {
            font-size: 13.5px;
            color: #64748B;
            margin-bottom: 18px;
            line-height: 1.5;
        }

        /* 01 주거비 카드 */
        .rent-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 14px;
            margin-bottom: 14px;
        }
        .rent-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 14px;
            margin-bottom: 14px;
        }
        .metric-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 18px 18px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .metric-box.highlight {
            background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%);
            border: 1.5px solid #99F6E4;
        }
        .metric-label {
            font-size: 14.2px;
            font-weight: 700;
            color: #334155;
            margin-bottom: 8px;
        }
        .metric-label span.small-tag {
            display: block;
            font-size: 11.8px;
            font-weight: 600;
            color: #0F766E;
            margin-top: 2px;
        }
        .metric-value {
            font-size: 27px;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.6px;
            margin-bottom: 8px;
        }
        .metric-box.highlight .metric-value {
            color: #0F766E;
            font-size: 29px;
        }
        .metric-value.no-data {
            color: #94A3B8;
            font-size: 22px;
        }
        .metric-desc {
            font-size: 12.5px;
            color: #64748B;
            line-height: 1.45;
        }
        .sub-info-strip {
            background: #F8FAFC;
            border-radius: 12px;
            padding: 12px 16px;
            font-size: 13px;
            color: #475569;
            border: 1px dashed #CBD5E1;
            line-height: 1.6;
        }
        .warn-banner {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
            padding: 13px 16px;
            border-radius: 12px;
            font-size: 13.5px;
            margin-bottom: 16px;
            line-height: 1.5;
        }

        /* 02 이동시간 */
        .travel-hero {
            background: linear-gradient(135deg, #F0FDFA 0%, #E0F2FE 100%);
            border: 1.5px solid #99F6E4;
            border-radius: 18px;
            padding: 26px 24px;
            text-align: center;
            margin-bottom: 14px;
        }
        .travel-route {
            display: inline-block;
            background: #FFFFFF;
            color: #334155;
            font-size: 13.5px;
            font-weight: 700;
            padding: 6px 16px;
            border-radius: 999px;
            border: 1px solid #CCFBF1;
            margin-bottom: 14px;
        }
        .travel-main-row {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 12px;
            margin-bottom: 8px;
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
            font-size: 13.5px;
            color: #475569;
            font-weight: 500;
        }
        .travel-notice-box {
            background: #F8FAFC;
            border-left: 4px solid #0D9488;
            border-radius: 10px;
            padding: 13px 16px;
            font-size: 13.5px;
            color: #334155;
            line-height: 1.5;
        }

        /* 03 생활 인프라 */
        .infra-sub-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 20px 22px;
            margin-bottom: 16px;
        }
        .infra-sub-title {
            font-size: 16.5px;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .transit-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px;
        }
        .transit-stat-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 16px 18px;
            display: flex;
            align-items: center;
            gap: 14px;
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
            font-size: 13px;
            color: #64748B;
            font-weight: 600;
        }
        .transit-stat-num {
            font-size: 24px;
            font-weight: 800;
            color: #0F172A;
        }
        .station-tags-wrap {
            margin-top: 12px;
            background: #FFFFFF;
            border: 1px solid #BAE6FD;
            border-radius: 12px;
            padding: 12px 15px;
        }
        .station-tag-pill {
            display: inline-block;
            background: #E0F2FE;
            color: #0369A1;
            font-size: 13px;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
            margin-right: 6px;
            margin-top: 4px;
        }

        /* 공원 스크롤 영역 */
        .park-scroll-box {
            max-height: 290px;
            overflow-y: auto;
            padding-right: 4px;
        }
        .park-item-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 13px 16px;
            margin-bottom: 9px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }
        .park-name {
            font-size: 15px;
            font-weight: 700;
            color: #0F172A;
        }
        .park-meta {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-shrink: 0;
        }
        .park-type-badge {
            background: #ECFDF5;
            color: #047857;
            font-size: 12px;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
        }
        .park-area-txt {
            font-size: 13px;
            color: #475569;
            font-weight: 600;
        }
        .empty-info-box {
            background: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 18px;
            text-align: center;
            font-size: 14px;
            color: #64748B;
            font-weight: 500;
        }

        /* 브랜드 2종 & 상권 11종 그리드 */
        .brand-grid-2 {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 14px;
            margin-bottom: 18px;
        }
        .brand-card {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            border-radius: 14px;
            padding: 15px 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .brand-card.present {
            border-color: #5EEAD4;
        }
        .brand-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-logo-img {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            object-fit: contain;
            background: #FFFFFF;
            border: 1px solid #F1F5F9;
            padding: 2px;
        }
        .brand-name-txt {
            font-size: 15.5px;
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
            gap: 11px;
        }
        .comm-item-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 13px;
            padding: 13px 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .comm-item-card.zero {
            background: #F8FAFC;
            opacity: 0.72;
        }
        .comm-left {
            display: flex;
            align-items: center;
            gap: 9px;
        }
        .comm-name {
            font-size: 13.5px;
            font-weight: 600;
            color: #334155;
        }
        .comm-count {
            font-size: 18px;
            font-weight: 800;
            color: #0F766E;
        }
        .comm-item-card.zero .comm-count {
            color: #94A3B8;
            font-size: 15px;
        }
        .footnote-txt {
            font-size: 12px;
            color: #64748B;
            margin-top: 12px;
            line-height: 1.45;
        }

        /* 04 AI 가성비 진단 내부 카드 */
        .ai-score-banner {
            background: #FFFFFF;
            border-radius: 16px;
            padding: 22px 24px;
            border: 1.5px solid #E2E8F0;
            margin-top: 8px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 16px;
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
            gap: 12px;
            margin-bottom: 14px;
        }
        .ai-ab-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 15px 16px;
            text-align: center;
        }
        .ai-ab-label {
            font-size: 12.5px;
            font-weight: 700;
            color: #64748B;
            margin-bottom: 5px;
        }
        .ai-ab-val {
            font-size: 23px;
            font-weight: 800;
            color: #0F172A;
        }

        /* TOP 3 추천 카드 */
        .top3-card {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            border-radius: 15px;
            padding: 15px 20px;
            margin-top: 10px;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .top3-card.rank1 {
            background: linear-gradient(90deg, #F0FDFA 0%, #FFFFFF 100%);
            border: 2px solid #0D9488;
            box-shadow: 0 4px 14px rgba(13, 148, 136, 0.10);
        }
        .rank-badge {
            display: inline-block;
            font-size: 12px;
            font-weight: 800;
            padding: 3px 10px;
            border-radius: 999px;
            background: #E2E8F0;
            color: #334155;
            margin-right: 10px;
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
            .summary-bar, .rent-grid-3, .rent-grid-2, .ai-ab-grid, .brand-grid-2 {
                grid-template-columns: 1fr;
            }
            .commerce-grid-3 {
                grid-template-columns: repeat(2, 1fr);
            }
            .hero-title {
                font-size: 26px;
            }
            .travel-time-big {
                font-size: 34px;
            }
        }
        </style>
        """
    )


# ==============================================================================
# 5. 수치 포맷팅 및 이동시간·AI 등급 판정 함수 (기존 분석 로직 그대로 유지)
# ==============================================================================
def fmt_money(val: float, suffix: str = "만 원") -> Tuple[str, bool]:
    """결측치(NaN)면 '정보 없음' 반환, 유효 수치면 천 단위 쉼표 포맷팅"""
    if pd.isna(val):
        return "정보 없음", True
    fval = float(val)
    if fval.is_integer():
        return f"{int(round(fval)):,}{suffix}", False
    return f"{fval:,.1f}{suffix}", False


def calc_distance_and_time(
    home_row: pd.Series, dest_row: pd.Series, transport_mode: str
) -> Tuple[float, int, bool]:
    """법정동 중심좌표 간 Haversine 직선거리(km) 및 이동수단별 추정 시간(분) 계산"""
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
    """인공신경망 AI 가성비 점수 구간별 3단계 진단 기준"""
    if score >= 10.0:
        return ("가성비 우수", "#0F766E", "#CCFBF1", "🌟")
    if score <= -10.0:
        return ("인프라 대비 고비용", "#C2410C", "#FFEDD5", "⚠️")
    return ("적정 균형", "#1D4ED8", "#DBEAFE", "⚖️")


# ==============================================================================
# 6. 세션 상태 관리 및 인터랙션 콜백
# ==============================================================================
def init_session_state(df_master: pd.DataFrame) -> None:
    if "has_analyzed" not in st.session_state:
        st.session_state.has_analyzed = False
    if "ai_revealed" not in st.session_state:
        st.session_state.ai_revealed = False
    if "transport_mode_input" not in st.session_state:
        st.session_state.transport_mode_input = "대중교통"
    if "switched_notice" not in st.session_state:
        st.session_state.switched_notice = ""

    sido_order = [s for s in ["부산광역시", "울산광역시", "경상남도"] if s in df_master["시도"].unique()]
    if "home_sido" not in st.session_state:
        st.session_state.home_sido = sido_order[0]
    if "dest_sido" not in st.session_state:
        st.session_state.dest_sido = sido_order[0]


def set_transport_mode(mode: str) -> None:
    st.session_state.transport_mode_input = mode


def switch_to_recommended_dong(sido: str, sgg: str, dong: str, region_key: str) -> None:
    """TOP 3 추천 지역에서 선택한 법정동으로 즉시 분석 대상을 전환"""
    st.session_state.home_sido = sido
    st.session_state.home_sgg = sgg
    st.session_state.home_dong = dong
    if "analyzed_params" in st.session_state:
        prev = st.session_state.analyzed_params
        st.session_state.analyzed_params = {
            "home_key": region_key,
            "dest_key": prev["dest_key"],
            "transport_mode": prev["transport_mode"],
        }
    st.session_state.has_analyzed = True
    st.session_state.ai_revealed = False
    st.session_state.switched_notice = f"{sido} {sgg} {dong}"


# ==============================================================================
# 7. 메인 화면 렌더링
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

    if st.session_state.switched_notice:
        try:
            st.toast(f"'{st.session_state.switched_notice}' 상세 분석 결과로 전환되었습니다.")
        except Exception:
            pass
        st.session_state.switched_notice = ""

    # 배경이 깨끗한 브랜드/공원 PNG 3종 로드 (미존재 시 내장 SVG 폴백)
    daiso_img_uri = load_image_base64(["다이소 png.png", "다이소.png", "daiso.png"])
    olive_img_uri = load_image_base64(["올리브영.png", "oliveyoung.png"])
    park_img_uri = load_image_base64(["공원.png", "park.png"])

    # --------------------------------------------------------------------------
    # [헤더] 웹앱 서비스 제목 및 부제목
    # --------------------------------------------------------------------------
    render_html(
        """
        <div class="hero-box">
            <div class="hero-badge">부울경 2030 1인 가구 주거·인프라 탐색 서비스</div>
            <div class="hero-title">동네미리보기</div>
            <div class="hero-slogan">월세부터 출퇴근까지, 내 생활에 맞는 동네를 찾다.</div>
            <div class="hero-sub">부산·울산·경남 청년을 위한 데이터 기반 주거 및 생활환경 탐색 서비스</div>
        </div>
        """
    )

    # --------------------------------------------------------------------------
    # [상단 사용자 입력창] 분석하기 클릭 전에는 이 영역만 노출
    # --------------------------------------------------------------------------
    sido_list = [s for s in ["부산광역시", "울산광역시", "경상남도"] if s in df_master["시도"].unique()]

    with bordered_container():
        render_html(
            """
            <div class="input-section-marker"></div>
            <div class="input-main-title">어떤 동네를 알아볼까요?</div>
            <div class="input-main-sub">거주 예정 지역과 평소 이동하는 지역을 선택하면 생활 여건을 분석해 드려요.</div>
            <div class="step-label-row">
                <span class="step-num-pill">01</span>
                <span class="step-label-title">거주 예정 지역</span>
            </div>
            <div class="step-label-help">이사하거나 거주를 고려하고 있는 지역을 선택해 주세요.</div>
            """
        )

        # 01 거주 예정 지역: 시·도 -> 시·군·구 -> 읍·면·동 단계별 선택 (803개 법정동 기준)
        hc1, hc2, hc3 = st.columns(3)
        with hc1:
            h_sido = st.selectbox("시·도", sido_list, key="home_sido")
        h_sgg_list = sorted(df_master[df_master["시도"] == h_sido]["시군구"].unique().tolist())
        if st.session_state.get("home_sgg") not in h_sgg_list:
            st.session_state.home_sgg = "금정구" if "금정구" in h_sgg_list else h_sgg_list[0]
        with hc2:
            h_sgg = st.selectbox("시·군·구", h_sgg_list, key="home_sgg")
        h_dong_list = sorted(
            df_master[(df_master["시도"] == h_sido) & (df_master["시군구"] == h_sgg)]["법정동"].unique().tolist()
        )
        if st.session_state.get("home_dong") not in h_dong_list:
            st.session_state.home_dong = "장전동" if "장전동" in h_dong_list else h_dong_list[0]
        with hc3:
            h_dong = st.selectbox("읍·면·동 (법정동)", h_dong_list, key="home_dong")

        selected_home_key = f"{h_sido}_{h_sgg}_{h_dong}"

        # 02 주요 이동수단: 대중교통 vs 자동차 선택 카드
        render_html(
            """
            <div class="step-label-row" style="margin-top: 18px;">
                <span class="step-num-pill">02</span>
                <span class="step-label-title">주요 이동수단</span>
            </div>
            <div class="step-label-help">거주 예정 지역에서 자주 방문하는 지역까지 이동할 수단을 선택해 주세요.</div>
            """
        )

        cur_mode = st.session_state.transport_mode_input
        mc1, mc2 = st.columns(2)
        with mc1:
            is_pub = cur_mode == "대중교통"
            render_html(
                f"""
                <div class="mode-card {'active' if is_pub else ''}">
                    <div class="mode-icon">{SVG_ICONS['transit']}</div>
                    <div class="mode-name">대중교통</div>
                    <div class="mode-pill">{'선택됨' if is_pub else '미선택'}</div>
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
                    <div class="mode-pill">{'선택됨' if is_car else '미선택'}</div>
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

        # 03 자주 방문하는 지역: 시·도 -> 시·군·구 -> 읍·면·동 단계별 선택
        render_html(
            """
            <div class="step-label-row" style="margin-top: 18px;">
                <span class="step-num-pill">03</span>
                <span class="step-label-title">자주 방문하는 지역</span>
            </div>
            <div class="step-label-help">직장, 학교 등 평소 자주 오가는 목적지 한 곳을 선택해 주세요.</div>
            """
        )

        dc1, dc2, dc3 = st.columns(3)
        with dc1:
            d_sido = st.selectbox("방문지 시·도", sido_list, key="dest_sido")
        d_sgg_list = sorted(df_master[df_master["시도"] == d_sido]["시군구"].unique().tolist())
        if st.session_state.get("dest_sgg") not in d_sgg_list:
            st.session_state.dest_sgg = "부산진구" if "부산진구" in d_sgg_list else d_sgg_list[0]
        with dc2:
            d_sgg = st.selectbox("방문지 시·군·구", d_sgg_list, key="dest_sgg")
        d_dong_list = sorted(
            df_master[(df_master["시도"] == d_sido) & (df_master["시군구"] == d_sgg)]["법정동"].unique().tolist()
        )
        if st.session_state.get("dest_dong") not in d_dong_list:
            st.session_state.dest_dong = "부전동" if "부전동" in d_dong_list else d_dong_list[0]
        with dc3:
            d_dong = st.selectbox("방문지 읍·면·동 (법정동)", d_dong_list, key="dest_dong")

        selected_dest_key = f"{d_sido}_{d_sgg}_{d_dong}"

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        analyze_clicked = st.button("분석하기", type="primary", use_container_width=True)

        if analyze_clicked:
            st.session_state.analyzed_params = {
                "home_key": selected_home_key,
                "dest_key": selected_dest_key,
                "transport_mode": st.session_state.transport_mode_input,
            }
            st.session_state.has_analyzed = True
            st.session_state.ai_revealed = False

        if st.session_state.has_analyzed and "analyzed_params" in st.session_state:
            ap = st.session_state.analyzed_params
            if (
                ap["home_key"] != selected_home_key
                or ap["dest_key"] != selected_dest_key
                or ap["transport_mode"] != st.session_state.transport_mode_input
            ):
                render_html(
                    """
                    <div style="margin-top:10px; padding:10px 14px; background:#F0FDFA; border:1px solid #99F6E4;
                                border-radius:11px; font-size:13px; color:#0F766E; text-align:center; font-weight:600;">
                        위 선택 조건이 변경되었습니다. <b>[분석하기]</b> 버튼을 클릭하면 아래 분석 결과가 갱신됩니다.
                    </div>
                    """
                )

    # [분석하기] 클릭 전에는 결과 화면을 절대 노출하지 않음
    if not st.session_state.has_analyzed or "analyzed_params" not in st.session_state:
        st.stop()

    # 확정된 조건 데이터 조회
    params = st.session_state.analyzed_params
    home_row = df_master[df_master["지역키"] == params["home_key"]].iloc[0]
    dest_row = df_master[df_master["지역키"] == params["dest_key"]].iloc[0]
    mode_used = params["transport_mode"]

    home_display = str(home_row["표시_지역명"])
    dest_display = str(dest_row["표시_지역명"])

    # ==========================================================================
    # [결과 페이지 상단] 친근한 제목 및 사용자 입력 조건 요약 카드
    # ==========================================================================
    render_html(
        f"""
        <div class="result-page-header">
            <div class="result-page-title">우리 동네, 살기 괜찮을까?</div>
            <div class="result-page-sub">선택하신 조건을 바탕으로 주거비, 이동시간, 주변 생활 인프라를 종합 분석했어요.</div>
        </div>
        <div class="summary-bar">
            <div class="summary-chip-card">
                <div class="summary-chip-label">거주 예정 지역</div>
                <div class="summary-chip-val">{home_display}</div>
            </div>
            <div class="summary-chip-card">
                <div class="summary-chip-label">방문 예정 지역</div>
                <div class="summary-chip-val">{dest_display}</div>
            </div>
            <div class="summary-chip-card">
                <div class="summary-chip-label">이동수단</div>
                <div class="summary-chip-val">{mode_used}</div>
            </div>
        </div>
        """
    )

    # ==========================================================================
    # [도출 결과 01] 우리 동네 주거비
    # ==========================================================================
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
            선택하신 법정동은 최근 1년간 60㎡ 이하 소형 주택 전월세 실거래 내역이 없어 시세 수치가 <b>'정보 없음'</b>으로 표시됩니다.
        </div>
        """
    elif dep_na and pd.notna(home_row.get("전세매물_평균보증금", np.nan)):
        jeonse_only_dep, _ = fmt_money(home_row["전세매물_평균보증금"])
        rent_notice_html = f"""
        <div class="warn-banner">
            최근 1년간 월세 계약이 없고 <b>전세 계약(평균 보증금 {jeonse_only_dep})</b>만 등록된 지역이어서 월세 평균 보증금·월세는 '정보 없음'으로 표시됩니다.
        </div>
        """

    t_dandok, _ = fmt_money(home_row.get("단독다가구_평균환산월비", np.nan))
    t_yeonrip, _ = fmt_money(home_row.get("연립다세대_평균환산월비", np.nan))
    t_office, _ = fmt_money(home_row.get("오피스텔_평균환산월비", np.nan))
    jeonse_sub_txt = ""
    if has_rent_data and pd.notna(home_row.get("전세매물_평균보증금", np.nan)) and not dep_na:
        j_dep, _ = fmt_money(home_row["전세매물_평균보증금"])
        jeonse_sub_txt = f" (참고: 전세 계약 평균 보증금 {j_dep})"

    tx_badge = (
        f"최근 1년 실거래 {int(home_row['전체_거래건수']):,}건 분석"
        if has_rent_data
        else "최근 1년 실거래 데이터 없음"
    )

    render_html(
        f"""
        <div class="section-card">
            <div class="sec-head">
                <span class="sec-num">01</span>
                <span class="sec-title">우리 동네 주거비는 어느 정도일까?</span>
            </div>
            <div class="sec-caption">
                60㎡ 이하 소형 주택 기준 최근 1년 국토교통부 전월세 실거래 데이터를 요약했어요 · <b>{tx_badge}</b>
            </div>
            {rent_notice_html}

            <div class="rent-grid-3">
                <div class="metric-box">
                    <div>
                        <div class="metric-label">평균 보증금</div>
                        <div class="metric-value {'no-data' if dep_na else ''}">{dep_txt}</div>
                    </div>
                    <div class="metric-desc">월세 계약 매물의 초기 평균 보증금이에요.</div>
                </div>
                <div class="metric-box">
                    <div>
                        <div class="metric-label">평균 월세</div>
                        <div class="metric-value {'no-data' if mon_na else ''}">{mon_txt}</div>
                    </div>
                    <div class="metric-desc">보증금을 제외한 매월 명목 월세 평균이에요.</div>
                </div>
                <div class="metric-box">
                    <div>
                        <div class="metric-label">평균 건물 연식</div>
                        <div class="metric-value {'no-data' if age_na else ''}">{age_txt}</div>
                    </div>
                    <div class="metric-desc">거래된 소형 주택들의 평균 건축 경과 연수예요.</div>
                </div>
            </div>

            <div class="rent-grid-2">
                <div class="metric-box highlight">
                    <div>
                        <div class="metric-label">
                            평균 환산 월주거비
                            <span class="small-tag">(보증금 월 환산[연 4.5%] + 명목 월세)</span>
                        </div>
                        <div class="metric-value {'no-data' if avg_conv_na else ''}">{avg_conv_txt}</div>
                    </div>
                    <div class="metric-desc">전·월세 보증금을 월 단위로 환산해 합산한 전체 평균 월 주거비예요.</div>
                </div>
                <div class="metric-box highlight">
                    <div>
                        <div class="metric-label">
                            중위 환산 월주거비
                            <span class="small-tag">(보증금 월 환산[연 4.5%] + 명목 월세)</span>
                        </div>
                        <div class="metric-value {'no-data' if med_conv_na else ''}">{med_conv_txt}</div>
                    </div>
                    <div class="metric-desc">전체 매물을 주거비 순으로 줄 세웠을 때 정중앙에 해당하는 체감 시세예요.</div>
                </div>
            </div>

            <div class="sub-info-strip">
                • <b>분석 대상 주택 유형:</b> 단독·다가구, 연립·다세대, 오피스텔 (60㎡ 이하 소형 매물 대상){jeonse_sub_txt}<br>
                • <b>주택 유형별 평균 환산 월주거비:</b> 단독·다가구 <b>{t_dandok}</b> &nbsp;|&nbsp; 연립·다세대 <b>{t_yeonrip}</b> &nbsp;|&nbsp; 오피스텔 <b>{t_office}</b>
            </div>
        </div>
        """
    )

    # ==========================================================================
    # [도출 결과 02] 자주 방문하는 지역까지 이동시간
    # ==========================================================================
    dist_km, est_min, is_same_dong = calc_distance_and_time(home_row, dest_row, mode_used)
    mode_svg = SVG_ICONS["transit"] if mode_used == "대중교통" else SVG_ICONS["car"]

    if is_same_dong:
        dist_caption = "동일 법정동 내부 이동 (직선거리 0.2km 미만 · 실제 경로 기반이 아닌 근거리 생활권 추정값)"
    else:
        dist_caption = f"직선거리 약 {dist_km:.1f}km · 실제 도로·노선 경로 기반이 아닌 법정동 중심좌표 간 추정값"

    if mode_used == "대중교통":
        caution_msg = "대중교통 운행 간격 및 환승 대기시간에 따라 실제 이동시간은 약 5분 이상 차이가 발생할 수 있습니다."
    else:
        caution_msg = "출퇴근 시간대 및 도로 혼잡 상황에 따라 실제 이동시간은 달라질 수 있습니다."

    render_html(
        f"""
        <div class="section-card">
            <div class="sec-head">
                <span class="sec-num">02</span>
                <span class="sec-title">자주 방문하는 곳까지 얼마나 걸릴까?</span>
            </div>
            <div class="sec-caption">
                거주 예정 지역에서 자주 방문하는 지역까지 <b>{mode_used}</b> 이용 시 예상되는 평균 이동시간이에요.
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

    # ==========================================================================
    # [도출 결과 03] 우리 동네 생활 인프라 (교통 · 공원 · 상권)
    # ==========================================================================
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
            <div class="transit-icon-box" style="background:#E0F2FE;">{SVG_ICONS['subway']}</div>
            <div>
                <div class="transit-stat-label">법정동 내 지하철역 수</div>
                <div class="transit-stat-num">{sub_cnt:,}개</div>
            </div>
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
            <div class="station-tags-wrap">
                <div style="font-size:12.5px; font-weight:700; color:#0369A1; margin-bottom:4px;">법정동 내 위치한 지하철·경전철역 이름</div>
                <div>{st_pills}</div>
            </div>
            """
        else:
            near_km = float(home_row.get("최단지하철역_거리km", 0.0))
            station_detail_html = f"""
            <div style="margin-top:10px; font-size:12.8px; color:#64748B;">
                ※ 해당 법정동 행정경계 내 지하철역은 0개이며, 동네 중심에서 가장 가까운 역까지는 직선 약 <b>{near_km:.1f}km</b>입니다.
            </div>
            """

    # ② 공원 정보
    park_title_icon = (
        f'<img src="{park_img_uri}" style="width:22px; height:22px; object-fit:contain;" alt="공원"/>'
        if park_img_uri
        else SVG_ICONS["park"]
    )
    dong_parks = df_park[df_park["지역키"] == params["home_key"]].copy()
    if "공원면적" in dong_parks.columns:
        dong_parks = dong_parks.sort_values("공원면적", ascending=False)

    if len(dong_parks) > 0:
        park_items = []
        for _, prow in dong_parks.iterrows():
            p_name = str(prow["공원명"]) if pd.notna(prow.get("공원명")) else "이름 정보 없음"
            p_type = str(prow["공원구분"]) if pd.notna(prow.get("공원구분")) else "구분 정보 없음"
            raw_p_area = prow.get("공원면적", np.nan)
            p_area_str = (
                f"{float(raw_p_area):,.0f}㎡"
                if pd.notna(raw_p_area) and float(raw_p_area) > 0
                else "면적 정보 없음"
            )
            park_items.append(
                f"""
                <div class="park-item-card">
                    <div class="park-name">{p_name}</div>
                    <div class="park-meta">
                        <span class="park-type-badge">{p_type}</span>
                        <span class="park-area-txt">{p_area_str}</span>
                    </div>
                </div>
                """
            )
        park_body_html = f"""
        <div style="font-size:13px; color:#475569; margin-bottom:10px;">
            해당 법정동 내 산책 적합 공원 <b>총 {len(dong_parks)}곳</b> (여러 곳일 경우 아래 목록을 스크롤해 확인할 수 있어요)
        </div>
        <div class="park-scroll-box">
            {''.join(park_items)}
        </div>
        """
    else:
        park_body_html = """
        <div class="empty-info-box">
            해당 법정동 내 등록된 공원 정보가 없습니다.
        </div>
        """

    # ③ 상권 정보 (A. 다이소·올리브영 입점 여부 + B. 11개 생활업종 점포 수 그리드)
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
        icon_svg = SVG_ICONS.get(col_key, SVG_ICONS["store"])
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
            <div class="sec-head">
                <span class="sec-num">03</span>
                <span class="sec-title">주변에는 어떤 생활 인프라가 있을까?</span>
            </div>
            <div class="sec-caption">
                해당 법정동 내 대중교통 여건, 산책 가능한 도시공원, 일상 편의 상권 분포를 한눈에 확인해 보세요.
            </div>

            <!-- ① 교통 정보 -->
            <div class="infra-sub-card">
                <div class="infra-sub-title">{SVG_ICONS['bus']} <span>교통 정보</span></div>
                <div class="transit-grid">
                    <div class="transit-stat-card">
                        <div class="transit-icon-box">{SVG_ICONS['bus']}</div>
                        <div>
                            <div class="transit-stat-label">법정동 내 버스정류장 수</div>
                            <div class="transit-stat-num">{bus_cnt:,}개</div>
                        </div>
                    </div>
                    {subway_card_html}
                </div>
                {station_detail_html}
            </div>

            <!-- ② 공원 정보 -->
            <div class="infra-sub-card">
                <div class="infra-sub-title">{park_title_icon} <span>공원 정보</span></div>
                {park_body_html}
            </div>

            <!-- ③ 상권 정보 -->
            <div class="infra-sub-card" style="margin-bottom: 0;">
                <div class="infra-sub-title">{SVG_ICONS['store']} <span>상권 정보</span></div>

                <div style="font-size:13px; font-weight:700; color:#475569; margin-bottom:8px;">주요 브랜드 입점 여부</div>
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

                <div style="font-size:13px; font-weight:700; color:#475569; margin-bottom:8px;">생활밀착 업종별 점포 수</div>
                <div class="commerce-grid-3">
                    {''.join(comm_cards_html)}
                </div>
                <div class="footnote-txt">
                    ※ 소상공인시장진흥공단 상가(상권) 공공데이터 기준이며, 일부 본사 직영 대형매장은 소상공인 집계 기준상 포함되지 않을 수 있습니다.
                </div>
            </div>
        </div>
        """
    )

    # ==========================================================================
    # [도출 결과 04] 페이지 최하단 독립 영역: 인공신경망 기반 AI 가성비 진단
    # ==========================================================================
    with bordered_container():
        render_html(
            f"""
            <div class="ai-section-marker"></div>
            <div class="sec-head">
                <span class="sec-num" style="background:#0F766E;">04</span>
                <span>{SVG_ICONS['sparkle']}</span>
                <span class="sec-title">AI가 분석한 우리 동네 가성비는?</span>
            </div>
            <div class="sec-caption" style="margin-bottom: 14px; color:#334155;">
                생활 인프라 수준과 실제 주거 시세를 비교해 우리 동네의 주거 가성비를 진단해 드려요.
            </div>
            """
        )

        # ① 실행 전: 버튼만 간결하게 노출 (점수 및 결과 사전 노출 금지)
        if not st.session_state.ai_revealed:
            if st.button("✨ AI 가성비 진단 확인하기", type="primary", use_container_width=True, key="btn_reveal_ai"):
                st.session_state.ai_revealed = True
                st.rerun()
        else:
            # ② 버튼 클릭 후: 인공신경망 산출 결과 공개
            ai_score = home_row.get("AI_가성비점수", np.nan)
            ai_exp = home_row.get("AI_인프라기대_고비용확률", np.nan)
            ai_act = home_row.get("실제_고비용매물비율", np.nan)

            if not has_rent_data or pd.isna(ai_score) or pd.isna(ai_act):
                render_html(
                    """
                    <div class="empty-info-box" style="background:#FFFFFF; border:1.5px solid #CBD5E1; margin-bottom:16px;">
                        <div style="font-size:16px; font-weight:800; color:#334155;">분석 가능한 데이터가 없습니다.</div>
                        <div style="font-size:13.2px; color:#64748B; margin-top:4px;">
                            해당 법정동은 최근 1년 소형 주택 전월세 실거래 데이터가 없어 AI 가성비 점수를 산출하지 않습니다.
                        </div>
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
                            <div style="font-size:13px; font-weight:700; color:#64748B; margin-bottom:4px;">
                                AI 가성비 점수 ({home_display})
                            </div>
                            <div class="ai-score-big" style="color:{txt_color};">{sign_str}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:12.5px; color:#64748B; margin-bottom:6px; font-weight:600;">가성비 진단 결과</div>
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
                            <div class="ai-ab-val" style="color:{txt_color}; font-size:18px; line-height:1.45;">{diff_formula}</div>
                        </div>
                    </div>

                    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:11px 16px;
                                font-size:12.8px; color:#475569; margin-bottom:14px; display:flex; flex-wrap:wrap; gap:14px;">
                        <span><b>진단 기준:</b></span>
                        <span style="color:#0F766E; font-weight:700;">● +10점 이상: 가성비 우수</span>
                        <span style="color:#1D4ED8; font-weight:700;">● -10점 초과 ~ +10점 미만: 적정 균형</span>
                        <span style="color:#C2410C; font-weight:700;">● -10점 이하: 인프라 대비 고비용</span>
                    </div>
                    """
                )

            # ④ AI 분석 원리 안내 (접었다 펼 수 있는 설명 영역)
            with st.expander("AI는 어떻게 가성비를 판단할까요?"):
                render_html(
                    """
                    <div style="font-size:13.8px; color:#334155; line-height:1.65; padding:2px;">
                        AI가 해당 동네의 교통·공원·상권 등 생활 인프라를 바탕으로 예상한 주거비 수준과 실제 계약된 매물의 주거비 수준을 비교합니다.
                        인프라 수준에 비해 실제 주거비가 낮을수록 가성비 점수가 높아집니다.
                        <ul style="margin-top:10px; margin-bottom:4px; padding-left:18px; color:#475569; font-size:13.2px;">
                            <li><b>AI 예상 고비용 확률:</b> 생활 인프라를 기준으로 AI가 예상한 고비용 매물 비율</li>
                            <li><b>실제 고비용 매물 비율:</b> 최근 1년간 실제 계약된 매물 중 중위 시세 이상인 매물의 비율</li>
                            <li><b>가성비 점수:</b> AI 예상 비율에서 실제 비율을 뺀 값</li>
                        </ul>
                    </div>
                    """
                )

            # ⑤ 최하단 보너스 영역: 같은 시군구에서 가성비 좋은 동네 TOP 3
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
                <div style="margin-top: 22px; margin-bottom: 8px; padding-top: 18px; border-top: 1px dashed #99F6E4;">
                    <div style="font-size:18px; font-weight:800; color:#0F172A; margin-bottom:3px;">
                        같은 시군구에서 가성비 좋은 동네 TOP 3
                    </div>
                    <div style="font-size:13.2px; color:#64748B;">
                        <b>{cur_sido} {cur_sgg}</b> 내 다른 법정동 중 인프라 대비 주거비가 합리적인 추천 지역이에요.
                    </div>
                </div>
                """
            )

            if len(top3_df) == 0:
                render_html(
                    f"""
                    <div class="empty-info-box">
                        동일 시군구({cur_sgg}) 내 추가로 추천 가능한 가성비(+0점 이상) 법정동 데이터가 없습니다.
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

                    with st.expander(f"{rank_idx}위 '{t_dong}' 요약 미리보기 및 상세 결과 전환"):
                        render_html(
                            f"""
                            <div style="font-size:13.4px; color:#334155; line-height:1.65; margin-bottom:10px;">
                                • <b>주거 시세 요약:</b> 평균 환산 월주거비 <b>{t_conv}</b> (평균 보증금 {t_dep} / 평균 월세 {t_mon})<br>
                                • <b>생활 인프라 요약:</b> 버스정류장 <b>{int(trow['버스정류장_수'])}개</b> · 산책공원 <b>{int(trow['산책공원_수'])}곳</b> · 편의점 <b>{int(trow['편의점'])}개</b> · 일상식당 <b>{int(trow['일상식당'])}개</b><br>
                                • <b>AI 가성비 비교:</b> 인프라 기대 고비용확률 <b>{float(trow['AI_인프라기대_고비용확률']):.1f}%</b> vs 실제 고비용 비율 <b>{float(trow['실제_고비용매물비율']):.1f}%</b>
                            </div>
                            """
                        )
                        st.button(
                            f"'{cur_sgg} {t_dong}' 상세 분석 결과 바로 보기",
                            key=f"btn_switch_{t_key}",
                            use_container_width=True,
                            on_click=switch_to_recommended_dong,
                            args=(str(trow["시도"]), str(trow["시군구"]), t_dong, t_key),
                        )


if __name__ == "__main__":
    main()
