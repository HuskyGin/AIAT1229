import json
import logging

import numpy as np
import streamlit as st

from supabase_connection import get_supabase_client


MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# 鎖定建立 qa_512 資料集時使用的模型版本，確保查詢與資料庫向量相容。
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
EMBEDDING_DIMENSION = 512
MIN_SIMILARITY = 0.65
GREETING = "您好！我是室內裝修 AI 客服。您可以詢問裝修預算、施工流程、材料選擇或驗收等問題。"
logger = logging.getLogger(__name__)

@st.cache_resource
def load_model():
    """載入與資料庫向量相同的模型，第一次部署時自動下載。"""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device="cpu")


@st.cache_data(ttl=300, show_spinner=False)
def load_knowledge_base():
    """分頁讀取 Supabase 問答，快取五分鐘以減少網路請求。"""
    client = get_supabase_client()
    rows = []
    page_size = 500

    while True:
        response = (
            client.table("qa_512")
            .select("id, question, answer, embedding", count="exact")
            .order("id")
            .range(len(rows), len(rows) + page_size - 1)
            .execute()
        )
        rows.extend(response.data)
        if not response.data or (response.count is not None and len(rows) >= response.count):
            break

    if not rows:
        raise ValueError("qa_512 沒有可讀取的資料。")

    # pgvector 經過 Data API 回傳時可能是 JSON 字串，將它轉為 Float32 矩陣。
    vectors = np.asarray([
        json.loads(row["embedding"]) if isinstance(row["embedding"], str)
        else row["embedding"]
        for row in rows
    ], dtype=np.float32)

    if vectors.shape != (len(rows), EMBEDDING_DIMENSION) or not np.isfinite(vectors).all():
        raise ValueError("資料表含有無效的向量或向量維度不符。")

    # 先做 L2 正規化，查詢時只需要矩陣內積即可計算餘弦相似度。
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("資料表含有長度為零的向量。")

    knowledge_base = [
        {"id": row["id"], "question": row["question"], "answer": row["answer"]}
        for row in rows
    ]
    return knowledge_base, vectors / norms


def encode_question(question):
    """步驟一：將使用者的中文問題轉為正規化的 512 維 Float32 向量。"""
    query = np.asarray(
        load_model().encode(question, normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )
    if query.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(query).all():
        raise ValueError("查詢向量無效或維度不為 512。")
    if np.linalg.norm(query) == 0:
        raise ValueError("查詢向量長度為零。")
    return query


def search_answers(query, rows, vectors):
    """步驟二：以 512 維查詢向量計算餘弦相似度，取出前三筆相關問答。"""

    scores = np.clip(vectors @ query, -1.0, 1.0)
    indices = np.argsort(-scores, kind="stable")[:3]
    return [
        {**rows[index], "similarity": float(scores[index])}
        for index in indices
        if scores[index] >= MIN_SIMILARITY
    ]


def show_customer_service():
    # 客服頁使用原生聊天元件，搭配樣式將使用者與客服訊息排列於兩側。
    st.markdown("""
        <style>
        .block-container {
            max-width: 960px;
            padding-top: 2.2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stChatMessage"] {
            align-items: flex-start;
            justify-content: flex-start;
            width: 100%;
            background: transparent;
            padding: .7rem .3rem;
        }
        [data-testid="stChatMessageContent"] {
            flex: 0 1 auto;
            /* Streamlit 預設使用 margin: auto，會讓訊息氣泡置中。 */
            margin: 0;
            width: fit-content;
            min-width: 0;
            max-width: 88%;
            background: #eaf3f2;
            color: #183a39;
            border: 1px solid #d4e6e3;
            border-radius: 5px 18px 18px 18px;
            padding: .85rem 1rem;
            overflow-wrap: anywhere;
        }
        [data-testid="stChatMessageContent"] p,
        [data-testid="stChatMessageContent"] span {
            color: inherit;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            flex-direction: row-reverse;
            justify-content: flex-start;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
            margin-left: auto;
            margin-right: 0;
            background: #195d60;
            color: #ffffff;
            border-color: #195d60;
            border-radius: 18px 5px 18px 18px;
        }
        button[kind="primaryFormSubmit"] {
            background-color: #195d60;
            border-color: #195d60;
            color: white;
            border-radius: .65rem;
            font-weight: 600;
        }
        button[kind="primaryFormSubmit"]:hover {
            background-color: #124b4e;
            border-color: #124b4e;
        }
        @media (max-width: 640px) {
            .block-container { padding-top: 1.2rem; }
            [data-testid="stChatMessageContent"] { max-width: 92%; }
        }
        </style>
    """, unsafe_allow_html=True)

    st.title("AI 線上客服系統")
    st.write("遇到室內裝修問題嗎？輸入您的問題，系統會轉換成 512 維語義向量，從問答知識庫搜尋最合適的回答。")

    # 每位訪客使用獨立的 Streamlit Session State 保存對話。
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [{"role": "assistant", "content": GREETING}]

    try:
        with st.spinner("正在連接問答知識庫……"):
            rows, vectors = load_knowledge_base()
    except Exception as error:
        logger.warning("無法讀取 QA 資料：%s", type(error).__name__)
        st.error("目前無法讀取客服知識庫，請確認 Supabase 連線資訊與資料表讀取權限。")
        st.info("使用提醒：此模型僅供教學展示。")
        return

    status, actions = st.columns([4, 1])
    status.caption(f"🟢 客服在線　·　{len(rows)} 筆室內裝修問答")
    if actions.button("清除對話", width="stretch"):
        st.session_state.chat_messages = [{"role": "assistant", "content": GREETING}]
        st.rerun()

    # 固定高度並自動捲動，讓最新訊息出現在聊天區底部。
    with st.container(height=430, border=True, autoscroll=True):
        for message in st.session_state.chat_messages:
            role = message["role"]
            with st.chat_message(role):
                st.write(message["content"])
                query_vector = message.get("query_vector")
                if query_vector is not None:
                    st.caption(f"查詢向量：{len(query_vector)} 維 · Float32")
                matches = message.get("matches", [])
                if matches:
                    best = matches[0]
                    st.caption(f"對應問題：{best['question']} · 相似度 {best['similarity']:.3f}")
                    if len(matches) > 1:
                        with st.expander("其他相關問答"):
                            for match in matches[1:]:
                                st.markdown(f"**{match['question']}**")
                                st.write(match["answer"])
                                st.caption(f"相似度 {match['similarity']:.3f}")
                if query_vector is not None:
                    with st.expander("檢視本次查詢向量"):
                        st.dataframe({
                            "維度": list(range(1, len(query_vector) + 1)),
                            "向量值": query_vector,
                        }, hide_index=True, width="stretch", height=240)

    with st.form("customer_question", clear_on_submit=True):
        field, action = st.columns([5, 1], vertical_alignment="center")
        question = field.text_input(
            "想查詢的問題",
            placeholder="例如：老屋翻新要準備多少預算？",
            label_visibility="collapsed",
            max_chars=500,
        )
        submitted = action.form_submit_button("送出查詢", type="primary", width="stretch")

    if submitted:
        question = question.strip()
        if not question:
            st.warning("請先輸入想查詢的問題。")
        else:
            # 先將輸入轉為向量，再進行相似度搜尋，並保存在本次對話中。
            query_vector = None
            with st.spinner("正在轉換 512 維向量並搜尋答案……"):
                try:
                    query = encode_question(question)
                    query_vector = query.tolist()
                    matches = search_answers(query, rows, vectors)
                    answer = matches[0]["answer"] if matches else (
                        "目前沒有找到足夠相似的問答。您可以補充裝修需求、施工項目或問題細節，再試一次。"
                    )
                except Exception as error:
                    logger.warning("語義搜尋失敗：%s", type(error).__name__)
                    matches = []
                    answer = "目前無法完成語義搜尋，請稍後再試。"

            st.session_state.chat_messages.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "matches": matches,
                 "query_vector": query_vector},
            ])
            st.rerun()

    st.divider()
    st.markdown("**使用提醒**")
    st.caption("此模型僅供教學展示。回答來自既有室內裝修問答資料，實際報價與工程規格請洽專業人員確認。")


def main():
    """設定 Streamlit APP，並提供客服及資料表檢視的導覽。"""
    st.set_page_config(
        page_title="AI 線上客服系統",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    page = st.navigation([
        st.Page(show_customer_service, title="線上客服", default=True),
        st.Page("test_page.py", title="資料表檢視", url_path="table"),
    ], position="top")
    page.run()


if __name__ == "__main__":
    main()
