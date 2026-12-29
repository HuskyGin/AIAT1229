import json

import pandas as pd
import streamlit as st

from supabase_connection import get_supabase_client


st.set_page_config(page_title="QA 資料表檢視", layout="wide")


@st.cache_data(ttl=60)
def load_sample():
    response = (
        get_supabase_client()
        .table("qa_512")
        .select("*", count="exact")
        .order("id")
        .limit(10)
        .execute()
    )
    return response.count, response.data


st.title("qa_512 資料表檢視")
st.caption("Supabase · public.qa_512")
if st.button("重新整理資料"):
    load_sample.clear()

try:
    total, rows = load_sample()
except Exception as error:
    st.error(f"資料表讀取失敗：{error}")
    st.stop()

if not rows:
    st.warning("目前沒有可讀取的資料，請確認資料匯入及 RLS 設定。")
    st.stop()

st.success("Supabase 連線成功")
sample = rows[0]
raw_embedding = sample.get("embedding")
embedding = json.loads(raw_embedding) if isinstance(raw_embedding, str) else raw_embedding
dimension = len(embedding) if isinstance(embedding, list) else 0

metrics = st.columns(3)
metrics[0].metric("資料筆數", total if total is not None else "—")
metrics[1].metric("欄位數", len(sample))
metrics[2].metric("向量維度（首筆）", dimension)

st.subheader("欄位結構")
st.caption("欄位取自實際 API 回傳，SQL 型態依建表定義標示。")
expected = {
    "id": ("integer", "問答編號"),
    "question": ("text", "問題內容"),
    "answer": ("text", "回答內容"),
    "embedding": ("vector(512)", "問題的語義向量"),
}
structure = []
for name, value in sample.items():
    sql_type, description = expected.get(name, ("—", ""))
    structure.append({
        "欄位名稱": name,
        "預期 SQL 型態": sql_type,
        "API 回傳型態": type(value).__name__,
        "用途": description,
    })
st.dataframe(pd.DataFrame(structure), hide_index=True, width="stretch")

st.subheader("資料預覽")
st.caption(f"依 ID 排序顯示前 {len(rows)} 筆問答。")
preview = pd.DataFrame(rows).drop(columns=["embedding"], errors="ignore")
st.dataframe(preview, hide_index=True, width="stretch", column_config={
    "id": st.column_config.NumberColumn("ID", width="small"),
    "question": st.column_config.TextColumn("問題", width="medium"),
    "answer": st.column_config.TextColumn("回答", width="large"),
})

with st.expander("檢視單筆向量內容"):
    selected = st.selectbox("選擇資料 ID", [row["id"] for row in rows])
    row = next(row for row in rows if row["id"] == selected)
    raw_vector = row.get("embedding")
    vector = json.loads(raw_vector) if isinstance(raw_vector, str) else raw_vector
    st.write(row["question"])
    if isinstance(vector, list):
        st.caption(f"共 {len(vector)} 維")
        st.dataframe(pd.DataFrame({
            "維度": range(1, len(vector) + 1),
            "向量值": vector,
        }), hide_index=True, width="stretch")
    else:
        st.warning("此筆資料沒有可檢視的向量。")
