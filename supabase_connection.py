import os
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client


def get_supabase_client() -> Client:
    load_dotenv(Path(__file__).with_name(".env"))
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
        or os.getenv("SUPABASE_KEY", "").strip()
    )

    # 雲端部署使用 Streamlit Secrets，本機則以 .env 或環境變數為主。
    if not url or not key:
        import streamlit as st

        try:
            url = url or st.secrets.get("SUPABASE_URL", "")
            key = key or st.secrets.get("SUPABASE_PUBLISHABLE_KEY", "")
        except FileNotFoundError:
            pass

    if not url or not key:
        raise ValueError("請先在 .env 或 Streamlit Secrets 設定 SUPABASE_URL 與 SUPABASE_PUBLISHABLE_KEY。")

    return create_client(url, key)


def main() -> None:
    client = get_supabase_client()
    response = (
        client.table("qa_512")
        .select("id, question, answer", count="exact")
        .order("id")
        .limit(5)
        .execute()
    )

    print(f"qa_512 可讀取筆數：{response.count}")
    if not response.data:
        print("目前無可讀取資料，請確認資料已匯入且 RLS 允許讀取。")
        return

    for row in response.data:
        print(f"\n[{row['id']}] {row['question']}\n{row['answer']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"連線測試失敗：{error}") from None
