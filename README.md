# AI 線上客服系統

使用 Streamlit 製作的中文室內裝修客服 APP。使用者輸入問題後，系統會先將它轉換成 512 維 Float32 向量，再搜尋 Supabase 知識庫並回傳最相似的既有問答。

## 功能

- 聊天式介面、對話紀錄、送出查詢及清除對話。
- 中文 512 維語義搜尋，顯示對應問題、餘弦相似度，以及每次查詢的完整 512 維向量。
- 可展開其他相關問答，低於相似度門檻時提示使用者補充問題。
- 資料表檢視頁可確認 Supabase 連線、欄位及向量內容。

## 技術架構

| 元件 | 技術 |
| --- | --- |
| 操作介面 | Streamlit |
| 語義模型 | BAAI/bge-small-zh-v1.5 |
| 向量維度 | 512 |
| 資料庫 | Supabase PostgreSQL / pgvector |
| 資料表 | public.qa_512 |
| 相似度 | Cosine Similarity |

系統從 Supabase 讀取問答及向量，將資料快取五分鐘。查詢分為下列步驟。

1. 使用者輸入中文問題並按下「送出查詢」。
2. `encode_question()` 使用與資料庫相同版本的模型，將問題轉換並驗證為 512 維 Float32 向量。
3. `search_answers()` 將查詢向量與知識庫的向量計算餘弦相似度，依序取出最高分的問答。
4. 在聊天介面回傳答案與相似度，並提供「檢視本次查詢向量」查看全部 512 個數值。

展示用門檻為 0.65，最高分低於門檻時回傳提示。此門檻可依實際問答評估調整，無法用來代表答案正確率。

## 專案檔案

| 檔案 | 用途 |
| --- | --- |
| `main.py` | 聊天介面、512 維查詢向量化、知識庫與語義搜尋 |
| `app.py` | 相容舊版啟動方式，轉呼叫 `main.py` |
| `supabase_connection.py` | Supabase 連線與命令列讀取測試 |
| `test_page.py` | 資料表結構檢視 |
| `requirements.txt` | Python 相依套件 |
| `csv/qa_512.csv` | 原始問答與向量資料 |
| `supabase_sql/qa_512_single_run.sql` | 建立並匯入 Supabase 知識庫 |
| `supabase_sql/32_enable_read_access.sql` | 設定公開唯讀權限 |

## 本機執行

使用 Python 3.13。若尚未建立虛擬環境，於 PowerShell 執行：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

於 Supabase 專案的 SQL Editor 執行 `supabase_sql/qa_512_single_run.sql` 及 `supabase_sql/32_enable_read_access.sql`。已完成資料庫匯入及權限設定時可以略過。公開唯讀權限適用於此教學問答知識庫。

在專案根目錄建立 `.env`，填入 Supabase 專案的根網址和 Publishable key。

```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_PUBLISHABLE_KEY=sb_publishable_your_key
```

執行連線測試與啟動 APP。

```powershell
.\.venv\Scripts\python.exe supabase_connection.py
.\.venv\Scripts\python.exe -m streamlit run main.py
```

瀏覽器開啟 `http://localhost:8501`。第一次進行搜尋時，程式會從 Hugging Face 下載語義模型，之後重複使用快取。

## 部署至 Streamlit Community Cloud

1. 將專案程式碼與 `requirements.txt` 推送至 GitHub 儲存庫。
2. 在 Streamlit Community Cloud 選擇儲存庫、分支與入口檔案 `main.py`。
3. 於 Advanced settings 設定 Python 3.13，並在 Secrets 貼上以下內容。

   ```toml
   SUPABASE_URL = "https://your-project.supabase.co"
   SUPABASE_PUBLISHABLE_KEY = "sb_publishable_your_key"
   ```

4. 執行 Deploy。首次部署需安裝 CPU 版 PyTorch，首次查詢需下載語義模型。

`.env` 與 `.streamlit/secrets.toml` 均已加入 `.gitignore`。部署時使用 Publishable key 搭配資料表的唯讀 RLS 政策即可。

官方部署文件：[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Secrets 管理](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## 使用提醒

本模型僅供教學展示。客服回答引用現有問答知識庫，實際裝修價格、施工規格及專業判斷請以專業人員的確認為準。
