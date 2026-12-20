# Reality Check｜AI 資訊可信度分析助手

## 專案目標
協助使用者把新聞、文章或社群貼文拆解成可查證的事實主張，搜尋外部資料，整理證據並產生初步查證報告。

## MVP 功能
1. 輸入待查證文字
2. LLM 擷取最多 5 個事實主張
3. Tavily 搜尋每個主張的外部資料
4. LLM 根據搜尋摘要給出四種初步判斷
5. 顯示理由、限制與來源連結

## 本機執行
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
設定環境變數 `GROQ_API_KEY` 與 `TAVILY_API_KEY` 後執行：
```bash
python app.py
```

## 安全提醒
- 不要將 API Key 寫死在程式碼或上傳到 GitHub。
- 部署時請使用平台提供的 Secrets / Environment Variables。
- 搜尋摘要可能不完整；系統結果是初步分析，必須人工開啟來源核對。

## 技術
Python、Gradio、Groq API、Tavily Search API、Pandas。
