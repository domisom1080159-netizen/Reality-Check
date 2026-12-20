import os
import json
import re
from typing import Any

import gradio as gr
import pandas as pd
from groq import Groq
from tavily import TavilyClient

LABELS = ["Supported", "Refuted", "Mixed", "Insufficient Evidence"]

def get_clients():
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not groq_key or not tavily_key:
        raise RuntimeError("尚未設定 GROQ_API_KEY 或 TAVILY_API_KEY。請在部署平台的 Secrets / Environment Variables 設定。")
    return Groq(api_key=groq_key), TavilyClient(api_key=tavily_key)

def ask_llm(client: Groq, prompt: str) -> str:
    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=[
            {"role": "system", "content": "你是謹慎的事實查證助理。只能根據使用者提供的證據分析；不可捏造來源、網址、日期或研究。資料不足時必須明確說明。輸出必須符合要求的 JSON。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content or ""

def extract_claims(llm: Groq, article: str) -> list[str]:
    raw = ask_llm(
    llm,
    "請從以下文字擷取最多 5 個可透過公開資料查證的事實主張。"
    "必須完整理解上下文，不可只依照單一詞語的字面意思推論。"
    "特別注意新聞標題中的簡稱、雙關、慣用語及法律用語。"
    "例如「逃死」通常是指逃過死刑判決，不代表逃亡過程中死亡。"
    "不得新增原文沒有提到的事件、人物行為或因果關係。"
    "每個主張都必須能在原文找到明確依據。"
    "若原文有歧義，請保留原文語意，不要自行猜測。"
    "不要擷取意見、預測或純情緒。"
    "若沒有可查證主張，回傳空陣列。"
    "只回傳 JSON 陣列字串，例如 [\"主張一\", \"主張二\"]。\n\n"
    f"文字：\n{article}"
)

    try:
        data = json.loads(raw[raw.find("["):raw.rfind("]")+1])
        return [str(x).strip() for x in data if str(x).strip()][:5]
    except Exception:
        raise ValueError("模型未回傳有效的主張 JSON，請稍後重試。")


def search_evidence(tavily: TavilyClient, claim: str) -> list[dict[str, Any]]:
    result = tavily.search(
        query=claim,
        search_depth="basic",
        max_results=3,
        include_answer=False
    )

    evidence = []

    for item in result.get("results", []):
        evidence.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "content": (item.get("content") or "")[:500]
        })

    return evidence
    

def verify_claim(llm: Groq, claim: str, sources: list[dict[str, Any]]) -> dict:
    evidence = []
    for s in sources:
        evidence.append({
            "title": s.get("title", ""),
            "url": s.get("url", ""),
            "content": s.get("content", ""),
            "score": s.get("score", None),
        })
    prompt = f"""
請只根據以下搜尋證據查證主張。若證據互相矛盾，選 Mixed；若不足以判斷，選 Insufficient Evidence。
狀態只能是 Supported、Refuted、Mixed、Insufficient Evidence。
不要把搜尋摘要當成已完整閱讀原文；不要推測來源沒有提供的資訊。
請回傳 JSON 物件，欄位為 verdict、reason、supporting_evidence、contradicting_evidence、limitations。
supporting_evidence 與 contradicting_evidence 都是字串陣列。

主張：{claim}

搜尋證據：
{json.dumps(evidence, ensure_ascii=False)}
"""
    raw = ask_llm(llm, prompt)
    try:
        obj = json.loads(raw[raw.find("{"):raw.rfind("}")+1])
        if obj.get("verdict") not in LABELS:
            raise ValueError("invalid verdict")
        return obj
    except Exception:
        return {
            "verdict": "Insufficient Evidence",
            "reason": "模型未能產生符合格式的查證結果，因此不做確定判斷。",
            "supporting_evidence": [],
            "contradicting_evidence": [],
            "limitations": "請重新執行，並人工檢查搜尋來源。"
        }

def run_check(article: str):
    if not article or len(article.strip()) < 20:
        return "請輸入至少 20 個字的待查證內容。", pd.DataFrame(), "尚未執行"
    try:
        llm, tavily = get_clients()
        claims = extract_claims(llm, article)
        if not claims:
            return "沒有找到明確可查證的事實主張。", pd.DataFrame(), "請嘗試提供包含具體事實的文字。"

        report_rows = []
        details = []
        for idx, claim in enumerate(claims, 1):
            sources = search_evidence(tavily, claim)
            result = verify_claim(llm, claim, sources)
            details.append(
                f"## 主張 {idx}\n**{claim}**\n\n"
                f"**判斷：{result['verdict']}**\n\n"
                f"**理由：** {result.get('reason', '')}\n\n"
                f"**限制：** {result.get('limitations', '')}\n"
            )
            for s in sources:
                report_rows.append({
                    "主張": claim,
                    "判斷": result["verdict"],
                    "來源標題": s.get("title", ""),
                    "摘要": s.get("content", ""),
                    "網址": s.get("url", ""),
                })
        return "\n\n---\n\n".join(details), pd.DataFrame(report_rows), "查證完成。請人工開啟來源確認原文、日期與上下文。"
    except Exception as e:
        return f"執行失敗：{e}", pd.DataFrame(), "請檢查 API 金鑰、網路連線與服務額度。"

with gr.Blocks(title="Reality Check｜AI 資訊可信度分析助手", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Reality Check｜AI 資訊可信度分析助手\n"
        "貼上新聞、文章或社群貼文，系統會擷取可查證主張、搜尋外部資料並整理初步分析。\n\n"
        "> 本工具提供研究輔助，不保證判斷絕對正確。請點開原始來源自行核對。"
    )
    with gr.Row():
        article = gr.Textbox(
            label="待查證內容",
            placeholder="請貼上想查證的新聞、文章或社群貼文……",
            lines=9,
            scale=4,
        )
    run_btn = gr.Button("開始查證", variant="primary")
    status = gr.Markdown("尚未執行")
    result = gr.Markdown(label="查證分析")
    sources = gr.Dataframe(
        headers=["主張", "判斷", "來源標題", "摘要", "網址"],
        label="搜尋證據與來源",
        interactive=False,
        wrap=True,
    )
    run_btn.click(run_check, inputs=article, outputs=[result, sources, status])
    gr.Markdown("### 判斷標籤說明\n- **Supported**：目前找到的證據支持主張。\n- **Refuted**：目前找到的證據反駁主張。\n- **Mixed**：證據互相矛盾或只有部分成立。\n- **Insufficient Evidence**：目前證據不足，無法可靠判斷。")

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
