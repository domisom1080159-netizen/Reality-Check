
import os
import json
import re
from typing import Any

import gradio as gr
import pandas as pd
from groq import Groq
from tavily import TavilyClient


# ==========================================
# 基本設定
# ==========================================

LABELS = [
    "Supported",
    "Refuted",
    "Mixed",
    "Insufficient Evidence"
]

MAX_ARTICLE_LENGTH = 6000
MAX_CLAIMS = 3
MAX_SEARCH_RESULTS = 2
MAX_CONTENT_LENGTH = 300
MAX_OUTPUT_TOKENS = 600


# ==========================================
# API 連線
# ==========================================

def get_clients():
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

    if not groq_key:
        raise RuntimeError("尚未設定 GROQ_API_KEY。")

    if not tavily_key:
        raise RuntimeError("尚未設定 TAVILY_API_KEY。")

    return (
        Groq(api_key=groq_key),
        TavilyClient(api_key=tavily_key)
    )


# ==========================================
# LLM 呼叫
# ==========================================

def ask_llm(client: Groq, prompt: str) -> str:

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b"
    ).strip()

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一位謹慎且客觀的事實查證助理。"
                    "必須遵守使用者提供的資料，不可捏造來源、網址、"
                    "日期、研究或證據。"
                    "如果資料不足，必須明確表示證據不足。"
                    "回答必須符合指定的 JSON 格式。"
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    return response.choices[0].message.content or ""


# ==========================================
# JSON 解析
# ==========================================

def parse_json_array(raw: str):

    match = re.search(r"\[[\s\S]*\]", raw)

    if not match:
        raise ValueError("找不到有效的 JSON 陣列。")

    return json.loads(match.group(0))


def parse_json_object(raw: str):

    match = re.search(r"\{[\s\S]*\}", raw)

    if not match:
        raise ValueError("找不到有效的 JSON 物件。")

    return json.loads(match.group(0))


# ==========================================
# 擷取可查證主張
# ==========================================

def extract_claims(llm: Groq, article: str) -> list[str]:

    prompt = f"""
請從以下新聞、文章或社群文字中，擷取最多 {MAX_CLAIMS} 個
可以透過公開資料查證的具體事實主張。

請遵守以下規則：

1. 必須完整理解原文上下文，不可只看單一詞語。
2. 不得新增原文沒有提到的事件、人物行為或因果關係。
3. 不得把推測、意見、情緒或預測當成事實。
4. 每個主張都必須能在原文找到明確依據。
5. 若原文有歧義，不可自行猜測。
6. 特別注意新聞標題中的簡稱、雙關、慣用語及法律用語。
7. 必須保留原文真正想表達的語意。

重要語意範例：

「逃死」通常是指逃過死刑判決，
不代表逃亡過程中死亡。

「免死」是指未被判處死刑，
不代表當事人死亡。

請不要因為看到「逃」、「死」等字詞，
就自行推論人物死亡或逃亡。

如果原文沒有明確可查證的事實主張，
請回傳空陣列。

只回傳 JSON 陣列，不要加入其他文字。

格式：
["主張一", "主張二"]

待分析文字：
{article}
"""

    raw = ask_llm(llm, prompt)

    try:
        data = parse_json_array(raw)

        if not isinstance(data, list):
            raise ValueError("回傳格式不是陣列。")

        claims = []

        for item in data:
            claim = str(item).strip()

            if claim and claim not in claims:
                claims.append(claim)

        return claims[:MAX_CLAIMS]

    except Exception as e:
        raise ValueError(
            f"模型未回傳有效的主張 JSON：{e}"
        )


# ==========================================
# 網路搜尋證據
# ==========================================

def search_evidence(
    tavily: TavilyClient,
    claim: str
) -> list[dict[str, Any]]:

    result = tavily.search(
        query=claim,
        search_depth="basic",
        max_results=MAX_SEARCH_RESULTS,
        include_answer=False
    )

    evidence = []

    for item in result.get("results", []):

        content = item.get("content") or ""

        evidence.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "content": content[:MAX_CONTENT_LENGTH]
        })

    return evidence


# ==========================================
# 主張查證
# ==========================================

def verify_claim(
    llm: Groq,
    claim: str,
    sources: list[dict[str, Any]]
) -> dict:

    evidence = []

    for source in sources:

        evidence.append({
            "title": source.get("title", ""),
            "url": source.get("url", ""),
            "content": source.get("content", "")
        })

    evidence_text = json.dumps(
        evidence,
        ensure_ascii=False
    )

    prompt = f"""
你是一位嚴謹的事實查證分析員。

請只根據以下搜尋結果判斷主張。

主張：
{claim}

搜尋證據：
{evidence_text}

判斷規則：

Supported：
目前找到的證據支持主張。

Refuted：
目前找到的證據明確反駁主張。

Mixed：
證據互相矛盾，或主張只有部分成立。

Insufficient Evidence：
搜尋資料不足，無法可靠判斷。

其他重要規則：

1. 不可捏造搜尋結果沒有提供的資訊。
2. 不可把搜尋摘要當成已完整閱讀原文。
3. 不可只因搜尋不到資料就判定主張為假。
4. 如果來源與主張無關，不可將其當作支持證據。
5. 如果來源內容不足，應選擇 Insufficient Evidence。
6. 理由必須與實際搜尋證據一致。
7. supporting_evidence 和 contradicting_evidence
   必須使用搜尋結果中實際存在的標題或內容。
8. 不可自行編造網址。

請只回傳 JSON 物件，不要加入 Markdown 或其他說明。

JSON 格式：

{{
    "verdict": "Supported",
    "reason": "判斷理由",
    "supporting_evidence": [],
    "contradicting_evidence": [],
    "limitations": "資料限制"
}}
"""

    raw = ask_llm(llm, prompt)

    try:

        obj = parse_json_object(raw)

        verdict = obj.get("verdict")

        if verdict not in LABELS:
            raise ValueError("無效的判斷標籤。")

        return {
            "verdict": verdict,
            "reason": str(obj.get("reason", "未提供判斷理由。")),
            "supporting_evidence": obj.get(
                "supporting_evidence", []
            ),
            "contradicting_evidence": obj.get(
                "contradicting_evidence", []
            ),
            "limitations": str(
                obj.get("limitations", "仍需人工核對原始來源。")
            )
        }

    except Exception:

        return {
            "verdict": "Insufficient Evidence",
            "reason": "模型未能產生有效的查證結果，因此不做確定判斷。",
            "supporting_evidence": [],
            "contradicting_evidence": [],
            "limitations": "請重新執行，並人工檢查搜尋來源。"
        }


# ==========================================
# 執行完整查證流程
# ==========================================

def run_check(article: str):

    if not article or len(article.strip()) < 20:

        return (
            "請輸入至少 20 個字的待查證內容。",
            pd.DataFrame(),
            "尚未執行"
        )

    if len(article) > MAX_ARTICLE_LENGTH:

        return (
            f"文章太長，請縮短至 {MAX_ARTICLE_LENGTH} 個字元以內。",
            pd.DataFrame(),
            "為避免超過模型 Token 額度，已停止執行。"
        )

    try:

        llm, tavily = get_clients()

        # 第一步：擷取主張
        claims = extract_claims(llm, article)

        if not claims:

            return (
                "沒有找到明確可查證的事實主張。",
                pd.DataFrame(),
                "請提供包含具體事實的文字。"
            )

        report_rows = []
        details = []

        # 第二步：逐一搜尋與查證
        for idx, claim in enumerate(claims, 1):

            try:

                sources = search_evidence(
                    tavily,
                    claim
                )

                if sources:

                    result = verify_claim(
                        llm,
                        claim,
                        sources
                    )

                else:

                    result = {
                        "verdict": "Insufficient Evidence",
                        "reason": "目前沒有找到可用的搜尋結果。",
                        "supporting_evidence": [],
                        "contradicting_evidence": [],
                        "limitations": "搜尋結果不足，無法進行可靠判斷。"
                    }

                details.append(
                    f"## 主張 {idx}\n"
                    f"**{claim}**\n\n"
                    f"**判斷：{result['verdict']}**\n\n"
                    f"**理由：** {result['reason']}\n\n"
                    f"**支持證據：** "
                    f"{', '.join(map(str, result['supporting_evidence'])) or '無'}\n\n"
                    f"**反駁證據：** "
                    f"{', '.join(map(str, result['contradicting_evidence'])) or '無'}\n\n"
                    f"**限制：** {result['limitations']}\n"
                )

                # 第三步：整理搜尋來源
                if sources:

                    for source in sources:

                        report_rows.append({
                            "主張": claim,
                            "判斷": result["verdict"],
                            "來源標題": source.get("title", ""),
                            "摘要": source.get("content", ""),
                            "網址": source.get("url", "")
                        })

                else:

                    report_rows.append({
                        "主張": claim,
                        "判斷": result["verdict"],
                        "來源標題": "沒有找到來源",
                        "摘要": "",
                        "網址": ""
                    })

            except Exception as e:

                details.append(
                    f"## 主張 {idx}\n"
                    f"**{claim}**\n\n"
                    f"**判斷：Insufficient Evidence**\n\n"
                    f"**理由：** 此主張執行查證時發生錯誤。\n\n"
                    f"**錯誤資訊：** {str(e)}\n"
                )

                report_rows.append({
                    "主張": claim,
                    "判斷": "Insufficient Evidence",
                    "來源標題": "查證失敗",
                    "摘要": str(e),
                    "網址": ""
                })

        # 第四步：輸出結果
        return (
            "\n\n---\n\n".join(details),
            pd.DataFrame(report_rows),
            "查證完成。請人工開啟來源確認原文、日期與上下文。"
        )

    except Exception as e:

        return (
            f"執行失敗：{str(e)}",
            pd.DataFrame(),
            "請檢查 API 金鑰、網路連線、模型設定與服務額度。"
        )


# ==========================================
# Gradio 使用者介面
# ==========================================

with gr.Blocks(
    title="Reality Check｜AI 資訊可信度分析助手",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # Reality Check｜AI 資訊可信度分析助手

        貼上新聞、文章或社群貼文，系統會：

        1. 擷取可查證的事實主張。
        2. 使用 Tavily 搜尋外部資料。
        3. 使用大型語言模型分析搜尋證據。
        4. 整理可信度判斷與來源。

        > 本工具提供研究輔助，不保證判斷絕對正確。
        > 請點開原始來源，自行核對內容。
        """
    )

    article = gr.Textbox(
        label="待查證內容",
        placeholder="請貼上想查證的新聞、文章或社群貼文……",
        lines=9,
        max_lines=15
    )

    run_btn = gr.Button(
        "開始查證",
        variant="primary"
    )

    status = gr.Markdown("尚未執行")

    result = gr.Markdown(
        label="查證分析"
    )

    sources = gr.Dataframe(
        headers=[
            "主張",
            "判斷",
            "來源標題",
            "摘要",
            "網址"
        ],
        label="搜尋證據與來源",
        interactive=False,
        wrap=True
    )

    run_btn.click(
        fn=run_check,
        inputs=article,
        outputs=[
            result,
            sources,
            status
        ]
    )

    gr.Markdown(
        """
        ### 判斷標籤說明

        - **Supported**：目前找到的證據支持主張。
        - **Refuted**：目前找到的證據反駁主張。
        - **Mixed**：證據互相矛盾或只有部分成立。
        - **Insufficient Evidence**：目前證據不足，無法可靠判斷。

        ### 使用提醒

        - AI 分析結果不等於絕對事實。
        - 搜尋摘要可能不完整。
        - 建議開啟來源網址確認原文。
        - 對於重要資訊，應交叉比對多個可靠來源。
        """
    )


# ==========================================
# 啟動服務
# ==========================================

if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
