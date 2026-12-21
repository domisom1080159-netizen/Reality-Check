
import os
import json
import re
import time
from typing import Any

import gradio as gr
import pandas as pd
from groq import Groq
from tavily import TavilyClient

# ==========================================
# 1. 基本設定：不更換模型
# ==========================================

GROQ_MODEL = "openai/gpt-oss-120b"

LABELS = [
    "Supported",
    "Refuted",
    "Mixed",
    "Insufficient Evidence"
]

groq_key = os.getenv("GROQ_API_KEY", "").strip()
tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

if not groq_key or not tavily_key:
    raise ValueError(
        "請先設定 GROQ_API_KEY 與 TAVILY_API_KEY"
    )

llm = Groq(api_key=groq_key)
tavily = TavilyClient(api_key=tavily_key)


# ==========================================
# 2. LLM 呼叫：控制 Token 使用量
# ==========================================

def ask_llm(prompt: str, max_tokens: int = 400) -> str:

    response = llm.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是嚴謹的繁體中文新聞查證助手。必須遵守使用者提供的資料，不可捏造事實。"
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_tokens=max_tokens
    )

    return response.choices[0].message.content or ""


# ==========================================
# 3. JSON 解析
# ==========================================

def parse_json(raw: str) -> dict:

    raw = raw.strip()

    raw = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw,
        flags=re.I
    )

    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("模型沒有輸出有效 JSON")

    return json.loads(raw[start:end + 1])


# ==========================================
# 4. 新聞主張擷取 Claim Extraction
# ==========================================

def extract_claims(article: str) -> list[str]:

    prompt = f"""
你是新聞語意理解與事實查證助手。

請先理解以下完整文章，再擷取最多 3 個可查證的事實主張。

【必須遵守的規則】

1. 必須理解完整標題與內文，結合前後文判斷真正意思，不可只看單一句子。

2. 注意新聞標題中的簡稱、縮寫、代稱及雙關語。
   必須參考內文確認指涉對象，不可直接按照字面解讀。

3. 注意中文慣用語、成語、諷刺、反諷及法律用語。
   必須理解語境，不可將修辭當成實際事件。

4. 法律用語必須區分涉嫌、指控、起訴、判刑及判決確定，不可混為一談。

5. 不可只根據單一詞語推論事件，不可自行新增原文沒有的人物、時間、地點、數據或因果關係。

6. 必須保留原文的不確定語氣，例如可能、疑似、據稱。

7. 複合句可以拆解成獨立主張，但不可改變原意、遺失條件或否定語意。

8. 如果上下文不足以確認意思，不可猜測。

【輸出要求】

只輸出 JSON，不要其他文字。

格式：
{{"claims":["主張一","主張二"]}}

沒有有效主張時：
{{"claims":[]}}

【完整新聞】
{article}
"""

    raw = ask_llm(prompt, max_tokens=350)

    data = parse_json(raw)

    claims = data.get("claims", [])

    if not isinstance(claims, list):
        return []

    return [
        x.strip()
        for x in claims
        if isinstance(x, str) and x.strip()
    ][:3]


# ==========================================
# 5. 搜尋外部證據
# ==========================================

def search_evidence(claim: str) -> list[dict[str, Any]]:

    response = tavily.search(
        query=claim,
        search_depth="basic",
        max_results=2,
        include_answer=False
    )

    results = []

    for item in response.get("results", []):

        results.append({
            "title": str(item.get("title", ""))[:100],
            "url": str(item.get("url", "")),
            "content": str(item.get("content", ""))[:250]
        })

    return results


# ==========================================
# 6. 證據比較與可信度分析
# ==========================================

def verify_claim(
    claim: str,
    evidence: list[dict[str, Any]]
) -> dict:

    if not evidence:

        return {
            "verdict": "Insufficient Evidence",
            "reason": "目前沒有取得足夠的搜尋資料。",
        }

    evidence_text = ""

    for i, item in enumerate(evidence, 1):

        evidence_text += (
            f"\n資料{i}："
            f"{item['title']}。"
            f"{item['content']}"
        )

    prompt = f"""
你是嚴謹的新聞事實查證助手。

請根據以下搜尋證據判斷主張。

【主張】
{claim}

【搜尋證據】
{evidence_text}

【判斷標準】

Supported：證據支持主張。
Refuted：證據明確反駁主張。
Mixed：證據互相矛盾或部分成立。
Insufficient Evidence：證據不足或無法確認。

注意：
1. 不可使用搜尋資料以外的資訊。
2. 不可捏造證據。
3. 沒有提及某事不代表反駁。
4. 不確定時選擇 Insufficient Evidence。

只輸出 JSON：

{{"verdict":"Supported","reason":"繁體中文說明"}}
"""

    try:

        raw = ask_llm(prompt, max_tokens=250)

        data = parse_json(raw)

        verdict = data.get(
            "verdict",
            "Insufficient Evidence"
        )

        if verdict not in LABELS:
            verdict = "Insufficient Evidence"

        return {
            "verdict": verdict,
            "reason": str(
                data.get("reason", "沒有提供分析理由")
            )
        }

    except Exception as e:

        return {
            "verdict": "Insufficient Evidence",
            "reason": f"分析失敗：{type(e).__name__}"
        }


# ==========================================
# 7. 完整查證流程
# ==========================================

def run_check(article: str):

    if not article or not article.strip():

        return (
            "請輸入新聞或文章內容。",
            pd.DataFrame(),
            ""
        )

    try:

        claims = extract_claims(article.strip())

    except Exception as e:

        return (
            f"主張擷取失敗：{str(e)}",
            pd.DataFrame(),
            ""
        )

    if not claims:

        return (
            "沒有擷取到可查證的事實主張。",
            pd.DataFrame(),
            ""
        )

    rows = []

    report = [
        "# Reality Check 查證報告",
        "",
        "## 原始文章",
        article,
        "",
        "## 查證結果"
    ]

    for index, claim in enumerate(claims, 1):

        try:

            evidence = search_evidence(claim)

            # 每次模型請求間隔，降低 TPM 超限風險
            time.sleep(2)

            result = verify_claim(claim, evidence)

        except Exception as e:

            evidence = []

            result = {
                "verdict": "Insufficient Evidence",
                "reason": f"執行錯誤：{type(e).__name__}"
            }

        rows.append([
            claim,
            result["verdict"],
            result["reason"]
        ])

        report.extend([
            f"### {index}. {claim}",
            f"**判斷結果：** {result['verdict']}",
            f"**分析理由：** {result['reason']}",
            "",
            "**搜尋來源：**"
        ])

        if evidence:

            for i, item in enumerate(evidence, 1):

                report.append(
                    f"{i}. [{item['title']}]({item['url']})"
                )

                report.append(
                    f"   - {item['content']}"
                )

        else:

            report.append("沒有取得搜尋結果。")

        report.append("")

        time.sleep(2)

    df = pd.DataFrame(
        rows,
        columns=[
            "事實主張",
            "查證結果",
            "分析理由"
        ]
    )

    status = (
        f"查證完成！共擷取 {len(claims)} 項事實主張。"
    )

    return "\n".join(report), df, status


# ==========================================
# 8. Gradio 網頁介面
# ==========================================

with gr.Blocks(
    title="Reality Check — AI 資訊可信度分析助手",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown("""
    # Reality Check
    ### AI 資訊可信度分析助手

    貼上新聞、文章或社群媒體文字，
    AI 將協助你擷取事實主張、搜尋證據及分析資訊可信度。
    """)

    article_input = gr.Textbox(
        label="新聞／文章輸入",
        placeholder="請貼上完整新聞標題及內文……",
        lines=12
    )

    check_button = gr.Button(
        "開始查證",
        variant="primary"
    )

    status_output = gr.Markdown()

    table_output = gr.Dataframe(
        headers=[
            "事實主張",
            "查證結果",
            "分析理由"
        ],
        label="主張查證摘要",
        interactive=False,
        wrap=True
    )

    report_output = gr.Markdown(
        label="完整查證報告"
    )

    check_button.click(
        fn=run_check,
        inputs=article_input,
        outputs=[
            report_output,
            table_output,
            status_output
        ]
    )


# ==========================================
# 9. 啟動系統
# ==========================================

demo.launch(
    share=True,
    debug=True
)
