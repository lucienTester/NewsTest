import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from html import unescape
from google import genai
from google.genai import errors

DATA_FILE = "data.json"
TZ_CN = timezone(timedelta(hours=8))

LEADERS = [
    ("X / xAI", "埃隆·马斯克", "Elon Musk xAI Grok"),
    ("Anthropic", "达里奥·阿莫代伊", "Dario Amodei Anthropic Claude"),
    ("OpenAI", "山姆·奥特曼", "Sam Altman OpenAI"),
    ("Google", "桑达尔·皮查伊", "Sundar Pichai Google AI"),
    ("NVIDIA", "黄仁勋", "Jensen Huang NVIDIA"),
    ("Apple", "蒂姆·库克", "Tim Cook Apple AI"),
    ("Microsoft", "萨提亚·纳德拉", "Satya Nadella Microsoft AI"),
]

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]


def clean_html(text: str) -> str:
    text = unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_rss_for_leader(company: str, leader: str, query: str, limit: int = 5) -> dict:
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; NewsTestBot/1.0)"},
    )
    entries = []
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for item in root.findall("./channel/item")[:limit]:
            title = clean_html(item.findtext("title"))
            pub_date = clean_html(item.findtext("pubDate"))
            source = clean_html(item.findtext("source"))
            link = clean_html(item.findtext("link"))
            entries.append(
                {
                    "title": title,
                    "source": source,
                    "pub_date": pub_date,
                    "link": link,
                }
            )
    except Exception as exc:
        entries.append({"title": f"RSS抓取失败: {exc}", "source": "", "pub_date": "", "link": ""})

    return {"company": company, "leader": leader, "entries": entries}


def collect_rss_news() -> list:
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(fetch_rss_for_leader, company, leader, query)
            for company, leader, query in LEADERS
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    order = {name: idx for idx, (name, _, _) in enumerate(LEADERS)}
    results.sort(key=lambda r: order.get(r["company"], 999))
    return results


def extract_json(text: str) -> dict:
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = match.group(1) if match else text[text.find("{") : text.rfind("}") + 1]
    return json.loads(raw)


def summarize_with_gemini(today_str: str, rss_feeds: list) -> tuple[list, str]:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    feeds_text = json.dumps(rss_feeds, ensure_ascii=False, indent=2)

    prompt = f"""今天是 {today_str}（UTC+8）。下面是刚从 Google News RSS 抓取到的 7 位 AI 核心负责人相关条目：
{feeds_text}

请仅基于上述 RSS 条目做去重与中文结构化整理，不要编造未出现的具体数字或细节；若某人条目为空或仅为抓取失败，请如实写明近期暂无可靠新动态。
严格输出 JSON（不要附加 Markdown 以外的解释）：
{{
  "items": [
    {{
      "company": "公司名",
      "leader": "人物中文名",
      "headline": "简短标题（15-25字）",
      "summary": "核心动态概述（60-120字）",
      "impact": "行业影响或看点（30-60字）",
      "tag": "算力 / 技术路线 / 产品 / 监管 / 舆论"
    }}
  ]
}}"""

    last_err = None
    try:
        for model_name in MODEL_CANDIDATES:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"temperature": 0.2},
                )
                parsed = extract_json(resp.text or "")
                items = parsed.get("items", [])
                if items:
                    return items, model_name
            except errors.ClientError as exc:
                last_err = exc
                if exc.code in (404, 429):
                    continue
                raise
    finally:
        client.close()

    if last_err:
        raise last_err
    return [], "none"


def main():
    now = datetime.now(TZ_CN)
    today_str = now.strftime("%Y-%m-%d")
    iso_year, iso_week, _ = now.isocalendar()
    week_id = f"{iso_year}-W{iso_week:02d}"
    week_title = f"{iso_year} 年第 {iso_week} 周"

    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            store = json.load(f)
    else:
        store = {"updated_at": "", "weeks": []}

    rss_feeds = collect_rss_news()
    items, used_model = summarize_with_gemini(today_str, rss_feeds)

    store["updated_at"] = f"{now.strftime('%Y-%m-%d %H:%M UTC+8')} ({used_model})"
    week = next((w for w in store["weeks"] if w["id"] == week_id), None)
    if not week:
        week = {"id": week_id, "title": week_title, "days": []}
        store["weeks"].insert(0, week)

    day_entry = {"date": today_str, "items": items}
    week["days"] = [d for d in week["days"] if d["date"] != today_str]
    week["days"].insert(0, day_entry)

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)
    print(f"Updated {DATA_FILE} via {used_model} ({len(items)} items).")


if __name__ == "__main__":
    main()
