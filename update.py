import json
import os
import re
from datetime import datetime, timezone, timedelta
from google import genai
from google.genai import types

DATA_FILE = "data.json"
TZ_CN = timezone(timedelta(hours=8))

def extract_json(text: str) -> dict:
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = match.group(1) if match else text[text.find("{"):text.rfind("}") + 1]
    return json.loads(raw)

def fetch_daily_digest(today_str: str) -> list:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""今天是 {today_str}。请使用 Google Search 检索过去 24-48 小时内以下 7 位 AI 核心负责人的最新公开发言、社交平台动态（如 X）或重要相关报道：
1. X / xAI - 埃隆·马斯克 (Elon Musk)
2. Anthropic - 达里奥·阿莫代伊 (Dario Amodei)
3. OpenAI - 山姆·奥特曼 (Sam Altman)
4. Google - 桑达尔·皮查伊 (Sundar Pichai)
5. NVIDIA - 黄仁勋 (Jensen Huang)
6. Apple - 蒂姆·库克 (Tim Cook)
7. Microsoft - 萨提亚·纳德拉 (Satya Nadella)

请严格按以下 JSON 格式返回中文汇总（不要输出多余解释）：
{{
  "items": [
    {{
      "company": "X / xAI",
      "leader": "埃隆·马斯克",
      "headline": "简短标题（15-25字）",
      "summary": "核心发言或动态内容（60-120字，若过去48小时确实无新动态则如实说明近期暂无重大新发声并简述最近一次立场）",
      "impact": "行业影响或看点（30-60字）",
      "tag": "技术路线 / 算力 / 监管 / 产品 / 舆论"
    }}
  ]
}}"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.2,
        ),
    )
    parsed = extract_json(response.text)
    return parsed.get("items", [])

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

    items = fetch_daily_digest(today_str)
    store["updated_at"] = now.strftime("%Y-%m-%d %H:%M UTC+8")

    week = next((w for w in store["weeks"] if w["id"] == week_id), None)
    if not week:
        week = {"id": week_id, "title": week_title, "days": []}
        store["weeks"].insert(0, week)

    day_entry = {"date": today_str, "items": items}
    week["days"] = [d for d in week["days"] if d["date"] != today_str]
    week["days"].insert(0, day_entry)

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)
    print(f"Updated {DATA_FILE} for {today_str} ({len(items)} items).")

if __name__ == "__main__":
    main()
