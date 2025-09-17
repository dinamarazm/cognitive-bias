# app/streamlit_app.py
import os
import json
import re
import uuid
import datetime
import random
import pandas as pd
import streamlit as st
import plotly.express as px

# ------------------------
# Пути
# ------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS_PATH = os.path.join(BASE_DIR, "data", "labels.json")
ANALYSES_CSV = os.path.join(BASE_DIR, "data", "analyses.csv")

# ------------------------
# Загружаем descriptions (labels.json) — на русском, если есть
# ------------------------
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels_dict = json.load(f)
else:
    labels_dict = {}

# ------------------------
# Ключевые слова (демо-эвристика)
# ------------------------
KEYWORD_MAP = {
    "amplification": ["опозд", "конец", "провал", "ненавид", "конец репутац"],
    "acceleration": ["уже ", "сейчас", "немедленно", "быстрее", "за неделю", "за месяц"],
    "anticipation": ["завтра", "на следующей", "в ближай", "до конца месяца", "уже узнает"],
    "information-seeking bias": ["ищу", "читаю только", "проверяю", "подтвержд"],
    "overgeneralization": ["всегда", "никогда", "всё время", "все вокруг", "всегд"],
    "contrast effect": ["лучше", "хуже", "рядом", "сравн", "меньше чем"],
    "focusing error": ["облаж", "испорч", "забыл одно", "сосредоточ", "фокус"],
    "anchoring effect": ["перв", "первое впечатл", "услышал", "сначало", "я услышал"],
    "framing effect": ["90%", "10%", "формулиров", "фраз", "подач"],
    "planning fallacy": ["сделаю проект за", "недооценива", "за один вечер", "пару часов", "за день"]
}

# Цвета для подсветки (demo)
COLOR_MAP = {
    "amplification": "#f94144",
    "acceleration": "#f9c74f",
    "anticipation": "#f9844a",
    "information-seeking bias": "#90be6d",
    "overgeneralization": "#577590",
    "contrast effect": "#43aa8b",
    "focusing error": "#277da1",
    "anchoring effect": "#9d4edd",
    "framing effect": "#f3722c",
    "planning fallacy": "#4d908e",
    "other": "#999999"
}

# ------------------------
# Демонстрационная "модель" — эвристика
# ------------------------
def mock_predict(sentence: str):
    s = sentence.lower()
    scores = {}
    for label, keywords in KEYWORD_MAP.items():
        score = 0.0
        for kw in keywords:
            # простая проверка вхождений
            if kw in s:
                score += s.count(kw) * 1.0
        scores[label] = score
    # немного шума, чтобы результат не был детерминирован
    for k in list(scores.keys()):
        scores[k] += random.random() * 0.2
    total = sum(scores.values())
    if total == 0:
        # если ничего не найдено — вернём равномерные вероятности
        labels = list(KEYWORD_MAP.keys())
        return [(lab, 1.0 / len(labels)) for lab in labels]
    probs = [(k, v / total) for k, v in sorted(scores.items(), key=lambda x: x[1], reverse=True)]
    return probs

# ------------------------
# Поиск фрагментов для подсветки
# ------------------------
def find_matches(text: str):
    """Ищем все вхождения ключевых слов и возвращаем dict: label -> set(fragments)"""
    matches = {}
    text_lower = text.lower()
    for label, keywords in KEYWORD_MAP.items():
        for kw in keywords:
            # ищем все не-перекрывающиеся вхождения
            try:
                for m in re.finditer(re.escape(kw), text_lower, flags=re.IGNORECASE):
                    frag = text[m.start():m.end()]  # исходная подстрока с сохранением регистра
                    if frag.strip():
                        matches.setdefault(label, set()).add(frag)
            except re.error:
                continue
    # превращаем множества в списки
    return {k: list(v) for k, v in matches.items()}

# ------------------------
# Подсветка HTML
# ------------------------
def highlight_text(text: str, matches: dict):
    """Заменяет найденные фрагменты на HTML-спаны с фоном."""
    html = text
    # собираем все фрагменты с цветом
    repls = []
    for label, frags in matches.items():
        color = COLOR_MAP.get(label, COLOR_MAP["other"])
        for frag in frags:
            repls.append((frag, color))
    # сортируем по длине (чтобы длинные вхождения заменялись раньше)
    repls.sort(key=lambda x: len(x[0]), reverse=True)
    for frag, color in repls:
        if not frag:
            continue
        # безопасная case-insensitive замена с сохранением оригинального регистра через callable
        try:
            pattern = re.compile(re.escape(frag), flags=re.IGNORECASE)
            def _wrap(m):
                text_inside = m.group(0)
                return f'<span style="background-color:{color}; padding:2px 4px; border-radius:3px;">{text_inside}</span>'
            html = pattern.sub(_wrap, html)
        except re.error:
            continue
    return html

# ------------------------
# UI
# ------------------------
st.set_page_config(page_title="Демо: Когнитивные искажения", layout="wide")
st.title("Демо: Анализ когнитивных искажений (прототип)")

col1, col2 = st.columns([2, 1])

with col1:
    user_text = st.text_area("Введите текст для анализа (несколько предложений).", height=220)
    analyze_btn = st.button("Анализировать")

with col2:
    st.markdown("**Пример**")
    st.caption("«Я всегда всё делаю неправильно. Если я опоздаю, меня уволят.»")

if analyze_btn:
    if not user_text.strip():
        st.warning("Вставь текст для анализа.")
    else:
        # простое разделение на предложения
        sentences = [s.strip() for s in re.split(r'[.!?]+', user_text) if s.strip()]
        all_results = []
        # собираем matches для всего текста (для подсветки)
        global_matches = {}
        for sent in sentences:
            probs = mock_predict(sent)
            top_label = probs[0][0]
            all_results.append({
                "sentence": sent,
                "top_label": top_label,
                "probs": probs
            })
            # собираем совпадения по каждому предложению
            local_matches = find_matches(sent)
            for lab, frags in local_matches.items():
                global_matches.setdefault(lab, set()).update(frags)

        matches_for_highlight = {k: list(v) for k, v in global_matches.items()}
        highlighted_html = highlight_text(user_text, matches_for_highlight)

        st.subheader("Подсвеченный текст:")
        st.markdown(highlighted_html, unsafe_allow_html=True)

        st.subheader("Результаты по предложениям:")
        for r in all_results:
            lab = r["top_label"]
            description = labels_dict.get(lab, lab)
            st.markdown(f"**{r['sentence']}** → **{lab}**")
            st.caption(description)

        # Диаграмма: суммарные вероятности (берём top-3 каждого предложения)
        agg = {}
        for r in all_results:
            for lab, p in r["probs"][:3]:
                agg[lab] = agg.get(lab, 0.0) + p
        if agg:
            names = list(agg.keys())
            values = [agg[n] for n in names]
            fig = px.pie(names=names, values=values, title="Распределение вероятностей (демо)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Недостаточно данных для диаграммы.")

        # Сохранение в CSV
        if st.button("Сохранить анализ в CSV"):
            rows = []
            ts = datetime.datetime.utcnow().isoformat()
            text_id = str(uuid.uuid4())
            for r in all_results:
                rows.append({
                    "id": text_id,
                    "sentence": r["sentence"],
                    "pred_label": r["top_label"],
                    "probs": json.dumps(r["probs"], ensure_ascii=False),
                    "created_at": ts
                })
            df_rows = pd.DataFrame(rows)
            if os.path.exists(ANALYSES_CSV):
                df_rows.to_csv(ANALYSES_CSV, mode="a", header=False, index=False, encoding="utf-8-sig")
            else:
                df_rows.to_csv(ANALYSES_CSV, index=False, encoding="utf-8-sig")
            st.success(f"Сохранено {len(rows)} строк в {ANALYSES_CSV}")