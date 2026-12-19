"""Local replay of held-out episodes."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="MetroPT", layout="wide")
st.title("Телеметрия компрессора метро Порту")
st.caption(
    "Модель обучена на данных февраля 2020 года. Пороги зафиксированы в марте 2020 года."
)
metrics = json.loads(Path("reports/metrics.json").read_text())
x = pd.read_parquet("reports/scores.parquet")
source, left, right = st.columns(3)
year = source.selectbox(
    "Период",
    ["2022", "2020"],
    format_func=lambda y: {"2022": "MetroPT-2 · 2022", "2020": "MetroPT-3 · 2020"}[y],
)
types = {"air": "Воздух", "oil": "Масло"}
key = left.selectbox(
    "Метод",
    ["forest", "rule"],
    format_func=lambda k: (
        "Isolation Forest" if k == "forest" else "Минимум давления TP3"
    ),
)
m = metrics[year][key]
e = right.selectbox(
    "Начало утечки по журналу",
    m["events"],
    index=0,
    format_func=lambda r: types[r["type"]] + " · " + r["start"][:16],
)
a, b, c, d = st.columns(4)
a.metric("Сигнал во время утечки", f"{m['detected']} из {len(m['events'])}")
b.metric("За час до утечки", f"{m['early']} из {len(m['events'])}")
c.metric("Ложные тревоги за сутки", f"{m['false_per_day']:.2f}")
d.metric(
    "Задержка в эпизоде",
    "Пропуск" if e["delay_min"] is None else f"{e['delay_min']} мин",
)
start = pd.Timestamp(e["start"])
end = pd.Timestamp(e["end"])
view = x.loc[start - pd.Timedelta(hours=3) : end + pd.Timedelta(hours=2)].reset_index()
view["value"] = view[key] if key == "forest" else -view[key]
limit = m["threshold"] if key == "forest" else -m["threshold"]
st.subheader("Оценка аномальности" if key == "forest" else "Давление TP3, бар")
st.caption(
    "Заливка показывает период утечки. Пунктир обозначает порог, точки отмечают начало тревог."
)
area = (
    alt.Chart(pd.DataFrame({"start": [start], "end": [end]}))
    .mark_rect(color="#e99462", opacity=0.18)
    .encode(x="start:T", x2="end:T")
)
line = alt.Chart(view).encode(
    x=alt.X("time:T", title=None, axis=alt.Axis(format="%d.%m %H:%M")),
    y=alt.Y("value:Q", scale=alt.Scale(zero=False), title=None),
    tooltip=["time:T", "value:Q"],
)
rule = (
    alt.Chart(pd.DataFrame({"limit": [limit]}))
    .mark_rule(color="#ba4b27", strokeDash=[6, 4])
    .encode(y="limit:Q")
)
points = line.transform_filter(alt.datum[key + "_alarm"]).mark_circle(
    color="#bc341b", size=90
)
st.altair_chart(
    (area + line.mark_line(color="#006c70") + rule + points).properties(height=280),
    width="stretch",
)
st.subheader("Журнал проверки")
st.dataframe(
    pd.DataFrame(m["events"])
    .replace({"type": types})
    .rename(
        columns={
            "type": "Среда",
            "start": "Начало",
            "end": "Окончание",
            "delay_min": "Задержка, мин",
            "lead_min": "Упреждение, мин",
            "observed": "Окон по 5 мин",
        }
    )
    .astype("string")
    .fillna("Нет"),
    hide_index=True,
)
st.download_button("Скачать данные эпизода", view.to_csv(index=False), "episode.csv")

with st.expander("Сдвиг распределений между периодами"):
    st.caption(
        "KS показывает максимальное расстояние между эмпирическими функциями распределения. Чем ближе к единице, тем сильнее различие."
    )
    st.dataframe(
        pd.DataFrame(metrics["drift"])
        .T.sort_values("ks", ascending=False)
        .rename(
            columns={"ks": "KS", "median20": "Медиана 2020", "median22": "Медиана 2022"}
        )
    )
