"""Local replay of held-out episodes."""
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="MetroPT-3",layout="wide")
st.title("Утечки воздуха в компрессоре")
st.caption("MetroPT-3   /   Метрополитен Порту   /   Проверка с апреля 2020 года")
metrics = json.loads(Path("reports/metrics.json").read_text())
x = pd.read_parquet("reports/scores.parquet")
left,right = st.columns(2)
key = left.selectbox("Метод",["forest","rule"],format_func=lambda k:
                     "Isolation Forest" if k=="forest" else "Минимум давления TP3")
m = metrics[key]
e = right.selectbox("Начало утечки по журналу", m["events"], index=3,
                    format_func=lambda r:r["start"][:16])
a,b,c,d = st.columns(4)
a.metric("Обнаружено",f'{m["detected"]} из 4')
b.metric("За час до начала",f'{m["early"]} из 4')
c.metric("Ложных тревог в сутки",f'{m["false_per_day"]:.2f}')
d.metric("Задержка в эпизоде","Пропуск" if e["delay_min"] is None else f'{e["delay_min"]} мин')
start = pd.Timestamp(e["start"])
end = pd.Timestamp(e["end"])
view = x.loc[start-pd.Timedelta(hours=3):end+pd.Timedelta(hours=2)].reset_index()
view["value"] = view[key] if key=="forest" else -view[key]
limit = m["threshold"] if key=="forest" else -m["threshold"]
st.subheader("Оценка аномальности" if key=="forest" else "Давление TP3, бар")
st.caption("Заливка показывает период утечки. Пунктир обозначает порог, точки отмечают начало тревог.")
area = alt.Chart(pd.DataFrame({"start":[start],"end":[end]})).mark_rect(
    color="#e99462",opacity=.18).encode(x="start:T",x2="end:T")
line = alt.Chart(view).encode(x=alt.X("time:T",title=None,axis=alt.Axis(format="%d.%m %H:%M")),
    y=alt.Y("value:Q",scale=alt.Scale(zero=False),title=None),tooltip=["time:T","value:Q"])
rule = alt.Chart(pd.DataFrame({"limit":[limit]})).mark_rule(
    color="#ba4b27",strokeDash=[6,4]).encode(y="limit:Q")
points = line.transform_filter(alt.datum[key+"_alarm"]).mark_circle(color="#bc341b",size=90)
st.altair_chart((area+line.mark_line(color="#006c70")+rule+points).properties(height=280),width="stretch")
st.subheader("Журнал проверки")
st.dataframe(pd.DataFrame(m["events"]).rename(columns={"start":"Начало","end":"Окончание",
    "delay_min":"Задержка, мин","lead_min":"Упреждение, мин","observed":"Окон по 5 мин"}).fillna("Нет"),hide_index=True)
st.download_button("Скачать данные эпизода",view.to_csv(index=False),"episode.csv")
