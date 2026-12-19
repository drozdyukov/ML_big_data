"""Generate the local study report from run outputs."""
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

R=Path("reports")
def read(name):
    return json.loads((R/(name+".json")).read_text())

m,etl,mem,fit=map(read,["metrics","etl","etl_resources","train_resources"])
f,b=m["forest"],m["rule"]
x=pd.read_parquet(R/"scores.parquet")
ink="#102e46"
teal="#00766f"
rust="#b74824"
plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"text.color":ink,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#b3c1cd","xtick.color":ink,"ytick.color":ink})
def page(n,title):
    global fig
    fig=plt.figure(figsize=(8.27,11.69))
    label(.946,"УрФУ     /     РИМ-250921к     /     Дроздюков В.А.",10,teal)
    label(.897,title,21,ink,True)
    label(.044,"ML на больших данных     /     MetroPT-3",9)
    fig.text(.92,.044,str(n).zfill(2),ha="right",color=teal)
def label(y,s,size=11,color=ink,bold=False):
    fig.text(.08,y,s,fontsize=size,color=color,weight="bold" if bold else "normal",va="top")
def para(y,s):
    label(y,textwrap.fill(s,76),11)
def save():
    pdf.savefig(fig)
    plt.close(fig)
def photo(name,y,h):
    ax=fig.add_axes([.08,y,.84,h])
    ax.imshow(plt.imread(R/name))
    ax.axis("off")

with PdfPages(R/"report.pdf") as pdf:
    page(1,"Утечки воздуха в компрессоре")
    label(.84,"Задача службы эксплуатации",14,teal,True)
    para(.80,"Можно ли за час предупредить инженера об утечке воздуха? Если предупредить не удалось, сколько минут проходит до первого сигнала? Проверка охватывает четыре эпизода из журнала метрополитена Порту.")
    label(.685,"4 из 4 утечек обнаружены после начала",17,teal,True)
    para(.64,"Модель подала сигналы с задержкой от 5 до 40 минут. Ни один эпизод не удалось предсказать в пределах часа. На графике пунктир отмечает порог, вертикальная линия показывает начало июльской утечки.")
    a=fig.add_axes([.15,.29,.76,.22])
    event=pd.Timestamp(f["events"][-1]["start"])
    view=x.loc[event-pd.Timedelta(hours=3):event+pd.Timedelta(hours=3)]
    a.plot((view.index-event).total_seconds()/60,view.forest,color=teal)
    a.axhline(f["threshold"],color=rust,ls="--")
    a.axvline(0,color=ink)
    a.set(xlabel="Минуты относительно начала утечки 15 июля",ylabel="Оценка аномальности")
    label(.19,"Источник данных",13,teal,True)
    para(.154,"UCI MetroPT-3, CC BY 4.0. С февраля по август 2020 г. датчики регистрировали давление, ток, температуру и состояния узлов. Журнал утечек хранится отдельно от 1 516 948 строк телеметрии.")
    fig.text(.08,.077,"archive.ics.uci.edu/dataset/791/metropt+3+dataset",color=teal,url="https://archive.ics.uci.edu/dataset/791/metropt+3+dataset")
    save()
    page(2,"Хранение и обработка данных")
    para(.829,"Один узел Apple M2 с 8 ГБ ОЗУ. Сессия PySpark local[2] использует два потока и восемь разделов при обмене данными. Локальный диск хранит исходный CSV и колоночные разделы по месяцам.")
    label(.71,"Граф вычислений (DAG)",14,teal,True)
    label(.66,"UCI / Kaggle    →    CSV    →    PySpark    →    Parquet ZSTD",13,ink,True)
    label(.614,"                                        ↓")
    label(.58,"Контроль строк    ←    Кеш окон по 5 минут    →    Признаки",13,ink,True)
    label(.535,"                                                                                          ↓")
    label(.50,"PDF и Streamlit    ←    Метрики и журнал    ←    Два метода",13,ink,True)
    para(.44,"Spark задаёт типы индекса, времени и 15 сигналов, исключает пустые строки и проверяет число записей и среднее TP3. Кеш позволяет повторно использовать агрегаты при проверке и записи. План Spark сохранён в plan.txt.")
    label(.318,f'CSV  {etl["csv_mb"]:.1f} МБ      →      Parquet  {etl["parquet_mb"]:.1f} МБ',16,teal,True)
    para(.268,f'Запрос числа строк и среднего давления занял {etl["csv_s"]} с на CSV и {etl["parquet_s"]} с на Parquet. Сравнение однократное, на него влияют кеш и прогрев JVM. Сжатие и удаление индекса уменьшили размер в {etl["csv_mb"]/etl["parquet_mb"]:.1f} раза.')
    para(.157,f'ETL занял {mem["elapsed_s"]} с. Пиковая сумма RSS процессов по замерам каждые 0,2 с составила около {mem["peak_rss_mb"]} МБ. Общие страницы памяти могут учитываться повторно.')
    save()
    page(3,"Проверка на четырёх утечках")
    para(.835,f'Из {etl["windows"]} пятиминутных окон модель использует последовательности без разрывов. Февраль даёт {m["train"]} окон для обучения, март — {m["val"]} для настройки порога. С апреля в тест вошло {m["test"]} окон.')
    para(.732,"Isolation Forest строит 150 деревьев по 256 примерам. Чем быстрее случайные разбиения изолируют пример, тем он необычнее. Десять признаков описывают давление, температуру, ток и режим работы за последние 5 и 30 минут.")
    para(.617,f'Обучение заняло {m["train_s"]:.3f} с. Весь этап с оценкой занял {fit["elapsed_s"]} с при пике RSS {fit["peak_rss_mb"]} МБ. Порог модели равен {f["threshold"]:.4f}. Базовое правило срабатывает при TP3 ниже {-b["threshold"]:.3f} бар.')
    label(.51,"Задержка первого сигнала, минуты",14,teal,True)
    for i,(l,r) in enumerate(zip(f["events"],b["events"])):
        y=.422-i*.037
        for xpos,val in zip([.08,.44,.74],[l["start"][:16],l["delay_min"],r["delay_min"]]):
            fig.text(xpos,y,str(val) if val is not None else "пропуск",fontsize=11)
    for xp,v in zip([.08,.44,.74],["Начало утечки","Isolation Forest","Порог TP3"]):
        fig.text(xp,.463,v,weight="bold")
    para(.267,"Для обоих методов порог равен 99,5-му процентилю мартовских оценок. Сигналы с интервалом до 30 минут образуют одну тревогу. За пределами эпизодов и часа перед ними модель дала 14 ложных тревог, правило — 227.")
    para(.15,"Это 0,115 и 1,859 тревоги на сутки наблюдений соответственно. Для расчёта одни сутки равны 288 доступным окнам. Неполная разметка может завышать число ложных тревог.")
    save()
    page(4,"Панель инженера")
    photo("dashboard.png",.26,.575)
    para(.224,"Выбор метода и даты меняет график, статистику и таблицу. Инженер может выгрузить эпизод в CSV. Панель воспроизводит прошлые события. Решение о проверке оборудования остаётся за специалистом.")
    para(.126,"Четырёх случаев недостаточно для внедрения. Следующий шаг — сверить ложные тревоги с ремонтами и проверить модель на другом компрессоре.")
    save()
    page(5,"Структура и воспроизведение")
    photo("directory.png",.46,.375)
    label(.42,"Локальный запуск",14,teal,True)
    para(.377,"README.md содержит команды установки. В окружении Python 3.14 с Java 17 команда make all запускает обработку, обучение и сборку отчёта. Команда make test проверяет модель и подсчёт событий, make app открывает панель.")
    para(.257,"В reports находятся веса модели, порог, метрики, результаты по окнам и графики. Исходный CSV скачивается автоматически. Размер и CRC32 совпадают с архивом UCI.")
    label(.156,"Затраты",14,teal,True)
    para(.119,"Облачные расходы составили 0 ₽. Виртуальные машины, кластеры и проекты DataSphere не создавались. Локальная сессия Spark завершена.")
    save()
