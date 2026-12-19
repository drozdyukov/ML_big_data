"""Generate the local study report from run outputs."""

import json
import textwrap
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

R = Path("reports")


def read(name):
    return json.loads((R / (name + ".json")).read_text())


m, etl, mem, fit = map(read, ["metrics", "etl", "etl_resources", "train_resources"])
f, b = m["2022"]["forest"], m["2022"]["rule"]
x = pd.read_parquet(R / "scores.parquet")
ink = "#102e46"
teal = "#00766f"
rust = "#b74824"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 10,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b3c1cd",
        "xtick.color": ink,
        "ytick.color": ink,
    }
)


def page(n, title):
    global fig
    fig = plt.figure(figsize=(8.27, 11.69))
    label(0.946, "УрФУ     /     РИМ-250921к     /     Дроздюков В.А.", 10, teal)
    label(0.897, title, 21, ink, True)
    label(0.044, "ML на больших данных     /     MetroPT-3 и MetroPT-2", 9)
    fig.text(0.92, 0.044, str(n).zfill(2), ha="right", color=teal)


def label(y, s, size=11, color=ink, bold=False):
    fig.text(
        0.08,
        y,
        s,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        va="top",
    )


def para(y, s):
    label(y, textwrap.fill(s, 76), 11)


def save():
    pdf.savefig(fig)
    plt.close(fig)


def photo(name, y, h):
    ax = fig.add_axes([0.08, y, 0.84, h])
    ax.imshow(plt.imread(R / name))
    ax.axis("off")


def link(y, title, url):
    fig.text(0.08, y, title, url=url, fontsize=11, color=teal, weight="bold")


def table(y, cols, rows, positions, step=0.044):
    for i, row in enumerate([cols] + rows):
        for left, value in zip(positions, row):
            fig.text(
                left,
                y - i * step,
                str(value),
                fontsize=10,
                color=teal if not i else ink,
                weight="bold" if not i else "normal",
            )


def count(n):
    return f"{n:,}".replace(",", " ")


def delay(e):
    v = e["delay_min"]
    return "пропуск" if v is None else f"{v:.1f}".replace(".", ",")


with PdfPages(R / "report.pdf") as pdf:
    page(1, "Обнаружение утечек в компрессоре")
    label(0.84, "Перенос модели с MetroPT-3 на MetroPT-2", 14, teal, True)
    para(
        0.796,
        "Как часто инженер будет получать ложные тревоги и сколько времени пройдёт до первого сигнала при утечке? Модель обучена на телеметрии метро Порту за 2020 год. Проверка на 2022 год использует те же признаки и пороги.",
    )
    label(0.669, "Одна ложная тревога за 80,8 суток наблюдений", 15, teal, True)
    para(
        0.626,
        "В 2022 году Isolation Forest подал сигнал при обеих утечках. Порог давления сработал раньше в обоих случаях, но дал 421 ложную тревогу. На графике показаны первые часы июньской утечки воздуха.",
    )
    a = fig.add_axes([0.16, 0.295, 0.75, 0.215])
    event = pd.Timestamp(f["events"][0]["start"])
    view = x.loc[event - pd.Timedelta(hours=2) : event + pd.Timedelta(hours=3)]
    minutes = (view.index - event).total_seconds() / 60
    a.plot(minutes, view.forest, color=teal, lw=2)
    a.axhline(f["threshold"], color=rust, ls="--")
    a.axvline(0, color=ink)
    a.scatter(
        minutes[view.forest_alarm],
        view.loc[view.forest_alarm, "forest"],
        color=rust,
        zorder=3,
    )
    a.set(
        xlabel="Минуты от начала утечки 4 июня 2022 года", ylabel="Оценка аномальности"
    )
    para(
        0.21,
        "Вертикальная линия отмечает начало утечки, пунктир обозначает порог. Первая тревога прозвучала через 60,6 минуты. В течение часа перед каждым из шести событий оба метода молчали.",
    )
    link(
        0.09,
        "Код, README и результаты на GitHub",
        "https://github.com/drozdyukov/ML_big_data",
    )
    save()

    page(2, "Два периода наблюдения")
    para(
        0.833,
        "Датчики компрессора поезда фиксируют давление, температуру масла, ток двигателя и состояния узлов. Журналы оператора содержат интервалы аварий. В самих строках телеметрии класса неисправности нет.",
    )
    rows = []
    for year, name in [("2020", "MetroPT-3"), ("2022", "MetroPT-2")]:
        d = etl["by_year"][year]
        rows.append(
            [
                name,
                year,
                count(d["rows"]),
                f"{d['csv_mb']:.1f}",
                f"{d['parquet_mb']:.1f}",
            ]
        )
    rows.append(
        [
            "Всего",
            "",
            count(etl["rows"]),
            f"{etl['csv_mb']:.1f}",
            f"{etl['parquet_mb']:.1f}",
        ]
    )
    table(
        0.693,
        ["Источник", "Год", "Записей", "CSV, МБ", "Parquet, МБ"],
        rows,
        [0.08, 0.27, 0.39, 0.61, 0.77],
    )
    label(0.50, "Сопоставимость измерений", 14, teal, True)
    para(
        0.457,
        "MetroPT-3 содержит 15 сигналов и служебный индекс. В MetroPT-2 есть также расходомер и четыре поля GPS. Для сопоставления Spark оставляет время и 15 общих сигналов. Данные разных лет обрабатываются раздельно.",
    )
    para(
        0.327,
        "Медианное число отсчётов за пять минут выросло с 30 до 303. Единая длительность окна упрощает сравнение, но при более частых замерах выше шанс увидеть кратковременный минимум давления.",
    )
    label(0.215, "Источники и лицензии", 13, teal, True)
    link(
        0.158,
        "MetroPT-3, UCI Machine Learning Repository, CC BY 4.0",
        "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset",
    )
    link(
        0.109,
        "MetroPT-2, Veloso и соавт., Zenodo, CC BY 4.0",
        "https://doi.org/10.5281/zenodo.7766691",
    )
    save()

    page(3, "Обработка на одном узле")
    para(
        0.83,
        "Один вычислительный узел. Сессия Spark local[2] читает блоки параллельно в двух потоках. Промежуточные файлы хранятся на локальном диске. По месячным разделам можно выбирать отдельные периоды.",
    )
    label(0.716, "Граф вычислений", 14, teal, True)
    a = fig.add_axes([0.065, 0.468, 0.87, 0.217])
    a.axis("off")
    for xx, yy, title in [
        (0.15, 0.83, "MetroPT-3 · CSV"),
        (0.15, 0.23, "MetroPT-2 · CSV"),
        (0.50, 0.53, "PySpark\nОбщая схема"),
        (0.84, 0.53, "Parquet ZSTD\nГод и месяц"),
    ]:
        a.text(
            xx,
            yy,
            title,
            ha="center",
            va="center",
            color=ink,
            weight="bold",
            bbox=dict(boxstyle="round,pad=.65", fc="#e7f4f2", ec="none"),
        )
    for origin, dest in [
        ((0.29, 0.83), (0.378, 0.6)),
        ((0.29, 0.23), (0.378, 0.45)),
        ((0.626, 0.53), (0.71, 0.53)),
    ]:
        a.annotate(
            "", dest, origin, arrowprops=dict(arrowstyle="->", color=teal, lw=1.5)
        )
    para(
        0.455,
        "Spark проверяет число строк и среднее TP3 до и после записи. Кеш пятиминутных агрегатов используется для подсчёта и выгрузки окон. Далее Python строит признаки, сравнивает два метода и сохраняет оценки для Streamlit.",
    )
    table(
        0.312,
        ["Запрос count и avg(TP3)", "CSV, с", "Parquet, с"],
        [[y, d["csv_s"], d["parquet_s"]] for y, d in etl["by_year"].items()],
        [0.08, 0.54, 0.73],
        0.039,
    )
    para(
        0.193,
        f"ETL занял {mem['elapsed_s']} с. Пик суммы RSS составил {mem['peak_rss_mb']} МБ при опросе раз в 0,2 с. Размер файлов уменьшился в {etl['csv_mb'] / etl['parquet_mb']:.1f} раза за счёт отбора полей, формата и сжатия. Время одного запроса зависит от прогрева JVM и кеша.",
    )
    save()

    page(4, "Как модель формирует тревогу")
    label(0.823, "Десять признаков", 14, teal, True)
    para(
        0.782,
        "Из 74 397 окон по пять минут получено 72 945 векторов признаков. В каждом окне вычисляются минимум, среднее и разброс давления, средние температура масла, ток и состояния COMP и DV_eletric.",
    )
    para(
        0.681,
        "Ещё три признака описывают давление, ток и COMP за последние полчаса. Для расчёта нужны шесть последовательных окон. Пропущенные интервалы не заполняются. Время сигнала соответствует концу окна.",
    )
    label(0.561, "Обучение и независимая проверка", 14, teal, True)
    table(
        0.502,
        ["Период", "Окон", "Назначение"],
        [
            ["Февраль 2020", "7 004", "Обучение Isolation Forest"],
            ["Март 2020", "7 510", "Настройка обоих порогов"],
            ["С апреля 2020", "35 167", "Проверка на четырёх утечках"],
            ["Апрель – июль 2022", "23 264", "Перенос без дообучения"],
        ],
        [0.08, 0.36, 0.49],
        0.036,
    )
    para(
        0.305,
        f"Isolation Forest строит 150 деревьев по 256 наблюдениям. Редкие сочетания признаков отделяются за меньшее число случайных разбиений. Обучение заняло {m['train_s']:.3f} с, весь этап с оценкой занял {fit['elapsed_s']} с при пике RSS {fit['peak_rss_mb']} МБ.",
    )
    para(
        0.175,
        f"Оба порога соответствуют 99,5-му процентилю мартовских оценок. Для модели это {f['threshold']:.4f}, для правила — минимум TP3 ниже {-b['threshold']:.3f} бар. Сигналы с разрывом до 30 минут объединяются в одну тревогу.",
    )
    save()

    page(5, "Задержка и ложные тревоги")
    label(0.833, "Минуты до первой тревоги после начала утечки", 13, teal, True)
    rows = []
    summary = []
    for year in ["2020", "2022"]:
        for l, r in zip(m[year]["forest"]["events"], m[year]["rule"]["events"]):
            rows.append(
                [
                    pd.Timestamp(l["start"]).strftime("%d.%m.%Y"),
                    "масло" if l["type"] == "oil" else "воздух",
                    delay(l),
                    delay(r),
                ]
            )
        for k, name in [("forest", "Isolation Forest"), ("rule", "Порог TP3")]:
            val = m[year][k]
            summary.append(
                [
                    year,
                    name,
                    val["detected"],
                    val["false"],
                    f"{val['false_per_day']:.3f}",
                ]
            )
    table(
        0.764,
        ["Дата", "Среда", "Isolation Forest", "Порог TP3"],
        rows,
        [0.08, 0.30, 0.49, 0.755],
        0.035,
    )
    label(0.488, "Тревоги относительно журнала оператора", 13, teal, True)
    table(
        0.428,
        ["Год", "Метод", "Эпизоды", "Ложные", "Ложные/сутки"],
        summary,
        [0.08, 0.20, 0.455, 0.611, 0.756],
        0.036,
    )
    para(
        0.242,
        "Считается первое начало серии тревог внутри эпизода. Сигналы вне аварий и часовых интервалов перед ними считаются ложными. Сутки наблюдений равны 288 доступным пятиминутным окнам.",
    )
    para(
        0.132,
        "Утечка масла длилась около 72 часов. Сигнал модели через 57,7 часа мог совпасть с другим отклонением. По одному эпизоду нельзя подтвердить способность модели распознавать утечки масла.",
    )
    save()

    page(6, "Как изменились сигналы датчиков")
    para(
        0.83,
        "Для каждого признака сравниваются тестовые окна 2020 и 2022 годов. Статистика Колмогорова–Смирнова (KS) измеряет максимальный разрыв между эмпирическими функциями распределения. Шкала от 0 до 1.",
    )
    names = dict(
        comp_30="COMP за 30 минут",
        temp="Температура масла",
        current_30="Ток за 30 минут",
        current="Ток",
        p_std="Разброс TP3",
        pressure="Среднее TP3",
        p_min="Минимум TP3",
        comp="COMP",
        valve="DV_eletric",
        pressure_30="TP3 за 30 минут",
    )
    pairs = sorted((v["ks"], names[k]) for k, v in m["drift"].items())
    a = fig.add_axes([0.38, 0.36, 0.50, 0.345])
    a.barh([t for v, t in pairs], [v for v, t in pairs], color=teal)
    for i, (v, t) in enumerate(pairs):
        a.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9)
    a.set(xlim=(0, 0.77), xlabel="Расстояние KS")
    para(
        0.265,
        "Медиана температуры масла снизилась с 64,7 до 56,7 °C. Среднее давление TP3 изменилось меньше остальных признаков по KS. Различия могут отражать режимы работы и частоту измерений.",
    )
    para(
        0.15,
        "Для инженера полезны оба метода. Проверка давления быстрее реагировала в 2022 году, но часто срабатывала вне аварий. Перед внедрением нужно проверить тревоги на других компрессорах и согласовать допустимую задержку.",
    )
    save()

    page(7, "Панель инженера")
    photo("dashboard.png", 0.31, 0.545)
    para(
        0.262,
        "В Streamlit можно выбрать набор данных, метод и эпизод. Заливка отмечает интервал из журнала. Точки показывают начало каждой серии тревог. Панель позволяет выгрузить участок телеметрии и изучить сдвиг распределений.",
    )
    para(
        0.13,
        "Команда make app запускает панель на сохранённых результатах. Команда make test проверяет границы событий, работу с пропусками, число строк, сохранённую модель и перенос порогов.",
    )
    save()
    page(8, "MacBook Air M2 и Yandex DataSphere")
    label(0.836, "Модель обнаружила те же шесть утечек", 15, teal, True)
    para(0.79, "Оба запуска обработали 8 633 888 записей. В каждом случае Isolation Forest дал 14 ложных тревог в 2020 году и одну в 2022 году. Задержки совпали с точностью до округления. Ни один сигнал не опередил начало утечки.")
    # Fixed reference runs, independent of subsequent local reruns.
    table(
        0.65,
        ["Показатель", "MacBook Air M2", "DataSphere"],
        [
            ["Обработка данных в Spark", "40,19 с", "85,77 с"],
            ["Пиковая память при обработке", "1 085 МБ", "1 723 МБ"],
            ["Обучение и оценка", "3,41 с", "4,13 с"],
            ["Из них обучение модели", "0,083 с", "0,218 с"],
            ["Пиковая память при моделировании", "268 МБ", "264 МБ"],
            ["Суммарное время двух этапов", "43,60 с", "89,90 с"],
        ],
        [0.08, 0.52, 0.76],
        0.043,
    )
    label(0.333, "Основная разница пришлась на обработку данных", 13, teal, True)
    para(0.292, "Из 46,30 с разницы между запусками 45,58 с пришлись на Spark. При моделировании пиковая память отличалась всего на 4 МБ. Один запуск в каждой среде не позволяет судить о скорости платформ в целом.")
    label(0.193, "Как проводили замеры", 12, teal, True)
    para(0.155, "В таблице приведены два контрольных запуска local[2] с готовыми CSV. Установка и загрузка данных в замеры не входят. Память измеряли по сумме RSS процессов каждые 0,2 с. Источники — журналы Mac и страницы 3–5 отчёта из DataSphere.")
    save()
    page(9, "Структура и воспроизведение")
    photo("directory.png", 0.46, 0.375)
    label(0.42, "Локальный запуск", 14, teal, True)
    para(
        0.375,
        "README.md содержит команды установки. На Mac команда make all запускает обработку обеих выборок, обучение и сборку отчёта. В каталоге reports находятся модель, метрики, оценки и план Spark.",
    )
    para(
        0.25,
        "MetroPT_Run.ipynb выполняет обработку и обучение в DataSphere или локально. MetroPT.ipynb показывает сохранённые результаты. Для обновления Object Storage нужна отдельная загрузка.",
    )
    link(
        0.115,
        "github.com/drozdyukov/ML_big_data",
        "https://github.com/drozdyukov/ML_big_data",
    )
    save()
