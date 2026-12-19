"""One-node Spark ETL. Run with Java 17."""

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path("data")
CSV = ROOT / "metro.csv"
OUT = ROOT / "monthly"
URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
FIELDS = "TP2 TP3 H1 DV_pressure Reservoirs Oil_temperature Motor_current COMP DV_eletric Towers MPG LPS Pressure_switch Oil_level Caudal_impulses".split()


def extract():
    ROOT.mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    if CSV.is_file() and CSV.stat().st_size == 0x0D03005B:
        import zlib

        crc = 0
        with CSV.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024**2), b""):
                crc = zlib.crc32(chunk, crc)
        if crc == 0xA58D0C9F:
            return
    for name, url in [
        (
            "mirror",
            "https://www.kaggle.com/api/v1/datasets/download/joebeachcapital/metropt-3-dataset",
        ),
        ("uci", URL),
    ]:
        archive = ROOT / (name + ".zip")
        if not archive.exists():
            if subprocess.call(
                ["curl", "-fLsS", "--retry", "2", url, "-o", str(archive)]
            ):
                continue
        if not zipfile.is_zipfile(archive):
            continue
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if item.CRC == 0xA58D0C9F and item.file_size == 0x0D03005B:
                    with z.open(item) as src, CSV.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
                    return
    raise ValueError("CSV differs from UCI MetroPT-3")


CSV2 = ROOT / "MetroPT2.csv"
URL2 = "https://zenodo.org/api/records/7766691/files/MetroPT2.csv/content"
MD5 = "056e04fd1874eaef4697d6b6657502c3"
FIELDS2 = (
    FIELDS[:6]
    + ["Flowmeter"]
    + FIELDS[6:]
    + ["gpsLat", "gpsLong", "gpsSpeed", "gpsQuality"]
)
SIGNALS = ["TP3", "Oil_temperature", "Motor_current", "COMP", "DV_eletric"]


def verified(path):
    if not path.exists() or path.stat().st_size != 1209663443:
        return False
    with path.open("rb") as src:
        return hashlib.file_digest(src, "md5").hexdigest() == MD5


def extract2():
    if verified(CSV2):
        return
    archive = ROOT / "metro2.zip"
    mirror = "https://www.kaggle.com/api/v1/datasets/download/beyaymen/metro-pt-2"
    temp = CSV2.with_suffix(".tmp")
    if not archive.exists():
        subprocess.call(["curl", "-fLsS", "--retry", "2", mirror, "-o", str(archive)])
    if zipfile.is_zipfile(archive):
        with (
            zipfile.ZipFile(archive) as z,
            z.open("MetroPT2.csv") as src,
            temp.open("wb") as dest,
        ):
            shutil.copyfileobj(src, dest)
    if not verified(temp):
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", URL2, "-o", str(temp)], check=True
        )
    if not verified(temp):
        raise ValueError("MetroPT2.csv differs from Zenodo record 7766691")
    temp.replace(CSV2)


def windows(df):
    return (
        df.groupBy(F.window("timestamp", "5 minutes").alias("w"))
        .agg(
            F.count("*").alias("samples"),
            F.min("TP3").alias("p_min"),
            F.avg("TP3").alias("pressure"),
            F.stddev_pop("TP3").alias("p_std"),
            F.avg("Oil_temperature").alias("temp"),
            F.avg("Motor_current").alias("current"),
            F.avg("COMP").alias("comp"),
            F.avg("DV_eletric").alias("valve"),
        )
        .select(F.col("w.end").alias("time"), "*")
        .drop("w")
    )


def process(spark, year, path, fields):
    prefix = "idx INT, " if year == "2020" else ""
    schema = prefix + "timestamp TIMESTAMP," + ",".join(f"{f} DOUBLE" for f in fields)
    with path.open() as stream:
        header = stream.readline().strip().lstrip(",").split(",")
    if header != ["timestamp"] + fields:
        raise ValueError(f"Unexpected columns in {path}")
    raw = spark.read.csv(str(path), schema=schema, header=True, mode="FAILFAST")
    out = OUT / year
    stats = {}

    def benchmark(df, key):
        start = perf_counter()
        n, avg = df.agg(F.count("*"), F.avg("TP3")).first()
        stats[key] = round(perf_counter() - start, 3)
        return n, avg

    n, avg = benchmark(raw, "csv_s")
    clean = (
        raw.select("timestamp", *FIELDS)
        .dropna(subset=["timestamp", *SIGNALS])
        .withColumn("month", F.date_format("timestamp", "yyyy-MM"))
    )
    (
        clean.repartition(8, "month")
        .write.mode("overwrite")
        .partitionBy("month")
        .option("compression", "zstd")
        .parquet(str(out))
    )
    df = spark.read.parquet(str(out))
    size, check = benchmark(df, "parquet_s")
    if size != n or abs(check - avg) > 1e-7:
        raise ValueError(f"Row count or pressure mismatch: {year}, {size}/{n}")
    bins = windows(df).cache()
    stats.update(
        rows=n,
        windows=bins.count(),
        csv_mb=path.stat().st_size / 1e6,
        parquet_mb=sum(p.stat().st_size for p in out.rglob("*.parquet")) / 1e6,
    )
    bins.write.mode("overwrite").parquet("data/windows/" + year)
    plan = bins._jdf.queryExecution().toString().replace(str(Path.cwd()), ".")
    bins.unpersist()
    print(year, stats, flush=True)
    return stats, plan


def run():
    extract()
    extract2()
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("MetroPT")
        .config("spark.driver.memory", "1536m")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.files.maxPartitionBytes", "32m")
        .getOrCreate()
    )
    try:
        by_year = {}
        plans = []
        for year, path, fields in [("2020", CSV, FIELDS), ("2022", CSV2, FIELDS2)]:
            by_year[year], plan = process(spark, year, path, fields)
            plans.append(year + "\n" + plan)
        total = {
            k: sum(row[k] for row in by_year.values())
            for k in ("rows", "windows", "csv_mb", "parquet_mb")
        }
        Path("reports/plan.txt").write_text("\n".join(plans))
        Path("reports/etl.json").write_text(
            json.dumps(dict(**total, by_year=by_year), indent=2)
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    run()
