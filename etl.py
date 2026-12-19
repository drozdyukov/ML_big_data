"""One-node Spark ETL. Run with Java 17."""
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from time import perf_counter
from pyspark.sql import SparkSession, functions as F

ROOT = Path("data")
CSV = ROOT / "metro.csv"
OUT = ROOT / "monthly"
URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
FIELDS = "TP2 TP3 H1 DV_pressure Reservoirs Oil_temperature Motor_current COMP DV_eletric Towers MPG LPS Pressure_switch Oil_level Caudal_impulses".split()


def extract():
    ROOT.mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    for name, url in [("mirror", "https://www.kaggle.com/api/v1/datasets/download/joebeachcapital/metropt-3-dataset"), ("uci", URL)]:
        archive = ROOT / (name+".zip")
        if not archive.exists():
            if subprocess.call(["curl", "-fLsS", "--retry", "2", url, "-o", str(archive)]):
                continue
        if not zipfile.is_zipfile(archive):
            continue
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                if item.CRC == 0xa58d0c9f and item.file_size == 0x0d03005b:
                    with z.open(item) as src, CSV.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
                    return
    raise ValueError("CSV differs from UCI MetroPT-3")


def run():
    extract()
    spark = (SparkSession.builder.master("local[2]").appName("MetroPT")
             .config("spark.driver.memory", "1536m")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.files.maxPartitionBytes", "32m").getOrCreate())
    try:
        schema = "idx INT, timestamp TIMESTAMP," + ",".join(f"{f} DOUBLE" for f in FIELDS)
        raw = spark.read.csv(str(CSV), schema=schema, header=True, mode="FAILFAST")
        stats = {}
        def benchmark(df, key):
            start = perf_counter()
            n, avg = df.agg(F.count("*"), F.avg("TP3")).first()
            stats[key] = round(perf_counter()-start, 3)
            return n, avg
        n, avg = benchmark(raw, "csv_s")
        clean = raw.dropna().drop("idx").withColumn("month", F.date_format("timestamp", "yyyy-MM"))
        (clean.repartition(8, "month").write.mode("overwrite").partitionBy("month")
         .option("compression", "zstd").parquet(str(OUT)))
        df = spark.read.parquet(str(OUT))
        size, check = benchmark(df, "parquet_s")
        assert size == n == 1516948 and abs(check-avg)<1e-7
        bins = (df.groupBy(F.window("timestamp","5 minutes").alias("w"))
                .agg(F.count("*").alias("samples"), F.min("TP3").alias("p_min"),
                     F.avg("TP3").alias("pressure"), F.stddev_pop("TP3").alias("p_std"),
                     F.avg("Oil_temperature").alias("temp"), F.avg("Motor_current").alias("current"),
                     F.avg("COMP").alias("comp"), F.avg("DV_eletric").alias("valve"))
                .select(F.col("w.end").alias("time"), "*").drop("w").cache())
        stats.update(rows=n, windows=bins.count(), csv_mb=CSV.stat().st_size/1e6,
                     parquet_mb=sum(p.stat().st_size for p in OUT.rglob("*.parquet"))/1e6)
        bins.write.mode("overwrite").parquet("data/bins")
        Path("reports/plan.txt").write_text(bins._jdf.queryExecution().toString().replace(str(Path.cwd()), "."))
        bins.unpersist()
        Path("reports/etl.json").write_text(json.dumps(stats,indent=2))
        print(stats)
    finally:
        spark.stop()


if __name__ == "__main__":
    run()
