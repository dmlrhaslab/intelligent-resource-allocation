import duckdb

OUTPUT_FILE = "dataset_analysis_kestrel_duckdbv_analysis.txt"

con = duckdb.connect()

PARQUET_PATH = "Kestrel_Data/**/*.parquet"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    # ===== Dimension =====
    f.write("===== Dimension =====\n")
    res = con.execute(f"""
        SELECT COUNT(*) 
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
    """).fetchone()

    f.write(f"Total rows: {res[0]}\n\n")

    # ===== Columns =====
    f.write("===== Columns =====\n")
    cols = con.execute(f"""
        DESCRIBE SELECT * 
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
    """).fetchall()

    for col in cols:
        f.write(f"{col[0]} ({col[1]})\n")

    f.write("\n")

    # ===== Missing Values =====
    f.write("===== Missing Values =====\n")
    for col in cols:
        col_name = col[0]

        query = f"""
            SELECT COUNT(*) - COUNT("{col_name}")
            FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        """

        count = con.execute(query).fetchone()[0]

        if count > 0:
            f.write(f"{col_name}: {count}\n")

    f.write("\n")

    # ===== Unique Values =====
    f.write("===== Unique Values =====\n")

    for col in cols:
        col_name = col[0]

        query = f"""
            SELECT COUNT(DISTINCT "{col_name}")
            FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        """

        unique_count = con.execute(query).fetchone()[0]

        f.write(f"{col_name}: {unique_count}\n")

    f.write("\n")

    # ===== Numerical Statistics =====
    f.write("===== Numerical Statistics =====\n")

    numeric_cols = [col[0] for col in cols if col[1] in (
        "INTEGER", "BIGINT", "DOUBLE", "FLOAT"
    )]

    for col in numeric_cols:
        query = f"""
            SELECT
                MIN("{col}"),
                MAX("{col}"),
                AVG("{col}"),
                MEDIAN("{col}")
            FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        """

        min_val, max_val, avg_val, median_val = (
            con.execute(query).fetchone()
        )

        f.write(
            f"{col} -> "
            f"min: {min_val}, "
            f"max: {max_val}, "
            f"mean: {avg_val}, "
            f"median: {median_val}\n"
        )

    # ===== HEAD (5 rows) =====
    f.write("===== HEAD (5 rows) =====\n")

    head_rows = con.execute(f"""
        SELECT *
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        LIMIT 5
    """).fetchall()

    col_names = [col[0] for col in cols]
    f.write(" | ".join(col_names) + "\n")

    for row in head_rows:
        f.write(" | ".join(str(x) for x in row) + "\n")

    f.write("\n")

    # ===== States =====#
    f.write("===== STATES =====\n")

    states = con.execute(f"""
        SELECT 
            state_simple,
            COUNT(*) AS count,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS percentage
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        GROUP BY state_simple
        ORDER BY count DESC
    """).fetchall()

    for state, count, perc in states:
        f.write(f"{state}: {count} ({perc}%)\n")

    f.write("\n")

    # ===== Partitions =====#
    f.write("===== TOP PARTITION COMBINATIONS =====\n")

    combos = con.execute(f"""
        SELECT 
            partition,
            COUNT(*) AS count
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        WHERE partition IS NOT NULL AND partition != ''
        GROUP BY partition
        ORDER BY count DESC
        LIMIT 20
    """).fetchall()

    for part, count in combos:
        f.write(f"{part}: {count}\n")

    f.write("\n")

    #==== QOS ====#
    f.write("========= QOS ========\n")

    qos = con.execute(f"""
    SELECT 
        qos, 
        COUNT(*) AS count,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS percentage
    FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
    WHERE qos IS NOT NULL AND qos != ''
    GROUP BY qos
    ORDER BY count DESC
    """
    ).fetchall()

    for qos, count, perc in qos:
        f.write(f"{qos}: {count} ({perc}%)\n")

    f.write("\n")

    #=== Mem_req == 0 ====#
    f.write("===== MEM_REQ = 0 =====\n")

    mem_zero_count, total = con.execute(f"""
        SELECT 
            COUNT(*) FILTER (
                WHERE memory_req IS NULL
                OR memory_req = ''
                OR memory_req = '0'
                OR memory_req = '0M'
                OR memory_req = '0G'
            ) AS mem_zero,
            COUNT(*) AS total
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
    """).fetchone()

    perc = round(mem_zero_count * 100.0 / total, 2)

    f.write(f"Jobs with memory_req = 0: {mem_zero_count} ({perc}%)\n\n")

    # ===== MEM_REQ =====
    f.write("===== MEM_REQ (parsed) =====\n")

    suffixes = con.execute(rf"""
        SELECT regexp_extract(upper(trim(memory_req)), '[^0-9.]+$', 0) AS suffix,
               COUNT(*) AS n
        FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
        WHERE memory_req IS NOT NULL AND memory_req <> ''
        GROUP BY 1 ORDER BY n DESC
    """).fetchall()

    f.write("-- suffixes found --\n")
    for suf, n in suffixes:
        f.write(f"{suf if suf else '(none)'}: {n}\n")

    stats = con.execute(rf"""
        WITH raw AS (
            SELECT upper(trim(memory_req)) AS m,
                   GREATEST(nodes_req, 1)      AS nodes,
                   GREATEST(processors_req, 1) AS cores
            FROM read_parquet('{PARQUET_PATH}', union_by_name=True)
            WHERE memory_req IS NOT NULL
              AND memory_req NOT IN ('', '0', '0M', '0G', '0K')
        ),
        parsed AS (
            SELECT TRY_CAST(regexp_extract(m, '^([0-9]+\.?[0-9]*)', 1) AS DOUBLE) AS val,
                   regexp_extract(m, '([KMGT])', 1) AS unit,
                   regexp_extract(m, '([NC])$', 1) AS scope,
                   nodes, cores
            FROM raw
        ),
        gb AS (
            SELECT CASE unit
                       WHEN 'K' THEN val / 1048576.0
                       WHEN 'M' THEN val / 1024.0
                       WHEN 'G' THEN val
                       WHEN 'T' THEN val * 1024.0
                       ELSE val / 1024.0
                   END AS unit_gb,
                   scope, nodes, cores
            FROM parsed
            WHERE val IS NOT NULL
        ),
        final AS (
            SELECT unit_gb,
                   CASE WHEN scope = 'C' THEN unit_gb * cores
                        ELSE unit_gb * nodes END AS job_gb
            FROM gb
        )
        SELECT COUNT(*),
               AVG(unit_gb), MEDIAN(unit_gb), MIN(unit_gb), MAX(unit_gb),
               AVG(job_gb),  MEDIAN(job_gb),  MIN(job_gb),  MAX(job_gb),
               quantile_cont(job_gb, 0.25), quantile_cont(job_gb, 0.75)
        FROM final
    """).fetchone()

    labels = ["n", "as_submitted_mean", "as_submitted_median",
              "as_submitted_min", "as_submitted_max",
              "job_total_mean", "job_total_median",
              "job_total_min", "job_total_max",
              "job_total_p25", "job_total_p75"]

    f.write("\n-- GB --\n")
    for lab, val in zip(labels, stats):
        f.write(f"{lab}: {val}\n")

    f.write("\n")

print(f"Analysis completed → {OUTPUT_FILE}")