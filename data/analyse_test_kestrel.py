import pandas as pd
import matplotlib.pyplot as plt

PARQUET_PATH = "Kestrel/processed/kestrel_test.parquet"

# ── Load ───────────────────────────────────────
df = pd.read_parquet(PARQUET_PATH, columns=["submit_time"])

df["submit_time"] = pd.to_datetime(df["submit_time"], utc=True)

print(f"Total jobs: {len(df):,}")

# ───────────────────────────────────────────────
# 1. DENSIDADE TEMPORAL (por hora)
# ───────────────────────────────────────────────
density_hour = (
    df.set_index("submit_time")
      .resample("1H")
      .size()
      .rename("jobs_per_hour")
)

# suavização (24h)
density_hour_smooth = density_hour.rolling(24).mean()

plt.figure(figsize=(14,6))
plt.plot(density_hour, alpha=0.3, label="Raw")
plt.plot(density_hour_smooth, linewidth=2, label="Smoothed (24h)")
plt.title("Job Arrival Density (Hourly)")
plt.xlabel("Time")
plt.ylabel("Jobs/hour")
plt.legend()
plt.grid(True)
plt.show()

# ───────────────────────────────────────────────
# 2. DENSIDADE DIÁRIA
# ───────────────────────────────────────────────
density_day = (
    df.set_index("submit_time")
      .resample("1D")
      .size()
      .rename("jobs_per_day")
)

plt.figure(figsize=(14,5))
plt.plot(density_day)
plt.title("Job Arrival Density (Daily)")
plt.xlabel("Time")
plt.ylabel("Jobs/day")
plt.grid(True)
plt.show()

# ───────────────────────────────────────────────
# 3. HEATMAP (hora vs dia da semana)
# ───────────────────────────────────────────────
df["hour"] = df["submit_time"].dt.hour
df["weekday"] = df["submit_time"].dt.dayofweek  # 0=Monday

heatmap = df.groupby(["weekday", "hour"]).size().unstack(fill_value=0)

plt.figure(figsize=(10,5))
plt.imshow(heatmap, aspect="auto")
plt.colorbar(label="Jobs")
plt.title("Heatmap: Weekday vs Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Day of Week (0=Mon)")
plt.show()

# ───────────────────────────────────────────────
# 4. INTER-ARRIVAL TIMES (CRÍTICO)
# ───────────────────────────────────────────────
df_sorted = df.sort_values("submit_time")
inter_arrival = df_sorted["submit_time"].diff().dt.total_seconds().dropna()

plt.figure(figsize=(10,5))
plt.hist(inter_arrival, bins=100)
plt.yscale("log")
plt.title("Inter-arrival Time Distribution (log scale)")
plt.xlabel("Seconds between jobs")
plt.ylabel("Frequency")
plt.show()

# ───────────────────────────────────────────────
# 5. ESTATÍSTICAS IMPORTANTES
# ───────────────────────────────────────────────
print("\n===== ESTATÍSTICAS =====")
print(f"Média jobs/hora: {density_hour.mean():.2f}")
print(f"Pico jobs/hora: {density_hour.max()}")
print(f"Média jobs/dia: {density_day.mean():.2f}")
print(f"Pico jobs/dia: {density_day.max()}")

print("\nInter-arrival:")
print(f"Média: {inter_arrival.mean():.2f} s")
print(f"Mediana: {inter_arrival.median():.2f} s")
print(f"P95: {inter_arrival.quantile(0.95):.2f} s")