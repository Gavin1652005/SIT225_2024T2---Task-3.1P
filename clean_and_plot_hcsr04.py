import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--file", "-f", required=True, help="Path to CSV or XLSX export")
p.add_argument("--min_cm", type=float, default=1.0)
p.add_argument("--max_cm", type=float, default=500.0) 
p.add_argument("--despike_cm", type=float, default=120.0) 
p.add_argument("--resample", default="auto", choices=["auto","off"])
args = p.parse_args()
path = Path(args.file)
assert path.exists(), f"File not found: {path}"

ext = path.suffix.lower()
if ext == ".csv":
    df = pd.read_csv(path)
elif ext in (".xlsx", ".xls"):
    df = pd.read_excel(path)
else:
    raise SystemExit(f"Unsupported file type: {ext}")

print("\nColumns:", df.columns.tolist())
n0 = len(df)

def pick_col(columns, tokens):
    for c in columns:
        lc = c.lower().strip()
        if any(t in lc for t in tokens):
            return c
    return None

time_col = pick_col(df.columns, ["time","timestamp","date"])
val_col  = pick_col(df.columns, ["distance","value","reading","val"])

if not time_col or not val_col:
    raise SystemExit(f"Could not find timestamp/value columns. Got: {df.columns.tolist()}")

df = df[[time_col, val_col]].rename(columns={time_col:"timestamp", val_col:"distance"})
print(f"Using columns -> timestamp: '{time_col}', value: '{val_col}'")

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
n1 = len(df); print(f"After time parse: {n1}/{n0} rows")

plt.figure()
plt.plot(df["timestamp"], df["distance"])
plt.xlabel("Time"); plt.ylabel("Raw value"); plt.title("RAW distance (as exported)")
plt.tight_layout()
plt.savefig(path.with_name("ultrasonic_raw_plot.png"), dpi=150)

df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
df = df.dropna(subset=["distance"]).reset_index(drop=True)
med = df["distance"].median()
if med > 1000:
    df["distance"] = df["distance"] / 10.0 
    print("Auto-converted mm → cm (÷10) based on median value")

mask = (df["distance"] >= args.min_cm) & (df["distance"] <= args.max_cm)
df = df[mask].reset_index(drop=True)
n2 = len(df); print(f"After range filter [{args.min_cm},{args.max_cm}] cm: {n2}/{n1} rows")

df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
med3 = df["distance"].rolling(3, center=True, min_periods=1).median()
spikes = (df["distance"] - med3).abs() > args.despike_cm
spike_count = int(spikes.sum())
df.loc[spikes, "distance"] = np.nan
print(f"Marked spikes as NaN: {spike_count} rows (>±{args.despike_cm} cm)")

freq = None
if args.resample == "auto":
    diffs = df["timestamp"].diff().dropna()
    if not diffs.empty:
        secs = np.median(diffs.dt.total_seconds())
        approx = max(1, int(round(secs)))
        if approx <= 5:
            freq = f"{approx}S"
            print(f"Resampling to ~{approx}s cadence ({freq})")
        else:
            print(f"Skipping resample (median gap ~{approx}s > 5s)")
else:
    print("Resample: off")

if freq:
    df = df.set_index("timestamp").resample(freq).mean()
    df["distance"] = df["distance"].interpolate()
    df = df.reset_index()

before_drop = len(df)
df = df.dropna(subset=["distance"]).reset_index(drop=True)
print(f"Dropped remaining NaNs: {before_drop - len(df)} rows; final rows: {len(df)}")

clean_csv = path.with_name("ultrasonic_clean.csv")
df.rename(columns={"distance":"distance_cm"}).to_csv(clean_csv, index=False)
print(f"Saved cleaned CSV → {clean_csv}")

plt.figure()
plt.plot(df["timestamp"], df["distance"])
plt.xlabel("Time"); plt.ylabel("Distance (cm)")
plt.title("HC-SR04 Distance Over Time (CLEANED)")
plt.tight_layout()
out_png = path.with_name("ultrasonic_distance_line.png")
plt.savefig(out_png, dpi=150)
plt.show()
print(f"Saved plot → {out_png}")

