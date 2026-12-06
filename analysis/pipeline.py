import json
import os
import numpy as np
import pandas as pd


def load_solar_data(gen_csv_path: str, weather_csv_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1: Load generation and weather CSVs and verify required columns."""
    required_gen_cols = {'DATE_TIME', 'PLANT_ID', 'DC_POWER', 'AC_POWER'}
    required_weather_cols = {'DATE_TIME', 'PLANT_ID', 'IRRADIATION'}

    gen_df = pd.read_csv(gen_csv_path)
    weather_df = pd.read_csv(weather_csv_path)

    missing_gen = required_gen_cols - set(gen_df.columns)
    missing_weather = required_weather_cols - set(weather_df.columns)
    if missing_gen or missing_weather:
        raise ValueError(
            f"Missing required columns. Gen missing: {missing_gen}, Weather missing: {missing_weather}"
        )

    return gen_df, weather_df


def standardize_and_merge(gen_df: pd.DataFrame, weather_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 2: Parse timestamps, convert numeric columns, log conversion failures, and merge."""
    gen = gen_df.copy()
    weather = weather_df.copy()

    # Flexible timestamp parsing across Kaggle Solar CSV variants
    gen['dt'] = pd.to_datetime(gen['DATE_TIME'], format='mixed', dayfirst=True, errors='coerce')
    weather['dt'] = pd.to_datetime(weather['DATE_TIME'], format='mixed', dayfirst=True, errors='coerce')

    # If dayfirst=True fails on YYYY-MM-DD, fallback on NaT rows with dayfirst=False
    if gen['dt'].isna().any():
        mask = gen['dt'].isna()
        gen.loc[mask, 'dt'] = pd.to_datetime(gen.loc[mask, 'DATE_TIME'], format='mixed', dayfirst=False, errors='coerce')
    if weather['dt'].isna().any():
        mask = weather['dt'].isna()
        weather.loc[mask, 'dt'] = pd.to_datetime(weather.loc[mask, 'DATE_TIME'], format='mixed', dayfirst=False, errors='coerce')

    for col in ['DC_POWER', 'AC_POWER', 'DAILY_YIELD', 'TOTAL_YIELD']:
        if col in gen.columns:
            gen[col] = pd.to_numeric(gen[col], errors='coerce')

    for col in ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors='coerce')

    gen_bad_dt = int(gen['dt'].isna().sum())
    weather_bad_dt = int(weather['dt'].isna().sum())

    gen = gen.dropna(subset=['dt']).copy()
    weather = weather.dropna(subset=['dt']).copy()

    # Round/floor to minute so minor second differences don't break merges
    gen['dt'] = gen['dt'].dt.floor('min')
    weather['dt'] = weather['dt'].dt.floor('min')

    agg_cols = {c: 'sum' for c in ['DC_POWER', 'AC_POWER'] if c in gen.columns}
    gen_grouped = gen.groupby(['PLANT_ID', 'dt'], as_index=False).agg(agg_cols)

    w_cols = ['PLANT_ID', 'dt', 'IRRADIATION']
    for opt in ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE']:
        if opt in weather.columns:
            w_cols.append(opt)
    weather_grouped = weather[w_cols].groupby(['PLANT_ID', 'dt'], as_index=False).mean(numeric_only=True)

    merged = pd.merge(gen_grouped, weather_grouped, on=['PLANT_ID', 'dt'], how='inner')
    logs = {
        'gen_invalid_timestamps': gen_bad_dt,
        'weather_invalid_timestamps': weather_bad_dt,
        'gen_grouped_rows': int(len(gen_grouped)),
        'weather_grouped_rows': int(len(weather_grouped)),
        'merged_rows': int(len(merged)),
    }
    return merged, logs

def filter_subset(df: pd.DataFrame, plant_id: int | str | None = None) -> pd.DataFrame:
    """Stage 3: Apply unique REN-03 filter (daytime window + active irradiance)."""
    sub = df.copy()
    if plant_id is not None and 'PLANT_ID' in sub.columns:
        sub = sub[sub['PLANT_ID'] == plant_id]

    hour = sub['dt'].dt.hour
    sub = sub[(hour >= 6) & (hour <= 18) & (sub['IRRADIATION'] > 0)].copy()
    sub = sub.sort_values('dt').reset_index(drop=True)
    return sub


def clean_subset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 4: Handle missing/invalid values, deduplicate, and flag IQR outliers."""
    raw_count = int(len(df))
    cleaned = df.drop_duplicates().copy()
    dupes_removed = raw_count - int(len(cleaned))

    # Flag negative power or negative irradiance as invalid
    invalid_mask = (cleaned['DC_POWER'] < 0) | (cleaned['AC_POWER'] < 0) | (cleaned['IRRADIATION'] < 0)
    invalid_flagged = int(invalid_mask.sum())
    cleaned = cleaned[~invalid_mask].copy()

    before_na = int(len(cleaned))
    cleaned = cleaned.dropna(subset=['DC_POWER', 'AC_POWER', 'IRRADIATION']).copy()
    missing_removed = before_na - int(len(cleaned))

    # Flag IQR outliers on AC_POWER without deleting them automatically
    q1, q3 = np.percentile(cleaned['AC_POWER'].to_numpy(dtype=float), [25, 75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned['outlier_iqr_ac'] = (cleaned['AC_POWER'] < lower_fence) | (cleaned['AC_POWER'] > upper_fence)

    summary = {
        'raw_rows': raw_count,
        'duplicates_removed': dupes_removed,
        'invalid_flagged_excluded': invalid_flagged,
        'missing_removed': missing_removed,
        'iqr_outliers_flagged': int(cleaned['outlier_iqr_ac'].sum()),
        'final_rows': int(len(cleaned)),
    }
    return cleaned.reset_index(drop=True), summary


def compute_analytics(df: pd.DataFrame, ddof: int = 1) -> dict:
    """Stage 5: Compute NumPy descriptive stats, spread/skew, correlation, and 2-group comparison."""
    if len(df) < 2:
        raise ValueError("Insufficient observations to compute analytics.")

    ac = df['AC_POWER'].to_numpy(dtype=float)
    irr = df['IRRADIATION'].to_numpy(dtype=float)

    def summarize_arr(arr: np.ndarray) -> dict:
        n = int(arr.size)
        mean_val = float(np.mean(arr))
        median_val = float(np.median(arr))
        std_val = float(np.std(arr, ddof=ddof)) if n > ddof else float('nan')
        var_val = float(np.var(arr, ddof=ddof)) if n > ddof else float('nan')
        q25, q75 = np.percentile(arr, [25, 75])
        iqr_val = float(q75 - q25)
        skew_val = float(np.mean(((arr - mean_val) / std_val) ** 3)) if std_val > 0 else float('nan')
        return {
            'count': n,
            'mean': round(mean_val, 3),
            'median': round(median_val, 3),
            'std': round(std_val, 3),
            'var': round(var_val, 3),
            'iqr': round(iqr_val, 3),
            'skewness': round(skew_val, 3),
        }

    corr_matrix = np.corrcoef(irr, ac)
    r_val = float(corr_matrix[0, 1]) if irr.std() > 0 and ac.std() > 0 else float('nan')

    irr_threshold = float(np.median(irr))
    high_irr = df[df['IRRADIATION'] >= irr_threshold]['AC_POWER'].to_numpy(dtype=float)
    low_irr = df[df['IRRADIATION'] < irr_threshold]['AC_POWER'].to_numpy(dtype=float)

    return {
        'ddof': ddof,
        'ac_power': summarize_arr(ac),
        'irradiation': summarize_arr(irr),
        'pearson_r_irr_ac': round(r_val, 4),
        'irr_threshold': round(irr_threshold, 3),
        'high_irradiance_group': {'n': int(high_irr.size), 'mean_ac': round(float(np.mean(high_irr)), 3) if high_irr.size else None},
        'low_irradiance_group': {'n': int(low_irr.size), 'mean_ac': round(float(np.mean(low_irr)), 3) if low_irr.size else None},
    }


def save_pipeline_artifacts(cleaned_df: pd.DataFrame, summary: dict, analytics: dict, out_dir: str) -> None:
    """Stage 8: Export cleaned CSV and JSON summaries."""
    os.makedirs(out_dir, exist_ok=True)
    cleaned_df.to_csv(os.path.join(out_dir, 'cleaned_dataset.csv'), index=False)
    with open(os.path.join(out_dir, 'pipeline_report.json'), 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'analytics': analytics}, f, indent=2)


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def generate_visualizations(cleaned_df: pd.DataFrame, out_dir: str) -> dict:
    """Stage 6: Generate 3 static graphs and 2 playable HTML animations from cleaned data."""
    os.makedirs(out_dir, exist_ok=True)

    df = cleaned_df.copy()
    df['dt'] = pd.to_datetime(df['dt'])
    df['hour'] = df['dt'].dt.hour

    irr_median = float(np.median(df['IRRADIATION'].to_numpy(dtype=float)))
    df['regime'] = np.where(
        df['IRRADIATION'] >= irr_median,
        'High Irradiance (Clearer Sky)',
        'Low/Attenuated Irradiance (Cloud Interference)',
    )

    # ---------------------------------------------------------
    # Static Graph 1: AC Power vs. Irradiance Scatter Plot
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for regime_name, grp in df.groupby('regime'):
        ax.scatter(
            grp['IRRADIATION'],
            grp['AC_POWER'],
            alpha=0.65,
            s=22,
            label=f"{regime_name} (n={len(grp)})",
        )
    ax.set_title('REN-03: AC Power Output vs. Solar Irradiance')
    ax.set_xlabel('Irradiance (kW/m²)')
    ax.set_ylabel('AC Power (kW)')
    ax.legend(loc='upper left', fontsize=8.5)
    ax.grid(True, linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'static_plot_1.png'), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------
    # Static Graph 2: AC Power Distribution Boxplot by Regime
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    regimes = [
        'Low/Attenuated Irradiance (Cloud Interference)',
        'High Irradiance (Clearer Sky)',
    ]
    data_groups = [
        df[df['regime'] == r]['AC_POWER'].to_numpy(dtype=float)
        for r in regimes
    ]
    ax.boxplot(data_groups, tick_labels=['Cloud-Attenuated', 'High Irradiance'], patch_artist=True)
    ax.set_title('REN-03: AC Power Distribution Across Irradiance Regimes')
    ax.set_ylabel('AC Power (kW)')
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'static_plot_2.png'), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------
    # Static Graph 3: Mean Hourly Daytime Profile
    # ---------------------------------------------------------
    hourly = df.groupby('hour', as_index=False).agg(
        mean_ac=('AC_POWER', 'mean'),
        mean_irr=('IRRADIATION', 'mean'),
    )
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax2 = ax1.twinx()

    l1 = ax1.plot(hourly['hour'], hourly['mean_ac'], marker='o', color='#1D4ED8', label='Mean AC Power (kW)')
    l2 = ax2.plot(hourly['hour'], hourly['mean_irr'], marker='s', linestyle='--', color='#D97706', label='Mean Irradiance (kW/m²)')

    ax1.set_title('REN-03: Mean Daytime AC Power & Irradiance by Hour')
    ax1.set_xlabel('Hour of Day (24h Clock)')
    ax1.set_ylabel('Mean AC Power (kW)', color='#1D4ED8')
    ax2.set_ylabel('Mean Irradiance (kW/m²)', color='#D97706')
    ax1.set_xticks(hourly['hour'])
    ax1.grid(True, linestyle='--', alpha=0.4)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'static_plot_3.png'), dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------
    # Animation 1: Chronological Timestamp Window Progression
    # ---------------------------------------------------------
    anim1_df = df.head(48).reset_index(drop=True)
    fig1, ax1_anim = plt.subplots(figsize=(7.5, 4.2))
    ax1_anim.set_xlim(0, max(len(anim1_df) - 1, 1))
    max_ac = max(float(anim1_df['AC_POWER'].max()) * 1.1, 1.0)
    ax1_anim.set_ylim(0, max_ac)
    ax1_anim.set_title('Animation 1: Chronological AC Power Progression (First 48 Daytime Intervals)')
    ax1_anim.set_xlabel('Observation Index (15-min Intervals)')
    ax1_anim.set_ylabel('AC Power (kW)')
    ax1_anim.grid(True, linestyle='--', alpha=0.4)

    line_anim1, = ax1_anim.plot([], [], marker='o', color='#1D4ED8', lw=2)
    x_vals, y_vals = [], []

    def update_anim1(frame_idx):
        row = anim1_df.iloc[frame_idx]
        x_vals.append(frame_idx)
        y_vals.append(float(row['AC_POWER']))
        line_anim1.set_data(x_vals, y_vals)
        ax1_anim.set_xlabel(f"Interval {frame_idx + 1}/{len(anim1_df)} | Timestamp: {row['dt']} (15-min step)")
        return (line_anim1,)

    anim1 = FuncAnimation(fig1, update_anim1, frames=len(anim1_df), interval=250, blit=False)
    anim1_html = anim1.to_jshtml()
    with open(os.path.join(out_dir, 'animation_1_daily_profile.html'), 'w', encoding='utf-8') as f:
        f.write(anim1_html)
    plt.close(fig1)

    # ---------------------------------------------------------
    # Animation 2: Hourly Daytime Mean Progression by Regime
    # ---------------------------------------------------------
    hours_sorted = sorted(df['hour'].unique())
    high_means = [
        float(df[(df['hour'] == h) & (df['regime'] == 'High Irradiance (Clearer Sky)')]['AC_POWER'].mean())
        if len(df[(df['hour'] == h) & (df['regime'] == 'High Irradiance (Clearer Sky)')]) > 0
        else 0.0
        for h in hours_sorted
    ]
    low_means = [
        float(df[(df['hour'] == h) & (df['regime'] == 'Low/Attenuated Irradiance (Cloud Interference)')]['AC_POWER'].mean())
        if len(df[(df['hour'] == h) & (df['regime'] == 'Low/Attenuated Irradiance (Cloud Interference)')]) > 0
        else 0.0
        for h in hours_sorted
    ]

    fig2, ax2_anim = plt.subplots(figsize=(7.5, 4.2))
    ax2_anim.set_xlim(min(hours_sorted) - 0.5, max(hours_sorted) + 0.5)
    ax2_anim.set_ylim(0, max(max(high_means + low_means) * 1.15, 1.0))
    ax2_anim.set_title('Animation 2: Hourly Mean AC Power Across Irradiance Regimes')
    ax2_anim.set_xlabel('Hour of Day (24h Frame Variable)')
    ax2_anim.set_ylabel('Mean AC Power (kW)')
    ax2_anim.grid(True, linestyle='--', alpha=0.4)

    h_line, = ax2_anim.plot([], [], marker='o', color='#1D4ED8', lw=2, label='High Irradiance')
    l_line, = ax2_anim.plot([], [], marker='s', color='#D97706', lw=2, label='Cloud-Attenuated')
    ax2_anim.legend(loc='upper left', fontsize=8.5)

    def update_anim2(idx):
        xs = hours_sorted[: idx + 1]
        h_line.set_data(xs, high_means[: idx + 1])
        l_line.set_data(xs, low_means[: idx + 1])
        ax2_anim.set_xlabel(f"Hour Frame: {hours_sorted[idx]:02d}:00 (24h Clock)")
        return h_line, l_line

    anim2 = FuncAnimation(fig2, update_anim2, frames=len(hours_sorted), interval=450, blit=False)
    anim2_html = anim2.to_jshtml()
    with open(os.path.join(out_dir, 'animation_2_regime_comparison.html'), 'w', encoding='utf-8') as f:
        f.write(anim2_html)
    plt.close(fig2)

    return {
        'static_plots': [
            'static_plot_1.png',
            'static_plot_2.png',
            'static_plot_3.png',
        ],
        'animations': [
            {'title': 'Chronological AC Power Progression', 'file': 'animation_1_daily_profile.html', 'html': anim1_html},
            {'title': 'Hourly Mean AC Power by Irradiance Regime', 'file': 'animation_2_regime_comparison.html', 'html': anim2_html},
        ],
    }


def run_full_pipeline(gen_csv_path: str, weather_csv_path: str, out_dir: str, plant_id: int | None = None, ddof: int = 1) -> dict:
    """Orchestrates Stages 1-8 and returns structured results for Flask views."""
    gen_df, weather_df = load_solar_data(gen_csv_path, weather_csv_path)
    merged_df, std_logs = standardize_and_merge(gen_df, weather_df)
    filtered_df = filter_subset(merged_df, plant_id=plant_id)
    if filtered_df.empty:
        raise ValueError("Filtered subset is empty. Check plant filter, timestamps, and irradiance values.")

    cleaned_df, clean_summary = clean_subset(filtered_df)
    analytics = compute_analytics(cleaned_df, ddof=ddof)
    viz = generate_visualizations(cleaned_df, out_dir)
    save_pipeline_artifacts(cleaned_df, {**std_logs, **clean_summary}, analytics, out_dir)

    return {
        'summary': {**std_logs, **clean_summary},
        'analytics': analytics,
        'static_plots': viz['static_plots'],
        'animations': viz['animations'],
        'preview_columns': list(cleaned_df.columns),
        'preview_rows': cleaned_df.head(15).astype(str).to_dict(orient='records'),
    }