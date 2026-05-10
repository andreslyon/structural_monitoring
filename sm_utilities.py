import pandas as pd
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import os
from pathlib import Path
import colorsys


def adjust_lightness(color, factor=0.7):
    """
    factor < 1 → darker
    factor > 1 → lighter
    """
    r, g, b , _= color
    h, l, s = colorsys.rgb_to_hls(r, g, b)

    l = max(0, min(1, l * factor))

    return colorsys.hls_to_rgb(h, l, s)


def read_acceleration_timeseries(file_path):
    """
    Reads a CSV file with acceleration data and returns a time series of z-acceleration
    along with the sampling frequency.

    Parameters:
    file_path (str): Path to the CSV file.

    Returns:
    tuple: (pd.Series with time as index and z-acceleration as values, sampling_frequency in Hz)
    """
    # Read the CSV file
    df = pd.read_csv(file_path)
    n_std = 3
    # Extract time and z-acceleration columns
    time_col = "Time (s)"

    cols = [c for c in df.columns if c != time_col]
    mask = np.ones(len(df), dtype=bool)
    for col in cols:

        data = df[col]

        mean = data.mean()
        std = data.std()

        col_mask = np.abs(data - mean) < n_std * std

        mask &= col_mask

    df = df[mask].reset_index(drop=True)

    # Calculate sampling frequency
    time_values = df[time_col].values
    time_diffs = np.diff(time_values)
    mean_dt = np.mean(time_diffs)
    sampling_frequency = 1 / mean_dt

    return df, sampling_frequency

def low_pass_filter(acceleration_df, fs, cutoff_freq=6, order=4):
    time_col = "Time (s)"

    filtered_df = acceleration_df.copy()

    nyquist = 0.5 * fs
    normal_cutoff = cutoff_freq / nyquist

    b, a = butter(
        order,
        normal_cutoff,
        btype='low',
        analog=False
    )

    # Filter all numeric columns except time
    signal_cols = [
        col for col in acceleration_df.columns
        if col != time_col
        and np.issubdtype(acceleration_df[col].dtype, np.number)
    ]

    for col in signal_cols:

        signal = acceleration_df[col].values

        # optional: remove mean
        signal = signal - np.mean(signal)

        filtered_signal = filtfilt(b, a, signal)

        filtered_df[col] = filtered_signal

    return filtered_df


def plot_accelerations(
    df,
    title="Aceleraciones Filtradas",
    figsize=(12, 7),
    linewidth=1.4,
    save_path=None,
    save_pdf=False,
    pdf_dir=None
):
    """
    Plots x, y, z accelerations vs time with a cleaner engineering-style layout.

    Optionally saves figure as PNG and/or PDF.
    """

    time_col = "Time (s)"

    accel_cols = [
        col for col in df.columns
        if col != time_col
        and np.issubdtype(df[col].dtype, np.number)
    ][0:3]  # limit to first 3 numeric columns

    time = df[time_col].values

    # -----------------------------
    # STYLE (cleaner / report-like)
    # -----------------------------

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10
    })

    fig, axes = plt.subplots(
        len(accel_cols),
        1,
        figsize=figsize,
        sharex=True
    )

    if len(accel_cols) == 1:
        axes = [axes]

    # consistent color cycle
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(accel_cols)))

    # -----------------------------
    # PLOTTING
    # -----------------------------
    for i, (ax, col) in enumerate(zip(axes, accel_cols)):
        v = col.split()[2]
        print("ax:", col )
        ax.plot(
            time,
            df[col].values,
            linewidth=linewidth,
            color=colors[i],
            label=v
        )

        ax.set_ylabel("Acc. [m/s²]")

        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

        ax.legend(loc="upper right", frameon=False)

        # cleaner frame
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Tiempo [s]")

    fig.suptitle(title, fontweight="bold")

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)

    # -----------------------------
    # SAVE PNG
    # -----------------------------

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    # -----------------------------
    # SAVE PDF (report-ready)
    # -----------------------------

    if save_pdf and pdf_dir is not None:
        pdf_dir = Path(pdf_dir)
        pdf_dir.mkdir(parents=True, exist_ok=True)


        pdf_name = pdf_dir / (Path(save_path).stem if save_path else "acceleration_plot") 
        pdf_name = pdf_name.with_suffix(".pdf")

        plt.savefig(pdf_name, format="pdf", bbox_inches="tight")

    plt.show()



def plot_xyz_accelerations(
    acc_df,
    filtered_df=None,
    xyz_cols=("x", "y", "z"),
    time_col="Time (s)",
    title="XYZ Accelerations (Raw vs Filtered)",
    figsize=(12, 7),
    linewidth=1.4,
    save_path=None
):
    """
    Plots x, y, z accelerations (raw and optionally filtered)
    in a clean engineering-style format.
    """

    # Map to dataset column naming
    xyz_cols = [f"Linear Acceleration {v} (m/s^2)" for v in xyz_cols]

    time = acc_df[time_col].values

    # -----------------------------
    # STYLE (consistent with plot_accelerations)
    # -----------------------------

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10
    })

    fig, axes = plt.subplots(
        len(xyz_cols),
        1,
        figsize=figsize,
        sharex=True
    )

    if len(xyz_cols) == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0, 0.8, len(xyz_cols)))
    # -----------------------------
    # PLOTTING
    # -----------------------------

    for i, (ax, col) in enumerate(zip(axes, xyz_cols)):
        base_color = colors[i]
        filtered_color = adjust_lightness(base_color, factor=0.6)

        # raw
        ax.plot(
            time,
            acc_df[col].values,
            label="raw",
            color=colors[i],
            linewidth=linewidth,
            alpha=0.9
        )

        # filtered
        if filtered_df is not None:
            ax.plot(
                time,
                filtered_df[col].values,
                label="filtered",
                color=filtered_color,
                linewidth=linewidth,
                linestyle="--",
                alpha=0.9
            )

        ax.set_ylabel("Acc [m/s²]")

        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

        ax.legend(frameon=False, loc="upper right")

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Time [s]")

    fig.suptitle(title, fontweight="bold")

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)

    # -----------------------------
    # OPTIONAL SAVE
    # -----------------------------

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
def store_peak_results(
        
    df_raw,
    df_filtered,
    file_path,
    results_dir="results",
    results_file="peak_acceleration_results.csv"
):
    """
    Computes peak accelerations + variation from pre-filtered data
    and appends results to a CSV file.

    Assumes filtering is already done outside.
    """

    os.makedirs(results_dir, exist_ok=True)
    results_path = Path(results_dir) / results_file

    file_name = Path(file_path).name
    axes = [f"Linear Acceleration {v} (m/s^2)" for v in ["x", "y", "z"]]
    # -----------------------------
    # Skip if already processed
    # -----------------------------

    if results_path.exists():
        existing = pd.read_csv(results_path)
        if file_name in existing["file_name"].values:
            print(f"{file_name} already stored.")
            return

    # -----------------------------
    # COMPUTE METRICS
    # -----------------------------

    row = {"file_name": file_name}

    for ax in axes:

        raw = df_raw[ax].values
        filt = df_filtered[ax].values

        # remove mean (optional consistency)
        raw = raw - np.mean(raw)
        filt = filt - np.mean(filt)

        peak_raw = np.max(np.abs(raw))
        peak_filt = np.max(np.abs(filt))

        # variation %
        variation = ((peak_filt - peak_raw) / peak_raw) * 100
        v = ax.split()[2]
        row[f"{v}_Pico_raw"] = peak_raw
        row[f"{v}_Pico_filtro"] = peak_filt
        row[f"{v}_Porcentaje_Variación"] = variation

    new_row = pd.DataFrame([row])

    # -----------------------------
    # APPEND OR CREATE
    # -----------------------------

    if results_path.exists():
        new_row.to_csv(results_path, mode="a", header=False, index=False)
    else:
        new_row.to_csv(results_path, index=False)

    print(f"Stored results: {file_name}")