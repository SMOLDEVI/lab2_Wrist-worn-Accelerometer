"""
Lab 7: UCI ADL Recognition with Wrist-worn Accelerometer Data Set
- Parses raw 6-bit accelerometer files (32 Hz, [-1.5g, +1.5g])
- Separates gravity (low-pass) and linear acceleration (band-pass)
- Reconstructs 3D motion trajectories via drift-corrected double integration
- Estimates wrist/object orientation (roll, pitch, yaw) from gravity & motion
- Visualizes trajectories of multiple action classes (PNG plots)
- Exports trajectory dataset for the OpenGL 3D animation viewer
"""
import glob
import math
import os
import numpy as np
from scipy.signal import butter, filtfilt, detrend
from scipy.integrate import cumulative_trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection


FS = 32.0          # Sampling rate (Hz) per MANUAL.TXT
DT = 1.0 / FS
G_MS2 = 9.80665

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "HMP_Dataset")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
DATA_OUT_PATH = os.path.join(BASE_DIR, "trajectories_opengl.txt")


def decode_accelerometer_file(filepath):
    """
    Decode raw 6-bit integer triplets [0..63] -> acceleration in g and m/s^2.
    Formula from MANUAL.TXT:
      real_val_g = -1.5 + (coded_val / 63.0) * 3.0
    """
    raw = np.loadtxt(filepath, dtype=np.float64)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    acc_g = -1.5 + (raw / 63.0) * 3.0
    acc_ms2 = acc_g * G_MS2
    return raw, acc_g, acc_ms2


def reconstruct_trajectory(acc_g, fs=FS):
    """
    Reconstruct 3D trajectory (x, y, z) and orientation (pitch, yaw, roll)
    from 3-axis wrist accelerometer data.

    Returns dict with:
      t, acc_g, gravity_g, acc_lin_ms2, vel_ms, pos_m, pos_norm,
      pitch_rad, roll_rad, yaw_rad
    """
    n = len(acc_g)
    t = np.arange(n, dtype=np.float64) / fs
    nyq = 0.5 * fs

    # Adaptive filter order if recording is very short
    padlen_needed = 15
    if n > padlen_needed * 2:
        # Low-pass filter to estimate slowly varying gravity vector (wrist tilt)
        b_lp, a_lp = butter(2, 0.35 / nyq, btype="low")
        gravity_g = filtfilt(b_lp, a_lp, acc_g, axis=0)

        # Linear acceleration = total - gravity, then gentle band-pass to suppress
        # sensor quantization noise (6-bit) and low-frequency integration drift
        acc_lin_g = acc_g - gravity_g
        b_bp, a_bp = butter(2, [0.35 / nyq, 5.5 / nyq], btype="band")
        acc_lin_g_filt = filtfilt(b_bp, a_bp, acc_lin_g, axis=0)
    else:
        gravity_g = np.mean(acc_g, axis=0, keepdims=True) * np.ones_like(acc_g)
        acc_lin_g_filt = acc_g - gravity_g

    acc_lin_ms2 = acc_lin_g_filt * G_MS2

    # First integration -> velocity (with linear detrend to remove integration drift)
    vel_raw = cumulative_trapezoid(acc_lin_ms2, t, axis=0, initial=0.0)
    vel = detrend(vel_raw, axis=0, type="linear")
    if n > padlen_needed * 2:
        b_hp, a_hp = butter(2, 0.25 / nyq, btype="high")
        vel = filtfilt(b_hp, a_hp, vel, axis=0)

    # Second integration -> 3D position (with drift removal)
    pos_raw = cumulative_trapezoid(vel, t, axis=0, initial=0.0)
    pos = detrend(pos_raw, axis=0, type="linear")
    if n > padlen_needed * 2:
        b_hp2, a_hp2 = butter(2, 0.20 / nyq, btype="high")
        pos = filtfilt(b_hp2, a_hp2, pos, axis=0)

    # Smooth position slightly for clean OpenGL visual motion
    if n > padlen_needed * 2:
        b_sm, a_sm = butter(2, 4.5 / nyq, btype="low")
        pos = filtfilt(b_sm, a_sm, pos, axis=0)

    # Map accelerometer wrist axes to OpenGL Y-up scene axes:
    #   OpenGL X = wrist X (forward/side stroke)
    #   OpenGL Y = wrist Z (vertical up/down)
    #   OpenGL Z = wrist Y (depth)
    pos_gl = np.column_stack([pos[:, 0], pos[:, 2], pos[:, 1]])
    pos_gl = pos_gl - np.mean(pos_gl, axis=0)

    # Normalize scale for comfortable 3D viewing in OpenGL (radius ~ 2.2 units)
    max_extent = np.max(np.linalg.norm(pos_gl, axis=1))
    scale = 2.2 / max_extent if max_extent > 1e-6 else 1.0
    pos_norm = pos_gl * scale

    # Estimate smooth orientation angles (in radians) from gravity vector + velocity
    g_norm = gravity_g / (np.linalg.norm(gravity_g, axis=1, keepdims=True) + 1e-8)
    # Pitch & roll from wrist gravity vector
    pitch = np.arcsin(np.clip(-g_norm[:, 0], -1.0, 1.0)) * 0.65
    roll = np.arctan2(g_norm[:, 1], g_norm[:, 2]) * 0.45
    # Gentle yaw following horizontal velocity direction
    vel_gl = np.gradient(pos_norm, DT, axis=0)
    yaw_raw = np.arctan2(-vel_gl[:, 2], vel_gl[:, 0])
    # Unwrap and heavily low-pass yaw so the comb doesn't spin wildly at reversals
    yaw_unwrapped = np.unwrap(yaw_raw)
    if n > padlen_needed * 2:
        b_y, a_y = butter(2, 0.6 / nyq, btype="low")
        yaw = filtfilt(b_y, a_y, yaw_unwrapped) * 0.35
    else:
        yaw = np.zeros(n)

    return {
        "t": t,
        "acc_g": acc_g,
        "gravity_g": gravity_g,
        "acc_lin_ms2": acc_lin_ms2,
        "vel_ms": vel,
        "pos_m": pos_gl,
        "pos_norm": pos_norm,
        "pitch_rad": pitch,
        "roll_rad": roll,
        "yaw_rad": yaw,
        "scale": scale,
    }


def list_all_classes():
    """Return dict: class_name -> sorted list of txt files (excluding *_MODEL)."""
    classes = {}
    for entry in sorted(os.listdir(DATASET_DIR)):
        full = os.path.join(DATASET_DIR, entry)
        if os.path.isdir(full) and not entry.endswith("_MODEL"):
            files = sorted(glob.glob(os.path.join(full, "*.txt")))
            if files:
                classes[entry] = files
    return classes


def pick_representative_file(files, min_samples=160, max_samples=520):
    """Pick a clean medium-length recording for visualization."""
    candidates = []
    for f in files:
        arr = np.loadtxt(f)
        n = len(arr) if arr.ndim == 2 else 1
        score = abs(n - 300)
        if min_samples <= n <= max_samples:
            score -= 1000
        candidates.append((score, n, f))
    candidates.sort(key=lambda x: x[0])
    return candidates[0][2]


def plot_colored_3d_line(ax, pts, cmap="turbo", lw=2.2):
    """Plot 3D trajectory colored by time progression (start=blue -> end=red)."""
    segments = np.stack([pts[:-1], pts[1:]], axis=1)
    colors = np.linspace(0.0, 1.0, len(segments))
    lc = Line3DCollection(segments, cmap=cmap, linewidth=lw, alpha=0.92)
    lc.set_array(colors)
    ax.add_collection3d(lc)

    # Start and end markers
    ax.scatter(pts[0, 0], pts[0, 1], pts[0, 2], c="#00C853", s=55, depthshade=False, label="Старт")
    ax.scatter(pts[-1, 0], pts[-1, 1], pts[-1, 2], c="#D50000", s=55, marker="X", depthshade=False, label="Финиш")

    # Equal aspect box
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    half = max(0.01, 0.55 * np.max(maxs - mins))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    return lc


def plot_dataset_overview(classes):
    names = list(classes.keys())
    counts = [len(classes[k]) for k in names]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    colors = ["#D84315" if n == "Comb_hair" else "#1E88E5" for n in names]
    bars = ax.barh(names, counts, color=colors, edgecolor="#263238", linewidth=0.6)
    ax.invert_yaxis()
    ax.set_xlabel("Количество записей (файлов)", fontsize=11)
    ax.set_title("UCI ADL Wrist-worn Accelerometer Dataset — распределение по 14 классам", fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    for bar, c in zip(bars, counts):
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2, str(c),
                va="center", fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "01_dataset_overview.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[Plot] Saved: {out}")


def plot_multi_class_trajectories(selected_records):
    fig = plt.figure(figsize=(15, 9.5), dpi=150)
    fig.suptitle("3D-траектории действий различных классов (UCI ADL Dataset, 32 Гц)", fontsize=14, fontweight="bold")

    for idx, (cls_name, fpath, rec) in enumerate(selected_records[:6], start=1):
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        pts = rec["pos_m"] * 100.0  # centimeters
        lc = plot_colored_3d_line(ax, pts, cmap="turbo", lw=2.0)
        dur = rec["t"][-1]
        ax.set_title(f"{cls_name}\n({os.path.basename(fpath)[:31]}..., {dur:.1f} с)", fontsize=10, fontweight="bold")
        ax.set_xlabel("X (см)", fontsize=8.5)
        ax.set_ylabel("Y (см)", fontsize=8.5)
        ax.set_zlabel("Z (см)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.view_init(elev=24, azim=-55)
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Нормированное время (0 = старт, 1 = финиш)", fontsize=10)

    fig.subplots_adjust(left=0.04, right=0.90, top=0.90, bottom=0.05, wspace=0.18, hspace=0.25)
    out = os.path.join(PLOTS_DIR, "02_trajectories_6classes.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[Plot] Saved: {out}")


def plot_comb_hair_detailed(fpath, rec):
    t = rec["t"]
    fig = plt.figure(figsize=(14, 9), dpi=150)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0])
    fig.suptitle(f"Детальный анализ класса Comb_hair ({os.path.basename(fpath)})", fontsize=13.5, fontweight="bold")

    # 1. Raw acceleration in g
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, rec["acc_g"][:, 0], label="Ax", lw=1.2)
    ax1.plot(t, rec["acc_g"][:, 1], label="Ay", lw=1.2)
    ax1.plot(t, rec["acc_g"][:, 2], label="Az", lw=1.2)
    ax1.set_title("1. Декодированное ускорение акселерометра (g)", fontsize=10.5)
    ax1.set_ylabel("Ускорение (g)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper right", ncol=3, fontsize=8.5)

    # 2. Linear acceleration after gravity removal
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax2.plot(t, rec["acc_lin_ms2"][:, 0], label="a_lin X", lw=1.1)
    ax2.plot(t, rec["acc_lin_ms2"][:, 1], label="a_lin Y", lw=1.1)
    ax2.plot(t, rec["acc_lin_ms2"][:, 2], label="a_lin Z", lw=1.1)
    ax2.set_title("2. Линейное ускорение без гравитации (м/с², 0.35–5.5 Гц)", fontsize=10.5)
    ax2.set_ylabel("м/с²")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper right", ncol=3, fontsize=8.5)

    # 3. Reconstructed velocity
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax3.plot(t, rec["vel_ms"][:, 0], label="Vx", lw=1.1)
    ax3.plot(t, rec["vel_ms"][:, 1], label="Vy", lw=1.1)
    ax3.plot(t, rec["vel_ms"][:, 2], label="Vz", lw=1.1)
    ax3.set_title("3. Восстановленная скорость (м/с, с компенсацией дрейфа)", fontsize=10.5)
    ax3.set_xlabel("Время (с)")
    ax3.set_ylabel("м/с")
    ax3.grid(True, alpha=0.35)
    ax3.legend(loc="upper right", ncol=3, fontsize=8.5)

    # 4. 3D trajectory on the right spanning all 3 rows
    ax3d = fig.add_subplot(gs[:, 1], projection="3d")
    pts = rec["pos_m"] * 100.0
    lc = plot_colored_3d_line(ax3d, pts, cmap="turbo", lw=2.6)
    ax3d.set_title("4. Реконструированная 3D-траектория расчёсывания", fontsize=11, fontweight="bold")
    ax3d.set_xlabel("X (см)")
    ax3d.set_ylabel("Y (см)")
    ax3d.set_zlabel("Z (см)")
    ax3d.view_init(elev=22, azim=-48)
    ax3d.legend(loc="upper left", fontsize=9)
    fig.colorbar(lc, ax=ax3d, shrink=0.65, pad=0.1, label="Время (норм.)")

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "03_comb_hair_detailed.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[Plot] Saved: {out}")


def plot_comb_hair_volunteers(comb_files):
    fig = plt.figure(figsize=(13, 8.5), dpi=150)
    fig.suptitle("Сравнение 3D-траекторий класса Comb_hair у разных записей", fontsize=13.5, fontweight="bold")

    # Pick 4 distinct files from different volunteers if available
    chosen = []
    seen_vol = set()
    for f in comb_files:
        vol = os.path.splitext(os.path.basename(f))[0].split("-")[-1]
        if vol not in seen_vol:
            chosen.append((vol, f))
            seen_vol.add(vol)
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        for f in comb_files:
            if all(f != c[1] for c in chosen):
                vol = os.path.splitext(os.path.basename(f))[0].split("-")[-1]
                chosen.append((vol, f))
            if len(chosen) == 4:
                break

    for idx, (vol, fpath) in enumerate(chosen, start=1):
        _, acc_g, _ = decode_accelerometer_file(fpath)
        rec = reconstruct_trajectory(acc_g)
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        pts = rec["pos_m"] * 100.0
        plot_colored_3d_line(ax, pts, cmap="turbo", lw=2.2)
        ax.set_title(f"Доброволец {vol} — {rec['t'][-1]:.1f} с ({len(acc_g)} отсчётов)", fontsize=10.5)
        ax.set_xlabel("X (см)")
        ax.set_ylabel("Y (см)")
        ax.set_zlabel("Z (см)")
        ax.view_init(elev=25, azim=-50)
        if idx == 1:
            ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "04_comb_hair_comparison.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"[Plot] Saved: {out}")


def export_for_opengl(records):
    """
    Export multiple trajectories to a clean plain-text format easy to parse in C++ OpenGL:
      TRACK_COUNT <K>
      TRACK <class_name> <filename> <N> <FS>
      t x y z pitch yaw roll ax ay az
      ...
    """
    with open(DATA_OUT_PATH, "w", encoding="utf-8") as f:
        f.write(f"TRACK_COUNT {len(records)}\n")
        for cls_name, fpath, rec in records:
            n = len(rec["t"])
            fname = os.path.basename(fpath)
            f.write(f"TRACK {cls_name} {fname} {n} {FS:.2f}\n")
            for i in range(n):
                p = rec["pos_norm"][i]
                a = rec["acc_g"][i]
                f.write(
                    f"{rec['t'][i]:.5f} "
                    f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{rec['pitch_rad'][i]:.6f} {rec['yaw_rad'][i]:.6f} {rec['roll_rad'][i]:.6f} "
                    f"{a[0]:.5f} {a[1]:.5f} {a[2]:.5f}\n"
                )
    print(f"[Export] Saved OpenGL trajectories ({len(records)} tracks): {DATA_OUT_PATH}")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    classes = list_all_classes()
    print(f"Found {len(classes)} action classes in {DATASET_DIR}:")
    for k, v in classes.items():
        print(f"  - {k:16s}: {len(v):3d} files")

    plot_dataset_overview(classes)

    # Primary class (Comb_hair) + 5 other diverse classes for comparison
    target_classes = [
        "Comb_hair",
        "Brush_teeth",
        "Drink_glass",
        "Pour_water",
        "Walk",
        "Climb_stairs",
    ]
    selected_records = []
    for cls_name in target_classes:
        if cls_name not in classes:
            continue
        fpath = pick_representative_file(classes[cls_name])
        _, acc_g, _ = decode_accelerometer_file(fpath)
        rec = reconstruct_trajectory(acc_g)
        selected_records.append((cls_name, fpath, rec))
        print(
            f"[Reconstruct] {cls_name:14s} | {os.path.basename(fpath)} | "
            f"{len(acc_g)} samples ({rec['t'][-1]:.2f} s) | "
            f"max |a|={np.max(np.linalg.norm(acc_g, axis=1)):.2f} g"
        )

    plot_multi_class_trajectories(selected_records)
    plot_comb_hair_detailed(selected_records[0][1], selected_records[0][2])
    plot_comb_hair_volunteers(classes["Comb_hair"])
    export_for_opengl(selected_records)


if __name__ == "__main__":
    main()
