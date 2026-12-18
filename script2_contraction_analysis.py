"""
Contraction identification and analysis after SAM2 segmentation.

Quantifies contractions from SAM2 segmentation contours by measuring the
frame-to-frame change in the segmented area.

Authors
-------
Irene Mei    - adapted the original script for all conditions and postprocessing
               (normalisation, scaling, graphical presentation).
Robin Thomm  - suggested the quantification of contour changes and contributed
               to the original script.

Part of X 2026.  Contact: irene.mei@dbb.su.se

Inputs : SAM2 segmentation results (.npz with a 'contours' array).
Outputs: contraction traces, peak counts, and summary plots / table.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from shapely.geometry import Polygon


class movement_analysis:
    """Load one segmented video (.npz) and quantify its contractions."""

    def __init__(self, path, filename):
        self.path = path
        self.filename = filename
        self.path_figure = path

        # analysis parameters (same values as before, just gathered here)
        self.skip_first = 1            # frames to skip at the start
        self.threshold = 3             # peak height = threshold * median(signal) + offset
        self.offset_threshold = 100
        self.peak_distance = 10        # minimum frames between two peaks

        self.read_data()

    def read_data(self):
        data = np.load(os.path.join(self.path, self.filename), allow_pickle=True)
        self.contours = data["contours"]

    def analysis(self):
        # one polygon per frame; buffer(0) repairs self-intersecting contours
        self.lines = []
        for contour in self.contours:
            coords = [(c[0][0], c[0][1]) for c in contour]
            self.lines.append(Polygon(coords).buffer(0))
        self.lines = self.lines[1:]                     # drop first frame
        Nimg = len(self.lines)

        # signal = area that changed between consecutive frames
        self.signal = []
        for i in range(1 + self.skip_first, Nimg):
            A1 = self.lines[i - 1].area
            A2 = self.lines[i].area
            Aunit = self.lines[i - 1].intersection(self.lines[i]).area
            self.signal.append((A1 - Aunit) + (A2 - Aunit))

        self.count_peaks()
        return self.Npeaks, self.signal, self.lines

    def count_peaks(self):
        self.background = np.median(self.signal)
        threshold_line = self.threshold * self.background + self.offset_threshold
        peaks, _ = find_peaks(self.signal, height=threshold_line,
                              distance=self.peak_distance)
        self.peak_indices = peaks
        self.Npeaks = len(peaks)
        return self.Npeaks

    def simple_plot(self, plot_height=6, save_it=False):
        threshold_line = self.threshold * self.background + self.offset_threshold
        plt.figure(figsize=(1.62 * plot_height, plot_height), dpi=90)
        plt.plot(self.signal)
        plt.axhline(threshold_line, color="red", linestyle="--", linewidth=2,
                    label=f"threshold ({threshold_line:.1f})")
        plt.xlabel("frame number")
        plt.ylabel("area difference between frames")
        plt.ylim(0, 100)
        plt.title(f"{self.Npeaks} contractions\n{self.filename}")
        plt.tight_layout()
        if save_it:
            outname = os.path.join(self.path_figure, self.filename[:-4] + ".png")
            plt.savefig(outname)
            print("saved:", outname)
        plt.show()


# ---------------------------------------------------------------------------
# helpers (work on a list of movement_analysis objects)
# ---------------------------------------------------------------------------
def scale_signals(measurements):
    """Scale every signal to 0-100 using the global max across the whole list."""
    global_max = max(max(m.signal) for m in measurements)
    for m in measurements:
        m.signal_scaled = [(x / global_max) * 100 for x in m.signal]
    return global_max


def filter_condition(measurements, condition):
    return [m for m in measurements if m.condition == condition]


def plot_all_signals(measurements, condition_name=None, plot_height=6, save_path=None):
    plt.figure(figsize=(1.62 * plot_height, plot_height), dpi=100)
    for m in measurements:
        plt.plot(m.signal_scaled, color="black", linewidth=0.5, alpha=0.5)
    plt.xlabel("frame number")
    plt.ylabel("scaled contraction signal (0-100)")
    label = condition_name or "Contraction"
    plt.title(f"{label} traces (n={len(measurements)} videos)")
    plt.ylim(0, 100)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_experiments(measurements, condition_name, colors, save_path=None):
    """Overlay traces for one condition, coloured by experiment."""
    plt.figure(figsize=(10, 6))
    for m in measurements:
        plt.plot(m.signal_scaled, color=colors.get(m.experiment, "black"), alpha=0.5)
    plt.xlabel("frame number")
    plt.ylabel("scaled contraction signal (0-100)")
    plt.title(f"{condition_name} contractions (coloured by experiment)")
    plt.ylim(0, 100)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()


# ---------------------------------------------------------------------------
# loading / saving
# ---------------------------------------------------------------------------
def load_experiment(base_path, conditions, experiment_name, exclude_ids=None):
    """
    Load and analyse every .npz under base_path/<folder> for each condition.

    conditions  : dict {condition_label: subfolder_name}
    exclude_ids : set of substrings; any file containing one is skipped
    """
    exclude_ids = exclude_ids or set()
    measurements = []

    for condition, folder_name in conditions.items():
        path = os.path.join(base_path, folder_name)
        for folder in os.listdir(path):
            folder_path = os.path.join(path, folder)
            if not os.path.isdir(folder_path):
                continue
            files = [f for f in os.listdir(folder_path)
                     if f.endswith(".npz") and not f.startswith(".")
                     and os.path.isfile(os.path.join(folder_path, f))]
            for file in files:
                if any(bad in file for bad in exclude_ids):
                    print(f"[skipped] {file} (excluded id)")
                    continue
                m = movement_analysis(folder_path + "/", file)
                m.condition = condition
                m.experiment = experiment_name
                measurements.append(m)

    print(f"{len(measurements)} videos loaded")
    for i, m in enumerate(measurements):
        print(f"analysing video {i} ({m.condition})")
        m.analysis()
    print("analysis complete")
    return measurements


def save_measurements(measurements, out_path):
    with open(out_path, "wb") as f:
        pickle.dump(measurements, f)
    print("saved:", out_path)


def load_measurements(paths):
    """Load and concatenate measurements pickled from several experiments."""
    out = []
    for p in paths:
        with open(p, "rb") as f:
            out.extend(pickle.load(f))
    return out


def export_scaled_signals(measurements, out_xlsx):
    """One row per video, one column per frame of the scaled signal."""
    import pandas as pd
    rows = []
    for m in measurements:
        row = {"condition": m.condition, "experiment": m.experiment, "filename": m.filename}
        for i, value in enumerate(m.signal_scaled):
            row[f"frame_{i}"] = value
        rows.append(row)
    pd.DataFrame(rows).to_excel(out_xlsx, index=False)
    print("saved:", out_xlsx)


# ---------------------------------------------------------------------------
# example usage (edit paths per experiment)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    base_path = "/path_where_files_are/"
    conditions = {
        "CTRL": "sam2_exp1_videos_ctrl",
        "TDP":  "sam2_exp1_videos_tdp43",
        "FUS":  "sam2_exp1_videos_fus",
    }

    # run one experiment
    measurements = load_experiment(base_path, conditions, experiment_name="Experiment 1")
    scale_signals(measurements)
    save_measurements(measurements, os.path.join(base_path, "experiment1_processed.pkl"))

    # per-condition traces
    for cond in ("CTRL", "TDP", "FUS"):
        plot_all_signals(filter_condition(measurements, cond), condition_name=cond,
            save_path=os.path.join(base_path, f"traces_{cond}.pdf"))

    # --- to combine all experiments afterwards ---
    # all_m = load_measurements([
    #     "/Volumes/Elements/Experiment 1/experiment1_processed.pkl",
    #     "/Volumes/Elements/Experiment 2/experiment2_processed.pkl",
    #     "/Volumes/Elements/Experiment 3/experiment3_processed.pkl",
    # ])
    # scale_signals(all_m)
    # export_scaled_signals(all_m, "/Volumes/Elements/all_experiments_scaled_signals.xlsx")
    # exp_colors = {"Experiment 1": "#ffba49", "Experiment 2": "#20a39e", "Experiment 3": "#ef5b5b"}
    # for cond in ("CTRL", "TDP", "FUS"):
    #     plot_experiments(filter_condition(all_m, cond), cond, exp_colors,
    #               save_path=f"./all_experiments_{cond}.pdf")
