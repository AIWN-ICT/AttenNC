"""CSV helpers for aggregating evaluation metrics, packet counts, and plots."""

import csv
import os

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator
import numpy as np

from config import ENABLE_RELAY_CODING_SELECTION

plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.family'] = 'Arial'


def std_dev(data):
    """Return the standard deviation of a numeric sequence."""
    return np.std(data)


def ensure_folder_exists(folder_path):
    """Create the output folder when it does not already exist."""
    os.makedirs(folder_path, exist_ok=True)


def write_counts_to_csv(source_send_count_list, file_path, file_name):
    """Write per-test source transmission counts to a CSV file."""
    ensure_folder_exists(file_path)
    csv_file_path = os.path.join(file_path, file_name)
    with open(csv_file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows([[count] for count in source_send_count_list])


def calculate_decode_probability(source_send_count_list):
    """Return decode-success probability for each send-count threshold from 1 to 60."""
    decode_probability = []
    for i in range(1, 61):
        decode_success_count = sum(1 for j in source_send_count_list if j <= i)
        decode_probability.append(decode_success_count / len(source_send_count_list))
    return decode_probability


def write_results_to_csv(name, decode_probabilities, avg_overhead, std_dev_count, avg_s_f, data_folder):
    """Write aggregated decode probability and summary metrics to CSV."""
    filename = os.path.join(data_folder, f'{name}.csv')
    ensure_folder_exists(data_folder)
    overhead_row_index = 1
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['sent packet', 'Probability', 'avg_overhead', 'std_dev', 'avg_s_f'])
        for index, prob in enumerate(decode_probabilities, start=1):
            if index == overhead_row_index:
                writer.writerow([index, prob, avg_overhead, std_dev_count, avg_s_f])
            else:
                writer.writerow([index, prob, ''])


def save_delay_cdf_plot(
    delay_samples_s,
    output_dir,
    output_name='all_packets_recovery_delay_cdf.png',
    csv_name='all_packets_recovery_delay_cdf.csv',
):
    """Save delay CDF plot and its underlying (delay_ms, cdf) data to CSV."""
    ensure_folder_exists(output_dir)

    delays_s = np.asarray(delay_samples_s, dtype=float)
    if delays_s.size == 0:
        print('No decode-delay samples were collected; skip CDF plot generation.')
        return

    delays_ms = np.sort(delays_s * 1000.0)

    # Build CDF on uniformly spaced delay coordinates (equal x-axis intervals).
    # Keep 100 horizontal points (or fewer if samples are fewer).
    cdf_point_count = min(100, delays_ms.size)
    x_min_data = float(delays_ms.min())
    x_max_data = float(delays_ms.max())
    cdf_delays_ms = np.linspace(x_min_data, x_max_data, cdf_point_count)
    # Empirical CDF: P(Delay <= x)
    cdf = np.searchsorted(delays_ms, cdf_delays_ms, side='right') / delays_ms.size

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)

    font_format = {'family': 'Arial', 'size': 15}
    plt.xlabel('All-Packets Recovery Delay (ms)', **font_format)
    plt.ylabel('Cumulative Probability', **font_format)

    ax.grid(alpha=0.3)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))

    curve_label = (
        'AttenNC(w/ node selection)'
        if ENABLE_RELAY_CODING_SELECTION
        else 'AttenNC(w/o node selection)'
    )
    ax.step(
        cdf_delays_ms,
        cdf,
        where='post',
        linewidth=1.5,
        color='#1F77B4',
        marker='o',
        markersize=4,
        markerfacecolor='none',
        markeredgecolor='#1F77B4',
        label=curve_label,
    )

    # Auto-crop axis ranges based on actual data.
    x_min = float(cdf_delays_ms.min())
    x_max = float(cdf_delays_ms.max())
    x_span = max(x_max - x_min, 1e-9)
    x_pad = x_span * 0.03
    ax.set_xlim(x_min - x_pad, x_max + x_pad)

    y_min = float(cdf.min())
    y_max = float(cdf.max())
    y_span = max(y_max - y_min, 1e-9)
    y_pad = y_span * 0.05
    ax.set_ylim(max(0.0, y_min - y_pad), min(1.0, y_max + y_pad))

    plt.legend(loc='lower right', fontsize=14)
    plt.tight_layout()

    output_path = os.path.join(output_dir, output_name)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    csv_path = os.path.join(output_dir, csv_name)
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['delay_ms', 'cdf'])
        writer.writerows(zip(cdf_delays_ms.tolist(), cdf.tolist()))
