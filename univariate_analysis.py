"""
Univariate analysis script

Generates histograms, boxplots, and density (KDE) plots for numeric features in
the `telecom_customer_churn.csv` dataset. Saves plots and a summary statistics CSV.

Usage:
python univariate_analysis.py --csv "telecom_customer_churn.csv" --out-dir "univariate/visualizations" --top-n 20

Options:
--csv        Path to the CSV file (default: looks for telecom_customer_churn.csv in cwd/Bivariate)
--out-dir    Directory to save plots and summary (default: univariate/visualizations)
--cols       Comma-separated list of columns to analyze (optional)
--top-n      If set, analyze top-N numeric columns by variance (useful when many columns)
--bins       Number of histogram bins (default: 30)
--no-kde     Disable KDE plots
--no-show    Do not display plots interactively
"""

import os
import argparse
from typing import Optional, List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def _parse_args():
    p = argparse.ArgumentParser(description='Univariate analysis for telecom_customer_churn.csv')
    p.add_argument('--csv', type=str, default=None, help='Path to CSV file to analyze')
    p.add_argument('--out-dir', type=str, default='univariate/visualizations', help='Directory to save plots and summary')
    p.add_argument('--cols', type=str, default=None, help='Comma-separated list of columns to analyze')
    p.add_argument('--top-n', type=int, default=None, help='If provided, select top N numeric columns by variance')
    p.add_argument('--bins', type=int, default=30, help='Number of bins for histograms')
    p.add_argument('--no-kde', action='store_true', help='Disable KDE (density) plots')
    p.add_argument('--no-show', action='store_true', help='Do not show plots interactively')
    return p.parse_args()


def find_csv_path(provided: Optional[str]) -> str:
    # If provided, use that path (validate exists)
    candidates = []
    if provided:
        candidates.append(provided)
    # common locations
    cwd = os.getcwd()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        os.path.join(cwd, 'telecom_customer_churn.csv'),
        os.path.join(script_dir, 'telecom_customer_churn.csv'),
        os.path.join(script_dir, '..', 'telecom_customer_churn.csv'),
        os.path.join(script_dir, '..', 'Bivariate', 'telecom_customer_churn.csv'),
        os.path.join(cwd, 'Bivariate', 'telecom_customer_churn.csv'),
    ])
    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    raise FileNotFoundError('Could not find telecom_customer_churn.csv. Provide --csv <path>')


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f'Loaded {csv_path} with shape {df.shape}')
    return df


def select_numeric_columns(df: pd.DataFrame, cols: Optional[List[str]] = None, top_n: Optional[int] = None) -> List[str]:
    numeric = df.select_dtypes(include=[np.number])
    if cols:
        selected = [c for c in cols if c in numeric.columns]
        if not selected:
            raise ValueError('None of the requested columns are numeric or present in the DataFrame')
        return selected
    if top_n:
        variances = numeric.var().sort_values(ascending=False)
        top = variances.head(top_n).index.tolist()
        return top
    return numeric.columns.tolist()


def summarize(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    summary = df[cols].describe().T
    # Add skewness and kurtosis
    summary['skew'] = df[cols].skew()
    summary['kurtosis'] = df[cols].kurtosis()
    return summary


def plot_univariate(df: pd.DataFrame, cols: List[str], out_dir: str, bins: int = 30, kde: bool = True, show: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    plots = []
    sns.set(style='whitegrid')

    for col in cols:
        data = df[col].dropna()
        if data.empty:
            print(f"Skipping {col}: no non-null values")
            continue

        # Histogram + KDE
        plt.figure(figsize=(8, 5))
        sns.histplot(data, bins=bins, kde=kde, stat='density', color='C0')
        plt.title(f'Histogram & Density: {col}')
        plt.xlabel(col)
        plt.ylabel('Density')
        plt.tight_layout()
        hist_path = os.path.join(out_dir, f'{col}__hist_kde.png')
        plt.savefig(hist_path, dpi=150)
        plt.close()
        plots.append(hist_path)

        # Boxplot
        plt.figure(figsize=(6, 3))
        sns.boxplot(x=data, color='C1')
        plt.title(f'Boxplot: {col}')
        plt.tight_layout()
        box_path = os.path.join(out_dir, f'{col}__box.png')
        plt.savefig(box_path, dpi=150)
        plt.close()
        plots.append(box_path)

        # Density only (if desired and not already saved)
        if kde:
            plt.figure(figsize=(8, 4))
            sns.kdeplot(data, fill=True, color='C2')
            plt.title(f'Density (KDE): {col}')
            plt.tight_layout()
            kde_path = os.path.join(out_dir, f'{col}__kde.png')
            plt.savefig(kde_path, dpi=150)
            plt.close()
            plots.append(kde_path)

        print(f"Saved plots for: {col}")

    return plots


def main():
    args = _parse_args()
    csv_path = find_csv_path(args.csv)
    df = load_data(csv_path)

    requested_cols = None
    if args.cols:
        requested_cols = [c.strip() for c in args.cols.split(',') if c.strip()]

    cols = select_numeric_columns(df, cols=requested_cols, top_n=args.top_n)
    print(f'Selected numeric columns ({len(cols)}): {cols}')

    summary_df = summarize(df, cols)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, 'summary_statistics.csv')
    summary_df.to_csv(summary_path)
    print(f'Saved summary statistics to: {summary_path}')

    plots = plot_univariate(df, cols, out_dir, bins=args.bins, kde=(not args.no_kde), show=(not args.no_show))
    print('\nGenerated plots:')
    for p in plots:
        print(' -', p)

    if not args.no_show:
        print('\nDisplay suppressed by default in automated runs; use --no-show to disable saving only')


if __name__ == '__main__':
    main()
