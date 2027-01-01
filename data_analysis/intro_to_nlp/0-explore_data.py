#!/usr/bin/env python3
"""Introduction to NLP
"""

import matplotlib.pyplot as plt
import seaborn as sns


def explore_data(df):
    """def explore_data(df):"""
    lengths = df['message'].str.len()
    counts = df["label"].value_counts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    sns.barplot(
        x=counts.index,
        y=counts.values,
        width=0.8,
        ax=ax1,
    )
    ax1.set_title("Ham vs Spam Counts")
    ax1.set_xlabel("label")
    ax1.set_ylabel("count")

    sns.histplot(x=lengths, bins=50, ax=ax2)
    ax2.set_title("Histogram of Raw Message Lengths")
    ax2.set_xlabel("length")
    ax2.set_ylabel("count")

    fig.tight_layout()
    plt.show()
    return None
