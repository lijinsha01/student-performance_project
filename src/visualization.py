import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def create_plots(df):

    plot_path = "artifacts/plots"

    os.makedirs(plot_path, exist_ok=True)

    # Histogram
    plt.figure(figsize=(8,5))
    plt.hist(df['Attendance_Rate'], bins=10)
    plt.title("Attendance Rate Distribution")
    plt.savefig(f"{plot_path}/histogram.png")
    plt.close()

    # Boxplot
    plt.figure(figsize=(8,5))
    sns.boxplot(
        x='Gender',
        y='Average_Score',
        data=df
    )
    plt.title("Gender vs Average Score")
    plt.savefig(f"{plot_path}/boxplot.png")
    plt.close()

    # Scatter Plot
    plt.figure(figsize=(8,5))
    sns.scatterplot(
        data=df,
        x='Study_Hours_Per_Day',
        y='Average_Score'
    )
    plt.title("Study Hours vs Average Score")
    plt.savefig(f"{plot_path}/scatterplot.png")
    plt.close()

    # Heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(
        df.select_dtypes(include='number').corr(),
        annot=True
    )
    plt.title("Correlation Heatmap")
    plt.savefig(f"{plot_path}/heatmap.png")
    plt.close()

    print("Plots Saved Successfully")