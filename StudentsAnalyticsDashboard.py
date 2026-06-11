import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 50)
print("STUDENT DATA ANALYTICS DASHBOARD")
print("=" * 50)

# Load Dataset
df = pd.read_csv("student_data.csv")

# Data Cleaning
df.drop_duplicates(inplace=True)

# Feature Engineering
df["Total"] = (
    df["Maths"]
    + df["Physics"]
    + df["Chemistry"]
)

df["Average"] = round(df["Total"] / 3, 2)

# Display Dataset
print("\nStudent Records")
print(df)

# Statistical Summary
print("\nStatistical Summary")
print(df.describe())

# Top Performer
top_student = df.loc[df["Average"].idxmax()]

print("\nTop Performer")
print(top_student)

# Average Attendance
print("\nAverage Attendance:",
      round(df["Attendance"].mean(), 2), "%")

# Correlation Matrix
print("\nCorrelation Matrix")
print(df.corr(numeric_only=True))

# -------------------------
# Visualization 1
# -------------------------

plt.figure(figsize=(8,5))

plt.bar(
    df["Name"],
    df["Average"]
)

plt.title("Student Average Marks")
plt.xlabel("Students")
plt.ylabel("Average Marks")

plt.tight_layout()
plt.savefig("average_marks.png")

# -------------------------
# Visualization 2
# -------------------------

plt.figure(figsize=(8,5))

sns.scatterplot(
    x="Attendance",
    y="Average",
    data=df
)

plt.title("Attendance vs Performance")

plt.tight_layout()
plt.savefig("attendance_vs_performance.png")

# -------------------------
# Visualization 3
# -------------------------

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("correlation_heatmap.png")

print("\nCharts Saved Successfully!")
print("1. average_marks.png")
print("2. attendance_vs_performance.png")
print("3. correlation_heatmap.png")