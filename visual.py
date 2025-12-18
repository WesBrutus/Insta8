"""
Biscayne Bay Water Quality Analysis
Data Visualization Assignment
"""

import pandas as pd  # Manipulation of tabular data
import matplotlib.pyplot as plt  # For visualizations
import numpy as np

print("=" * 80)
print("BISCAYNE BAY WATER QUALITY ANALYSIS")
print("=" * 80)


# LOAD THE DATASET

print("\n[STEP 1] Loading dataset...")

try:
    # Try to load the dataset with the correct filename
    df = pd.read_csv("biscayne_bay_water_quality2__1_.csv")
    print("✓ Dataset loaded successfully!")
except FileNotFoundError:
    # Try alternative filename
    try:
        df = pd.read_csv("biscayneBay_waterquality.csv")
        print("✓ Dataset loaded successfully!")
    except FileNotFoundError:
        print("❌ Error: Dataset file not found.")
        print("Please ensure the file is in the same directory as this script.")
        print("Expected filename: 'biscayne_bay_water_quality2__1_.csv'")
        exit()

print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")


# DISPLAY FIRST ROWS

print("\n" + "=" * 80)
print("FIRST FIVE ROWS:")
print("=" * 80)
print(df.head())

# Display column names to verify structure
print("\n--- Available Columns ---")
print(df.columns.tolist())


# DATA ANALYSIS

print("\n" + "=" * 80)
print("SUMMARY STATISTICS:")
print("=" * 80)
print(df.describe())

# Check data types
print("\n--- Data Types ---")
print(df.dtypes)

# Check for missing values
print("\n--- Missing Values ---")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("✓ No missing values found!")


# DATA FILTERING

print("\n" + "=" * 80)
print("DATA FILTERING EXAMPLES:")
print("=" * 80)

# Example filtering: water temperature above 25°C
if "Temperature (c)" in df.columns:
    warm_water = df[df["Temperature (c)"] > 25]
    print(f"\nRows where Temperature > 25°C: {len(warm_water)} samples")
    print(warm_water.head())

    # Additional statistics for warm water
    if len(warm_water) > 0:
        print(f"\nAverage temperature in warm samples: {warm_water['Temperature (c)'].mean():.2f}°C")
else:
    print("⚠ Warning: 'Temperature (c)' column not found in dataset")


# VISUALIZATIONS

print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS:")
print("=" * 80)

# Set the style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')


# VISUALIZATION 1: LINE PLOT - Temperature Over Time

print("\n✓ Creating Visualization 1: Line Plot (Temperature Over Time)")

if "Temperature (c)" in df.columns:
    plt.figure(figsize=(12, 6))

    # Plot the temperature line
    plt.plot(df.index, df["Temperature (c)"],
             marker='o', linewidth=2, markersize=4,
             color='#E63946', alpha=0.7, label='Temperature')

    # Add mean line as reference
    mean_temp = df["Temperature (c)"].mean()
    plt.axhline(y=mean_temp, color='#457B9D', linestyle='--',
                linewidth=2, label=f'Mean: {mean_temp:.2f}°C')

    # Add title and labels
    plt.title("Water Temperature Over Sampling Points",
              fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Sample Index", fontsize=13, fontweight='bold')
    plt.ylabel("Temperature (°C)", fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')

    # Add annotation for max temperature
    max_idx = df["Temperature (c)"].idxmax()
    max_val = df["Temperature (c)"].max()
    plt.annotate(f'Max: {max_val:.2f}°C',
                 xy=(max_idx, max_val),
                 xytext=(max_idx + len(df) * 0.1, max_val + 0.5),
                 arrowprops=dict(arrowstyle='->', color='red', lw=2),
                 fontsize=10, fontweight='bold', color='red')

    plt.tight_layout()
    plt.savefig("line_temperature_plot.png", dpi=300, bbox_inches='tight')
    print("  → Saved as 'line_temperature_plot.png'")
    plt.show()
else:
    print("   Skipped: Temperature column not found")


# VISUALIZATION 2: SCATTER PLOT - Salinity vs Temperature

print("\n✓ Creating Visualization 2: Scatter Plot (Salinity vs Temperature)")

if "Salinity (ppt)" in df.columns and "Temperature (c)" in df.columns:
    plt.figure(figsize=(12, 6))

    # Create scatter plot with color gradient
    scatter = plt.scatter(df["Salinity (ppt)"], df["Temperature (c)"],
                          s=80, alpha=0.6, c=df["Temperature (c)"],
                          cmap='RdYlBu_r', edgecolors='black', linewidth=0.5)

    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Temperature (°C)', fontsize=11, fontweight='bold')

    # Add trendline
    if len(df) > 1:
        z = np.polyfit(df["Salinity (ppt)"], df["Temperature (c)"], 1)
        p = np.poly1d(z)
        x_trend = np.linspace(df["Salinity (ppt)"].min(),
                              df["Salinity (ppt)"].max(), 100)
        plt.plot(x_trend, p(x_trend), "r--", linewidth=2.5,
                 alpha=0.8, label=f'Trend: y={z[0]:.3f}x+{z[1]:.2f}')

    # Add title and labels
    plt.title("Relationship Between Salinity and Temperature",
              fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Salinity (ppt)", fontsize=13, fontweight='bold')
    plt.ylabel("Temperature (°C)", fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig("scatter_salinity_temp.png", dpi=300, bbox_inches='tight')
    print("  → Saved as 'scatter_salinity_temp.png'")
    plt.show()
else:
    print("  ⚠ Skipped: Required columns not found")


# VISUALIZATION 3: BAR CHART - Average Temperature per Water Depth

print("\n✓ Creating Visualization 3: Bar Chart (Avg Temperature by Depth)")

if "Total Water Column (m)" in df.columns and "Temperature (c)" in df.columns:
    # Group by depth and calculate mean temperature
    # Round depth values to avoid too many groups
    df['Depth_Rounded'] = df["Total Water Column (m)"].round(1)
    depth_groups = df.groupby("Depth_Rounded")["Temperature (c)"].mean().sort_index()

    # Only plot if we have reasonable number of groups
    if len(depth_groups) > 0 and len(depth_groups) <= 50:
        plt.figure(figsize=(14, 6))

        # Create color gradient
        colors = plt.cm.viridis(np.linspace(0, 1, len(depth_groups)))

        # Create bar chart
        bars = plt.bar(range(len(depth_groups)), depth_groups.values,
                       color=colors, alpha=0.8, edgecolor='black', linewidth=1)

        # Add value labels on top of bars
        for i, (bar, value) in enumerate(zip(bars, depth_groups.values)):
            plt.text(bar.get_x() + bar.get_width() / 2., value,
                     f'{value:.2f}°C',
                     ha='center', va='bottom', fontsize=8, fontweight='bold')

        # Set x-axis labels
        plt.xticks(range(len(depth_groups)),
                   [f'{d:.1f}m' for d in depth_groups.index],
                   rotation=45, ha='right', fontsize=9)

        # Add title and labels
        plt.title("Average Temperature by Water Depth Level",
                  fontsize=16, fontweight='bold', pad=15)
        plt.xlabel("Total Water Column (m)", fontsize=13, fontweight='bold')
        plt.ylabel("Average Temperature (°C)", fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y', linestyle='--')

        plt.tight_layout()
        plt.savefig("bar_temp_depth.png", dpi=300, bbox_inches='tight')
        print("  → Saved as 'bar_temp_depth.png'")
        plt.show()
    else:
        # Alternative visualization if too many depth values
        print("  ℹ Creating alternative histogram due to continuous depth values...")

        plt.figure(figsize=(12, 6))

        # Create bins for depth ranges
        n_bins = 15
        plt.hist(df["Total Water Column (m)"], bins=n_bins,
                 weights=df["Temperature (c)"],
                 color='#2A9D8F', alpha=0.7, edgecolor='black', linewidth=1.2)

        plt.title("Temperature Distribution Across Water Depths",
                  fontsize=16, fontweight='bold', pad=15)
        plt.xlabel("Total Water Column (m)", fontsize=13, fontweight='bold')
        plt.ylabel("Temperature Sum (°C)", fontsize=13, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y', linestyle='--')

        plt.tight_layout()
        plt.savefig("bar_temp_depth.png", dpi=300, bbox_inches='tight')
        print("  → Saved as 'bar_temp_depth.png'")
        plt.show()

    # Clean up temporary column
    df.drop('Depth_Rounded', axis=1, inplace=True)
else:
    print("  ⚠ Skipped: Required columns not found")

# ============================================================================
# BONUS VISUALIZATION: Histogram - pH Distribution
# ============================================================================
print("\n✓ Creating BONUS Visualization: Histogram (pH Distribution)")

if "ph" in df.columns:
    plt.figure(figsize=(12, 6))

    # Create histogram
    n, bins, patches = plt.hist(df["ph"], bins=20,
                                color='#457B9D', alpha=0.7,
                                edgecolor='black', linewidth=1.2)

    # Add mean and median lines
    mean_ph = df["ph"].mean()
    median_ph = df["ph"].median()

    plt.axvline(x=mean_ph, color='red', linestyle='--',
                linewidth=2.5, label=f'Mean: {mean_ph:.2f}')
    plt.axvline(x=median_ph, color='blue', linestyle='--',
                linewidth=2.5, label=f'Median: {median_ph:.2f}')

    # Add optimal range shading (7.5-8.5 for marine environments)
    plt.axvspan(7.5, 8.5, alpha=0.15, color='green',
                label='Optimal Range (7.5-8.5)')

    plt.title("pH Distribution in Biscayne Bay",
              fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("pH Value", fontsize=13, fontweight='bold')
    plt.ylabel("Frequency", fontsize=13, fontweight='bold')
    plt.legend(loc='best', fontsize=11)
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')

    plt.tight_layout()
    plt.savefig("histogram_ph_distribution.png", dpi=300, bbox_inches='tight')
    print("  → Saved as 'histogram_ph_distribution.png'")
    plt.show()
else:
    print("  ⚠ Skipped: pH column not found")


# SUMMARY REPORT

print("\n" + "=" * 80)
print("SUMMARY REPORT")
print("=" * 80)

print("\n DATASET INFORMATION:")
print(f"  • Total samples: {len(df)}")
print(f"  • Number of parameters: {len(df.columns)}")

print("\n VISUALIZATIONS CREATED:")
print("  1. ✓ Line Plot - Temperature Over Time")
print("  2. ✓ Scatter Plot - Salinity vs Temperature")
print("  3. ✓ Bar Chart - Average Temperature by Depth")
print("  4. ✓ BONUS: Histogram - pH Distribution")

print("\n OUTPUT FILES:")
print("  • line_temperature_plot.png")
print("  • scatter_salinity_temp.png")
print("  • bar_temp_depth.png")
print("  • histogram_ph_distribution.png")

print("\n KEY FINDINGS:")
if "Temperature (c)" in df.columns:
    print(f"  • Temperature range: {df['Temperature (c)'].min():.2f}°C to {df['Temperature (c)'].max():.2f}°C")
    print(f"  • Average temperature: {df['Temperature (c)'].mean():.2f}°C")

if "Salinity (ppt)" in df.columns:
    print(f"  • Salinity range: {df['Salinity (ppt)'].min():.2f} to {df['Salinity (ppt)'].max():.2f} ppt")
    print(f"  • Average salinity: {df['Salinity (ppt)'].mean():.2f} ppt")

if "ph" in df.columns:
    print(f"  • pH range: {df['ph'].min():.2f} to {df['ph'].max():.2f}")
    print(f"  • Average pH: {df['ph'].mean():.2f}")

if "Temperature (c)" in df.columns and "Salinity (ppt)" in df.columns:
    correlation = df["Temperature (c)"].corr(df["Salinity (ppt)"])
    print(f"  • Temperature-Salinity correlation: {correlation:.3f}")

print("\n Analysis complete! All visualizations saved successfully.")
print("=" * 80)