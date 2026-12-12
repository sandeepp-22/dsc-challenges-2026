
import pandas as pd

# Enter your actual university USN
STUDENT_USN = "01FE25BAR047"


# =====================================
# TASK 1: MEMORY OPTIMIZATION
# =====================================

def optimize_memory(df):

    # Create a copy of the original DataFrame
    df_optimized = df.copy()

    # Calculate original memory usage
    original_memory = df_optimized.memory_usage(deep=True).sum()

    # Convert float64 columns to float32
    df_optimized["temperature"] = df_optimized["temperature"].astype("float32")
    df_optimized["voltage"] = df_optimized["voltage"].astype("float32")

    # Convert error_code from int64 to int16
    df_optimized["error_code"] = df_optimized["error_code"].astype("int16")

    # Convert string columns to category
    df_optimized["status"] = df_optimized["status"].astype("category")
    df_optimized["operating_mode"] = df_optimized["operating_mode"].astype("category")

    # Calculate optimized memory usage
    optimized_memory = df_optimized.memory_usage(deep=True).sum()

    # Calculate percentage memory reduction
    percentage_reduction = (
        (original_memory - optimized_memory) / original_memory
    ) * 100

    # Return optimized DataFrame and percentage reduction
    return df_optimized, percentage_reduction




# =====================================
# TASK 2: CLEANING & GROUPBY IMPUTATION
# =====================================

def clean_and_impute(df):

    # Create a copy of the original DataFrame
    df_cleaned = df.copy()

    # 1. Convert timestamp to datetime
    df_cleaned["timestamp"] = pd.to_datetime(
        df_cleaned["timestamp"], format="mixed"
    )

    # 2. Normalize status to uppercase
    df_cleaned["status"] = (
        df_cleaned["status"].str.strip().str.upper()
    )

    # 3. Remove duplicate rows
    df_cleaned = df_cleaned.drop_duplicates()

    # 4. Fill missing temperature using device-wise forward-fill
    df_cleaned["temperature"] = (
        df_cleaned.groupby("device_id")["temperature"].transform("ffill")
    )

    # Fill remaining temperature NaNs using overall median
    overall_median = df_cleaned["temperature"].median()

    df_cleaned["temperature"] = (
        df_cleaned["temperature"].fillna(overall_median)
    )

    # 5. Fill missing voltage using device-wise median
    df_cleaned["voltage"] = (
        df_cleaned.groupby("device_id")["voltage"].transform(
            lambda x: x.fillna(x.median())
        )
    )

    # Return cleaned DataFrame
    return df_cleaned



# =====================================
# TASK 3: DEVICE SUMMARY PIVOT TABLE
# =====================================

def build_device_pivot(df):

    # Create pivot table
    pivot = pd.pivot_table(
        df,
        index="operating_mode",
        columns="status",
        values="temperature",
        aggfunc="mean",
        fill_value=0.0
    )

    # Round average temperatures to 2 decimal places
    pivot = pivot.round(2)

    # Return pivot table
    return pivot
