import pandas as pd

# Dictionaries come in pairs (key: value)
# Creating a dictionary with personal information
personal_info = {
    "name": ["greg", "alice", "rebeca", "john", "mary"],
    "age": [24, 25, 26, 27, 28],
    "height_cm": [102, 105, 106, 107, 108],
    "weight_kg": [85, 65, 70, 90, 60]
}

print(personal_info, type(personal_info))

# Creating DataFrame from dictionary
df = pd.DataFrame(personal_info)
print("\n--- Full DataFrame ---")
print(df)

# Printing the names of the columns
print("\n--- Column Names ---")
print(df.columns)

# Printing the shape (rows, columns)
print("\n--- Shape (rows, columns) ---")
print(df.shape)

# Accessing one specific column
print("\n--- Name Column ---")
print(df["name"])

print("\n--- Age Column ---")
print(df["age"])

# Accessing multiple columns
print("\n--- Height and Weight Columns ---")
print(df[["height_cm", "weight_kg"]])

# Statistical operations on age column
print("\n--- Age Statistics ---")
print(f"Minimum age: {df['age'].min()}")
print(f"Maximum age: {df['age'].max()}")
print(f"Mean age: {df['age'].mean()}")
print(f"Median age: {df['age'].median()}")
print(f"Standard deviation: {df['age'].std()}")

# Descriptive statistics for all numeric columns
print("\n--- Descriptive Statistics ---")
print(df.describe())

# Filtering data with condition
print("\n--- People older than 25 ---")
condition = df["age"] > 25
print(df[condition])

# Add two more columns: height in inches and weight in lbs
print("\n--- Adding Height in Inches ---")
df["height_in"] = df["height_cm"] * 0.393701
print(df)

print("\n--- Adding Weight in Pounds ---")
df["weight_lbs"] = df["weight_kg"] * 2.20462
print(df)

# Display final DataFrame with all columns
print("\n--- Final DataFrame with All Columns ---")
print(df)