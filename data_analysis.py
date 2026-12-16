
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Read dataset
data = pd.read_csv("battery_data.csv")

# Display dataset information
print("DATASET INFORMATION")
print(data.info())

# Display statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Calculate average battery life
average = np.mean(data["Remaining_Battery_Life"])

print("\nAverage Remaining Battery Life:", round(average, 2), "minutes")

# Create battery life graph
plt.figure(figsize=(10, 5))

plt.plot(data.index, data["Remaining_Battery_Life"])

plt.title("Robot Battery Life Analysis")
plt.xlabel("Reading Number")
plt.ylabel("Remaining Battery Life (Minutes)")

plt.grid()
plt.show()

print("\nAnalysis Completed Successfully!")
