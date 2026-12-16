
import numpy as np
import pandas as pd

# Generate 500 sample readings
np.random.seed(42)

voltage = np.random.uniform(10, 12.6, 500)
current = np.random.uniform(0.5, 5, 500)
motor_load = np.random.uniform(1, 10, 500)
robot_speed = np.random.uniform(0.5, 5, 500)
temperature = np.random.uniform(20, 45, 500)
elapsed_time = np.random.uniform(0, 60, 500)

# Calculate simulated remaining battery life
remaining_time = (
    50
    + (voltage - 11) * 15
    - current * 3
    - motor_load * 1.2
    - robot_speed * 1.5
    - (temperature - 25) * 0.3
    - elapsed_time * 0.4
)

# Add small random variation
remaining_time += np.random.normal(0, 2, 500)

# Keep values positive
remaining_time = np.clip(remaining_time, 1, 120)

# Create dataset
data = pd.DataFrame({
    "Voltage": voltage,
    "Current": current,
    "Motor_Load": motor_load,
    "Robot_Speed": robot_speed,
    "Temperature": temperature,
    "Elapsed_Time": elapsed_time,
    "Remaining_Battery_Life": remaining_time
})

# Save dataset as CSV
data.to_csv("battery_data.csv", index=False)

print("Dataset created successfully!")
print("Total readings:", len(data))
print(data.head())
