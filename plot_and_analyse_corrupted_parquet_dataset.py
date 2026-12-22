import pandas as pd
import matplotlib.pyplot as plt

# Read the parquet file
df = pd.read_parquet("bio_drop.parquet")

print("############################################################")
print("\nPrinting the entire dataset below : \n")
print(df)
print("############################################################")

# Find the treasure
# Filter rows where signal is not zero
Signal_df = df[df['signal'] != 0]

# Print how many signals found
print(f'\nFound {len(Signal_df)} signals!\n')

# Print the rows with non-zero signal
print(Signal_df)

# Create the plot
plt.figure(figsize=(12, 8))
plt.scatter(Signal_df['coordinates_x'], Signal_df['coordinates_y'], s=1, c='gold')
plt.title('Final Delivery coordinates')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.gca().set_aspect('equal', adjustable='box')

# Flip the y-axis to correct the orientation
plt.gca().invert_yaxis()

# Save the final image
plt.savefig('Delivery_map.png')

print("The final treasure map has been saved as Delivery_map.png! This should reveal the flag.")
