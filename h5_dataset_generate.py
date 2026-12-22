import numpy as np
import h5py

x_data = np.array([0, 1, 2])
y_data = np.array([0, 1, 2])

with h5py.File('Fixed_dataset.h5', 'w') as f:
    f.create_dataset('x_train', data=x_data)
    f.create_dataset('y_train', data=y_data)

print("'Fixed_dataset.h5' created successfully.")
