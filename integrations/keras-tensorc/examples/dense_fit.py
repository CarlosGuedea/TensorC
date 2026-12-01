import os

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"

import keras
import numpy as np

x = np.linspace(-1, 1, 16, dtype="float32").reshape(-1, 1)
y = 2 * x + 0.5
model = keras.Sequential([keras.layers.Dense(1)])
model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")
history = model.fit(x, y, epochs=30, batch_size=16, shuffle=False, verbose=0)
print("loss:", history.history["loss"][0], "->", history.history["loss"][-1])
