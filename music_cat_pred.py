import joblib
import numpy as np

model = joblib.load("music_model.pkl")
res = model.predict(np.array([[23,1,0,2.7]]))
print(res)
