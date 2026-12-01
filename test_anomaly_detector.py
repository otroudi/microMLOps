import pytest
import pandas as pd
from anomaly_detector import preprocess

data = {"cpu": [2,4,1], "memory": [2,2,2], "errors": [4,4,8], "requests": [8,9,10]}
df = pd.DataFrame(data)

def test_preprocess():
	box=preprocess(df)
	print(box["error_rate"])
	assert(box["error_rate"].iloc[1]==pytest.approx(0.4))