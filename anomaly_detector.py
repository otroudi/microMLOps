import joblib
import pandas as pd
MODEL_PATH = "models/log_anomaly_model.pkl"
def load_model():
	try:
		return joblib.load(MODEL_PATH)
	except FileNotFoundError:
		raise Exception("Model file missing!")
def preprocess(log_df):
	log_df['error_rate'] = log_df['errors'] / (log_df['requests'] + 1)
	return log_df[['cpu', 'memory', 'error_rate']]
def predict_anomaly(log_df):
	model = load_model()
	X = preprocess(log_df)
	preds = model.predict(X)
	return preds
if __name__== "__main__":
	df = pd.read_csv("data/server_log.csv")
	preds = predict_anomaly(df)
	print(preds)