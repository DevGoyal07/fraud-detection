.PHONY: all data train explain benchmark clean

all: data train explain benchmark

data:
	python3 -m src.generate_data

train:
	python3 -m src.train

explain:
	python3 -m src.explain

benchmark:
	python3 -m serve.benchmark

test:
	python3 -m tests.test_pipeline

clean:
	rm -f data/transactions.csv artifacts/*.joblib reports/*.png reports/*.json reports/*.csv
	find . -name __pycache__ -type d -exec rm -rf {} +

ieee:
	python3 -m src.load_ieee
