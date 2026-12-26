.PHONY: install train test serve docker
install:; pip install -r requirements-dev.txt
train:;   python -m fraud.train          # add a path to IEEE-CIS train_transaction.csv to use real data
test:;    python -m pytest -q
serve:;   uvicorn fraud.api:app --reload
docker:;  docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
