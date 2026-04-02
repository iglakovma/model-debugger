.PHONY: install-dev lint test demo smoke

install-dev:
	python3 -m pip install --upgrade pip
	python3 -m pip install -e .[dev]

lint:
	ruff check .

test:
	pytest -q

demo:
	python3 examples/generate_synthetic_data.py --rows 4000 --seed 42 --output examples/sample_predictions.csv

smoke:
	python3 -m model_debugger \
		--input examples/sample_predictions.csv \
		--target y_true \
		--pred y_pred \
		--proba y_proba \
		--segments gender,region,device,age_group \
		--fairness-groups gender,region \
		--output artifacts
