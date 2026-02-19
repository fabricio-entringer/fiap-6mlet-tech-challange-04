.PHONY: help install train api docker-build docker-up docker-down clean

help:
	@echo "make install       Instala dependencias"
	@echo "make train         Treina o modelo"
	@echo "make api           Inicia API local"
	@echo "make docker-up     Sobe stack completa"
	@echo "make docker-down   Para tudo"

install:
	pip install -r requirements.txt

train:
	@start=$$(date +%s); \
	python src/train.py --symbol PETR4.SA --epochs 100; \
	end=$$(date +%s); \
	echo "\nTempo total de treinamento: $$((end - start)) segundos"

api:
	uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
