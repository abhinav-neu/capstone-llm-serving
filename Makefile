CPU = docker compose -f docker-compose.yml -f docker-compose.cpu.yml --profile full
GPU = docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile full
BASE = docker compose -f docker-compose.yml

.PHONY: cpu gpu native down logs status benchmark

cpu:
	$(CPU) up --build -d

gpu:
	$(GPU) up --build -d

native:
	$(BASE) --profile full stop inference
	$(BASE) up --build -d

down:
	$(BASE) --profile full down

logs:
	$(BASE) --profile full logs -f

status:
	$(BASE) --profile full ps

benchmark:
	python3 scripts/benchmark.py