# Serving de Modelo - MLflow

Este diretório contém scripts para servir e consumir o modelo registrado no MLflow.

## Índice

1. [Inferência Local (Recomendado)](#inferência-local-recomendado)
2. [Iniciar Servidor HTTP](#iniciar-servidor-http)
3. [Endpoints da API](#endpoints-da-api)
4. [Exemplos cURL](#exemplos-curl)

---

## Inferência Local (Recomendado)

Para inferência sem necessidade de servidor HTTP, use o script local:

```bash
# Predição única
python src/infer_local.py --model-source local

# Predição com valores personalizados
python src/infer_local.py \
    --sepal-length 5.9 \
    --sepal-width 3.0 \
    --petal-length 5.1 \
    --petal-width 1.8

# Predição em batch
python src/infer_local.py --batch-file samples.json

# Usar modelo do registry
python src/infer_local.py --model-source registry --model-name DSAClassifier
```

---

## Iniciar Servidor HTTP

### Opção 1: Servir modelo do Model Registry

```bash
# Servir versão mais recente
python src/serve.py --model-name DSAClassifier --use-latest

# Servir versão específica
python src/serve.py --model-name DSAClassifier --model-version 3

# Servir em porta personalizada
python src/serve.py --port 8080
```

### Opção 2: Servir modelo local

```bash
# Servir modelo pickle local
mlflow models serve -m models/model.pkl -p 5001 --host 127.0.0.1
```

### Opção 3: Servir run específica do MLflow

```bash
# Listar runs
mlflow runs list --experiment-id 0

# Servir modelo de uma run
mlflow models serve -m runs:/<RUN_ID>/model -p 5001
```

---

## Endpoints da API

| Endpoint | Método | Descrição |
|----------|--------|-----------|
| `/health` | GET | Verifica saúde do servidor |
| `/invocations` | POST | Faz predições |
| `/metrics` | GET | Métricas do servidor (Prometheus) |

---

## Fazer Predições

### Via Script Python

```bash
# Predição única com valores padrão
python src/infer.py

# Predição com valores personalizados
python src/infer.py \
    --sepal-length 5.9 \
    --sepal-width 3.0 \
    --petal-length 5.1 \
    --petal-width 1.8

# Verificar saúde do servidor
python src/infer.py --check-health

# Predição em batch (arquivo JSON)
python src/infer.py --batch-file samples.json
```

### Via cURL

Ver exemplos na seção [Exemplos cURL](#exemplos-curl).

---

## Exemplos cURL

### 1. Health Check

```bash
curl http://127.0.0.1:5001/health
```

**Resposta esperada:**
```json
{
  "status": "healthy"
}
```

---

### 2. Predição Única (Formato DataFrame)

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0],\"data\":[[5.1,3.5,1.4,0.2]]}"
```

**Resposta esperada:**
```json
{
  "predictions": [0]
}
```

---

### 3. Predição Única (Formato Simples)

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d "{\"dataframe_split\":{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"data\":[[5.1,3.5,1.4,0.2]]}}"
```

---

### 4. Predição em Batch

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0,1,2],\"data\":[[5.1,3.5,1.4,0.2],[7.0,3.2,4.7,1.4],[6.3,3.3,6.0,2.5]]}"
```

**Resposta esperada:**
```json
{
  "predictions": [0, 1, 2]
}
```

---

### 5. Predição com Probabilidades

Alguns modelos retornam probabilidades junto com a classe:

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0],\"data\":[[5.1,3.5,1.4,0.2]]}"
```

---

## Arquivo de Exemplo para Batch

Crie um arquivo `samples.json`:

```json
[
  {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
  {"sepal_length": 7.0, "sepal_width": 3.2, "petal_length": 4.7, "petal_width": 1.4},
  {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}
]
```

Execute:

```bash
python src/infer.py --batch-file samples.json
```

---

## Mapeamento de Classes

| Classe | Espécie |
|--------|---------|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

---

## Troubleshooting

### Erro: "Não foi possível conectar ao servidor"

Verifique se o servidor está rodando:

```bash
# Iniciar servidor
python src/serve.py

# Ou verificar processo
netstat -an | findstr 5001
```

### Erro: "Model not found"

Liste modelos registrados:

```bash
mlflow models list
```

### Erro: Timeout

Aumente o timeout no script de inferência ou verifique se o modelo está carregando corretamente.

---

## Workflow Completo

```bash
# 1. Iniciar servidor (terminal 1)
python src/serve.py --model-name DSAClassifier --use-latest

# 2. Fazer predições (terminal 2)
python src/infer.py --sepal-length 5.9 --sepal-width 3.0 --petal-length 5.1 --petal-width 1.8

# 3. Ou usar cURL
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0],\"data\":[[5.9,3.0,5.1,1.8]]}"
```
