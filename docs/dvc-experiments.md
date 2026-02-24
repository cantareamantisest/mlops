# DVC Experiments - Guia de Uso

Este guia demonstra como usar `dvc exp` para gerenciar experimentos de Machine Learning.

## Visão Geral

DVC Experiments permite:
- Rodar experimentos com diferentes parâmetros
- Comparar resultados de forma estruturada
- Aplicar o melhor experimento ao workspace
- Rastrear métricas e parâmetros automaticamente

---

## 1. Rodar Experimento com Parâmetros Diferentes

### Sintaxe Básica

```bash
dvc exp run --set-param <param>=<valor>
```

### Exemplos

#### Random Forest com 50 árvores

```bash
dvc exp run --set-param model_type=random_forest \
            --set-param random_forest.n_estimators=50
```

**Resultado:** Experimento `gouty-orle`
- Accuracy: 0.9000

#### Random Forest com 200 árvores e profundidade 15

```bash
dvc exp run --set-param model_type=random_forest \
            --set-param random_forest.n_estimators=200 \
            --set-param random_forest.max_depth=15
```

**Resultado:** Experimento `ovoid-paws`
- Accuracy: 0.9000

#### XGBoost com 150 árvores e learning_rate=0.05

```bash
dvc exp run --set-param model_type=xgboost \
            --set-param xgboost.n_estimators=150 \
            --set-param xgboost.learning_rate=0.05
```

**Resultado:** Experimento `adept-kaka` ⭐
- Accuracy: 0.9333 (MELHOR!)

---

## 2. Comparar Experimentos

### Comando Show

```bash
dvc exp show
```

### Saída de Exemplo

| Experiment | Created | accuracy | precision | recall | f1 | model_type | rf_n_estimators | xgb_n_estimators | xgb_learning_rate |
|------------|---------|----------|-----------|--------|----|------------|-----------------|------------------|-------------------|
| workspace | - | 0.93333 | 0.93333 | 0.93333 | 0.93333 | xgboost | 200 | 150 | 0.05 |
| main | Feb 23, 2026 | 0.90000 | 0.90236 | 0.90000 | 0.89975 | xgboost | 100 | 100 | 0.10 |
| └── c1a82f4 [adept-kaka] | Feb 23, 2026 | 0.93333 | 0.93333 | 0.93333 | 0.93333 | xgboost | 200 | 150 | 0.05 |
| └── 83a4f30 [ovoid-paws] | Feb 23, 2026 | 0.90000 | 0.90236 | 0.90000 | 0.89975 | random_forest | 200 | 100 | 0.10 |
| └── 52751d1 [gouty-orle] | Feb 23, 2026 | 0.90000 | 0.90236 | 0.90000 | 0.89975 | random_forest | 50 | 100 | 0.10 |

### Opções Úteis

```bash
# Mostrar apenas N experimentos recentes
dvc exp show -n 5

# Ordenar por métrica específica
dvc exp show --sort-by accuracy --sort-order desc

# Exportar para CSV
dvc exp show --csv experiments.csv

# Exportar para JSON
dvc exp show --json experiments.json

# Mostrar apenas colunas específicas
dvc exp show --only-changed
```

---

## 3. Aplicar Melhor Experimento

### Identificar o Melhor

Olhe a tabela do `dvc exp show` e identifique o experimento com melhor métrica.

No nosso exemplo, `adept-kaka` tem a maior accuracy (0.93333).

### Aplicar Experimento

```bash
dvc exp apply <nome-do-experimento>
```

### Exemplo

```bash
dvc exp apply adept-kaka
```

**Saída:**
```
Changes for experiment 'adept-kaka' have been applied to your workspace.
```

### O que acontece ao aplicar:

1. `params.yaml` é atualizado com os valores do experimento
2. Código fonte é restaurado para o estado do experimento
3. Workspace reflete exatamente o estado do experimento

### Verificar Mudanças

```bash
# Ver params.yaml atualizado
cat params.yaml

# Ver status do git
git status
```

---

## 4. Persistir Experimento

### Criar Branch a partir do Experimento

```bash
# Aplicar o experimento primeiro
dvc exp apply adept-kaka

# Criar branch
git add .
git commit -m "Aplicar experimento adept-kaka (accuracy=0.9333)"
git branch -M experimento-xgboost-otimo
```

### Salvar como Novo Experimento (Push)

```bash
# Push para remote DVC
dvc exp push origin adept-kaka
```

---

## 5. Grid Search com DVC

### Criar Matriz de Parâmetros

```bash
# Criar arquivo params_grid.yaml
cat > params_grid.yaml << EOF
model_type:
  - random_forest
  - xgboost

random_forest.n_estimators: [50, 100, 200]
random_forest.max_depth: [5, 10, 15]

xgboost.n_estimators: [50, 100, 150]
xgboost.learning_rate: [0.01, 0.05, 0.1]
EOF
```

### Rodar Múltiplos Experimentos

```bash
# Usando dvc exp run com múltiplas combinações
for n_est in 50 100 200; do
  for depth in 5 10 15; do
    dvc exp run --set-param random_forest.n_estimators=$n_est \
                --set-param random_forest.max_depth=$depth
  done
done
```

---

## 6. Comandos Úteis

| Comando | Descrição |
|---------|-----------|
| `dvc exp run` | Rodar novo experimento |
| `dvc exp show` | Mostrar todos experimentos |
| `dvc exp apply <exp>` | Aplicar experimento ao workspace |
| `dvc exp diff <exp1> <exp2>` | Comparar dois experimentos |
| `dvc exp gc` | Limpar experimentos antigos |
| `dvc exp push <remote> <exp>` | Push experimento para remote |
| `dvc exp pull <remote> <exp>` | Pull experimento do remote |
| `dvc exp remove <exp>` | Remover experimento |

---

## 7. Workflow Recomendado

```bash
# 1. Rodar experimento baseline
dvc exp run

# 2. Testar variações de parâmetros
dvc exp run --set-param model_type=xgboost
dvc exp run --set-param xgboost.learning_rate=0.05
dvc exp run --set-param xgboost.n_estimators=150

# 3. Comparar resultados
dvc exp show --sort-by accuracy --sort-order desc

# 4. Aplicar melhor experimento
dvc exp apply <melhor-exp>

# 5. Validar resultado
python src/infer_local.py --batch-file samples.json

# 6. Commit se satisfeito
git add .
git commit -m "Melhorar modelo com experimento <nome>"
```

---

## 8. Integração com MLflow

Os experimentos DVC são automaticamente logados no MLflow:

```bash
# Ver experimentos no MLflow
mlflow ui

# Acessar em: http://127.0.0.1:5000
```

Cada `dvc exp run` cria:
- Uma nova run no MLflow
- Versão do modelo no Model Registry
- Artefatos (matriz de confusão, métricas)

---

## Resumo dos Experimentos Criados

| Nome | Tipo | n_estimators | max_depth | learning_rate | Accuracy |
|------|------|--------------|-----------|---------------|----------|
| gouty-orle | RF | 50 | 10 | - | 0.9000 |
| ovoid-paws | RF | 200 | 15 | - | 0.9000 |
| adept-kaka | XGB | 150 | 6 | 0.05 | 0.9333 ⭐ |

**Vencedor:** `adept-kaka` (XGBoost com learning_rate reduzido)
