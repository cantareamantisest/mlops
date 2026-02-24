# GitHub Actions - ML Pipeline CI

## Visão Geral

Este workflow automatiza o pipeline de Machine Learning no GitHub Actions, garantindo qualidade e detectando regressões de métricas.

## Gatilhos (Triggers)

- **Push**: Branches `main` e `master`
- **Pull Request**: Para branches `main` e `master`

## Etapas do Workflow

### 1. Setup
- Checkout do código
- Setup do Python 3.12
- Cache de dependências pip
- Cache de dados DVC

### 2. Instalação
```bash
pip install -r requirements.txt
```

### 3. Testes
```bash
pytest tests/ -v --tb=short --junitxml=test-results.xml
```

### 4. Pipeline DVC
```bash
dvc repro --force
```

### 5. Verificação de Métricas
```bash
python src/check_metrics.py \
  --current-metrics reports/metrics.json \
  --baseline-metrics reports/baseline_metrics.json \
  --thresholds "accuracy:0.8,precision:0.8,recall:0.8,f1:0.8" \
  --tolerance 0.02
```

### 6. Artifacts
- Modelo treinado (`models/model.pkl`)
- Relatórios (`reports/`, `artifacts/`)
- Resultados dos testes

## Verificação de Regressão

O script `src/check_metrics.py` verifica:

1. **Thresholds Absolutos**: Todas as métricas devem ser >= 0.8
2. **Regressão Relativa**: Queda máxima de 2% em relação à baseline
3. **Baseline**: Atualizada automaticamente apenas na branch main

## Exemplo de Saída

```
============================================================
VERIFICAÇÃO DE REGRESSÃO DE MÉTRICAS
============================================================

[1/4] Carregando métricas atuais de reports/metrics.json...
    Accuracy:  0.9
    Precision: 0.9024
    Recall:    0.9
    F1:        0.8997

[2/4] Verificando thresholds absolutos...
    ✅ accuracy: 0.9000 >= 0.8
    ✅ precision: 0.9024 >= 0.8
    ✅ recall: 0.9000 >= 0.8
    ✅ f1: 0.8997 >= 0.8

[3/4] Carregando baseline de reports/baseline_metrics.json...
    Baseline encontrada

[4/4] Comparando com baseline (tolerância: 2.0%)...
    ✅ ESTÁVEL: accuracy = 0.9000 (variação: +0.00%)
    ✅ ESTÁVEL: precision = 0.9024 (variação: +0.00%)
    ✅ ESTÁVEL: recall = 0.9000 (variação: +0.00%)
    ✅ ESTÁVEL: f1 = 0.8997 (variação: +0.00%)

============================================================
✅ SUCESSO: Todas as verificações passaram
============================================================
```

## Configuração de Secrets

Para usar DVC com remote storage na nuvem, configure as seguintes secrets no repositório:

```
DVC_REMOTE_URL=s3://my-bucket/dvc
AWS_ACCESS_KEY_ID=xxx
AWS_SECRET_ACCESS_KEY=xxx
```

## Workflow Summary

O workflow gera um resumo das métricas na página de Actions do GitHub:

| Métrica | Valor |
|---------|-------|
| Accuracy | 0.9000 |
| Precision | 0.9024 |
| Recall | 0.9000 |
| F1-Score | 0.8997 |

## Troubleshooting

### Pipeline falha na verificação de métricas

1. Verifique se os dados de entrada não mudaram significativamente
2. Ajuste thresholds se necessário
3. Investigue mudanças no código do modelo

### DVC não encontra remote

Configure o remote no workflow:
```yaml
- name: Configure DVC remote
  run: |
    dvc remote add -d storage ${{ secrets.DVC_REMOTE_URL }}
```

### Testes falham

Execute localmente:
```bash
pytest tests/ -v
```
