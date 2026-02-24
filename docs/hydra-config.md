# Hydra no Projeto MLOps

## Visão Geral

Este projeto foi refatorado para usar **Hydra** para gerenciamento de configuração, mantendo compatibilidade com **DVC** para versionamento de dados e pipeline.

## Benefícios do Hydra

- **Configuração hierárquica**: Configs aninhadas e modulares
- **Overrides via CLI**: `python train.py param=value`
- **Composição dinâmica**: Múltiplos arquivos de config
- **Validação automática**: Tipos e valores defaults

## Estrutura de Configuração

```
configs/
└── hydra_config.yaml    # Configuração principal
```

### Configuração Principal (`hydra_config.yaml`)

```yaml
model_type: random_forest

random_forest:
  n_estimators: 100
  max_depth: 10

xgboost:
  n_estimators: 100
  max_depth: 6
  learning_rate: 0.1

data:
  test_size: 0.2
  random_state: 42

paths:
  data_path: data/processed/iris_processed.csv
  model_output: models/model.pkl

mlflow:
  experiment_name: DSA MLOps
  model_name: DSAClassifier
```

## Uso Básico

### Executar com configuração padrão

```bash
python src/train_hydra.py
```

### Overrides via linha de comando

```bash
# Mudar tipo de modelo
python src/train_hydra.py model_type=xgboost

# Mudar parâmetros do modelo
python src/train_hydra.py random_forest.n_estimators=200 random_forest.max_depth=15

# Mudar parâmetros dos dados
python src/train_hydra.py data.test_size=0.3

# Combinar múltiplos overrides
python src/train_hydra.py \
  model_type=xgboost \
  xgboost.n_estimators=150 \
  xgboost.learning_rate=0.05 \
  data.test_size=0.25
```

## Integração com DVC

### Compatibilidade

O script suporta dois modos:

1. **Modo Experimental (Hydra CLI)**: Overrides via linha de comando têm prioridade
2. **Modo DVC Pipeline**: `params.yaml` tem prioridade (via `dvc exp run --set-param`)

### Pipeline DVC

O `dvc.yaml` usa o script Hydra:

```yaml
stages:
  train:
    cmd: python src/train_hydra.py
    deps:
      - src/train_hydra.py
      - configs/hydra_config.yaml
      - data/processed/iris_processed.csv
    params:
      - model_type
      - random_forest.n_estimators
      - random_forest.max_depth
      - xgboost.n_estimators
      - xgboost.learning_rate
      - data.test_size
    outs:
      - models/model.pkl
```

### Rodar Experimentos DVC

```bash
# DVC lê params.yaml e passa para Hydra
dvc exp run --set-param model_type=xgboost \
            --set-param xgboost.n_estimators=150

# Comparar experimentos
dvc exp show
```

## Comparação: argparse vs Hydra

### argparse (antigo)

```bash
# Sintaxe verbosa
python src/train.py --model_type xgboost --n_estimators 150 --learning_rate 0.05
```

```python
# Código boilerplate
parser = argparse.ArgumentParser()
parser.add_argument("--model_type", type=str, default="random_forest")
parser.add_argument("--n_estimators", type=int, default=100)
args = parser.parse_args()
```

### Hydra (novo)

```bash
# Sintaxe concisa
python src/train_hydra.py model_type=xgboost xgboost.n_estimators=150 xgboost.learning_rate=0.05
```

```python
# Config automática via decorator
@hydra.main(version_base=None, config_path="configs", config_name="hydra_config")
def main(cfg: DictConfig):
    print(cfg.model_type)
    print(cfg.xgboost.n_estimators)
```

## Multi-Run com Hydra

```bash
# Grid search
python src/train_hydra.py --multirun \
  model_type=random_forest,xgboost \
  xgboost.learning_rate=0.01,0.05,0.1 \
  random_forest.n_estimators=50,100,200

# Sweep de parâmetros
python src/train_hydra.py --multirun \
  'xgboost.learning_rate=range(0.01,0.1,0.01)'
```

## Configs Multi-Nível

Hydra suporta composição de configs:

```
configs/
├── hydra_config.yaml
├── model/
│   ├── random_forest.yaml
│   └── xgboost.yaml
└── data/
    ├── small.yaml
    └── large.yaml
```

```bash
# Usar config específica
python src/train_hydra.py +model=xgboost +data=large
```

## Acessando Configuração

```python
from omegaconf import OmegaConf

@hydra.main(...)
def main(cfg: DictConfig):
    # Acessar valores
    print(cfg.model_type)
    
    # Converter para dict
    config_dict = OmegaConf.to_container(cfg)
    
    # Salvar como YAML
    OmegaConf.save(cfg, "config_salva.yaml")
    
    # Imprimir formatado
    print(OmegaConf.to_yaml(cfg))
```

## Output Directory

Hydra cria automaticamente diretórios de output:

```
outputs/
└── 2026-02-24/
    └── 00-12-26/
        ├── .hydra/
        │   ├── config.yaml
        │   ├── hydra.yaml
        │   └── overrides.yaml
        ├── artifacts/
        └── logs/
```

### Customizar Output

```bash
# Especificar diretório
python src/train_hydra.py hydra.run.dir=runs/${now:%Y-%m-%d}/${now:%H-%M-%S}

# Disable auto output
python src/train_hydra.py hydra.output_subdir=null
```

## Troubleshooting

### Config não encontrada

```
Primary config directory not found.
```

**Solução:** Verifique se `configs/hydra_config.yaml` existe e o caminho está correto.

### Override não funciona

```bash
# Errado
python src/train_hydra.py --model_type xgboost

# Certo (sem -- para overrides)
python src/train_hydra.py model_type=xgboost
```

### Merge com params.yaml

Se os valores do `params.yaml` não estão sendo aplicados, verifique se o script está no modo correto:

```python
# Modo experimental (Hydra CLI priority)
cfg = merge_configs(cfg, dvc_cfg, use_yaml_priority=False)

# Modo DVC (params.yaml priority)
cfg = merge_configs(cfg, dvc_cfg, use_yaml_priority=True)
```

## Migração de argparse

| argparse | Hydra |
|----------|-------|
| `--param value` | `param=value` |
| `parser.add_argument()` | `hydra_config.yaml` |
| `args.param` | `cfg.param` |
| Manual parsing | Automático via decorator |

## Referências

- [Hydra Documentation](https://hydra.cc/)
- [OmegaConf Documentation](https://omegaconf.readthedocs.io/)
- [DVC Experiments](https://dvc.org/doc/command-reference/exp)
