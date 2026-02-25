# MLOps Project

Projeto MLOps completo para classificação utilizando Python, com as melhores práticas de desenvolvimento e operações de Machine Learning.

## 📋 Descrição

Este projeto fornece uma estrutura robusta e escalável para desenvolvimento de modelos de classificação, incluindo:

- **Versionamento de dados** com DVC
- **Experiment tracking** com MLflow
- **Pipeline de treinamento** modular
- **Testes automatizados** com pytest
- **Configurações centralizadas** em YAML

## 🏗️ Estrutura do Projeto

```
mlops_project/
├── configs/              # Arquivos de configuração YAML
├── data/
│   ├── raw/              # Dados brutos (versionados pelo DVC)
│   └── processed/        # Dados processados (versionados pelo DVC)
├── models/               # Modelos treinados
├── notebooks/            # Notebooks para exploração e experimentação
├── src/
│   ├── __init__.py       # Inicialização do pacote
│   ├── train.py          # Script de treinamento do modelo
│   ├── evaluate.py       # Script de avaliação do modelo
│   └── preprocess.py     # Script de pré-processamento de dados
├── tests/                # Testes automatizados
├── .gitignore            # Arquivos ignorados pelo Git
├── pyproject.toml        # Configuração do projeto e dependências
├── requirements.txt      # Dependências Python
└── README.md             # Este arquivo
```

## 🚀 Instalação

### Pré-requisitos

- Python 3.9+
- pip ou poetry

### Passos

1. Clone o repositório:

```bash
git clone https://github.com/cantareamantisest/mlops.git
cd mlops_project
```

2. Crie um ambiente virtual:

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
# ou
pip install -e ".[dev]"
```

4. Configure o DVC (opcional):

```bash
dvc init
dvc remote add -d myremote <remote-url>
```

## 📊 Uso

### Pré-processamento

```bash
python -m src.preprocess --config configs/config.yaml
```

### Treinamento

```bash
python -m src.train --config configs/config.yaml
```

### Avaliação

```bash
python -m src.evaluate --config configs/config.yaml
```

## 🔧 Configuração

Edite os arquivos em `configs/` para ajustar:

- Parâmetros do modelo
- Caminhos dos dados
- Hiperparâmetros
- Configurações do MLflow

Exemplo (`configs/config.yaml`):

```yaml
data:
  raw_path: data/raw/dataset.csv
  processed_path: data/processed/

model:
  type: "random_forest"
  n_estimators: 100
  max_depth: 10

mlflow:
  tracking_uri: "mlruns"
  experiment_name: "classification"
```

## 🧪 Testes

Execute os testes:

```bash
pytest
# ou com coverage
pytest --cov=src
```

## 📈 Experiment Tracking

O MLflow é usado para tracking de experimentos:

```bash
# Iniciar UI do MLflow
mlflow ui

# Acessar em http://localhost:5000
```

## 🤝 Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT.

## 📞 Contato

Karl Anderson - karl.avelino@protonmail.com
