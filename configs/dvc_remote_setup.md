# Configuração do Remote DVC para testes

## Remote local (para testes)

```bash
# Criar diretório do remote
mkdir -p /tmp/dvcstore

# Configurar remote local
dvc remote add -d localremote /tmp/dvcstore

# Verificar configuração
dvc remote list
```

## Remote S3 (produção)

```bash
dvc remote add -d s3remote s3://my-bucket/dvcstore
dvc remote modify s3remote region us-east-1
```

## Remote GCS (produção)

```bash
dvc remote add -d gsremote gs://my-bucket/dvcstore
```

## Remote Azure (produção)

```bash
dvc remote add -d azureremore azure://mycontainer/dvcstore
```

## Comandos úteis

```bash
# Enviar dados para o remote
dvc push

# Baixar dados do remote
dvc pull

# Reproduzir pipeline completo
dvc repro

# Status do pipeline
dvc status

# Visualizar DAG do pipeline
dvc dag
```

## Estrutura de arquivos versionados

- `data/raw/*.dvc` - Dados brutos
- `data/processed/*.dvc` - Dados processados
- `models/*.dvc` - Modelos treinados
- `reports/*.dvc` - Relatórios e métricas
