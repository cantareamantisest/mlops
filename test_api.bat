@echo off
REM Script de exemplo para testar a API de serving do modelo

echo ============================================================
echo TESTANDO API DE SERVING - MLFLOW
echo ============================================================

REM Configurar host e porta
set HOST=127.0.0.1
set PORT=5001
set BASE_URL=http://%HOST%:%PORT%

echo.
echo [1/4] Verificando saude do servidor...
curl -s %BASE_URL%/health
echo.

echo.
echo [2/4] Predicao unica - Iris Setosa (classe 0)...
curl -X POST %BASE_URL%/invocations ^
  -H "Content-Type: application/json" ^
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0],\"data\":[[5.1,3.5,1.4,0.2]]}"
echo.

echo.
echo [3/4] Predicao unica - Iris Versicolor (classe 1)...
curl -X POST %BASE_URL%/invocations ^
  -H "Content-Type: application/json" ^
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0],\"data\":[[7.0,3.2,4.7,1.4]]}"
echo.

echo.
echo [4/4] Predicao em batch - 3 amostras...
curl -X POST %BASE_URL%/invocations ^
  -H "Content-Type: application/json" ^
  -d "{\"columns\":[\"sepal length (cm)\",\"sepal width (cm)\",\"petal length (cm)\",\"petal width (cm)\"],\"index\":[0,1,2],\"data\":[[5.1,3.5,1.4,0.2],[7.0,3.2,4.7,1.4],[6.3,3.3,6.0,2.5]]}"
echo.

echo.
echo ============================================================
echo TESTE CONCLUIDO
echo ============================================================
