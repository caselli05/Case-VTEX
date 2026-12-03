# VTEX Tech Case: WeniEval-Benchmark 2.0.0

Case técnico para o Estágio em Ciência de Dados (VTEX CX Platform, time de AI Models).

| Etapa | Entregável |
|---|---|
| 1. Análise exploratória | [`notebooks/01_eda_weni_eval.ipynb`](notebooks/01_eda_weni_eval.ipynb) |
| 2. Agente de IA | [`notebooks/02_ai_agent.ipynb`](notebooks/02_ai_agent.ipynb) + demo web em [`app/`](app/) |
| Relatório | este README + [`reports/report.md`](reports/report.md) |

## Estrutura

```
notebooks/
  01_eda_weni_eval.ipynb   # Etapa 1: análise exploratória do benchmark
  02_ai_agent.ipynb        # Etapa 2: agente de IA + diário de aprendizado
src/
  config.py                # caminhos, seeds, versão fixada do dataset
  data/                    # carregamento e cache do dataset
  eda/                     # helpers de gráficos e estatísticas de texto
  agent/                   # o agente: LLM, tools, backend mock, RAG, loop
app/
  server.py                # demo web do agente (FastAPI)
  static/                  # página do chat
reports/
  report.md                # relatório final
  figures/                 # figuras exportadas
data/                      # cache do dataset e dos resultados de LLM (não versionado)
```

## Como executar

1. Python 3.11+.
2. Criar o ambiente e instalar as dependências:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   python -m ipykernel install --user --name case-vtex --display-name "Python (Case-VTEX)"
   ```
   Selecione o kernel **Python (Case-VTEX)** ao abrir os notebooks.
3. Copiar `.env.example` para `.env` e preencher a chave do provedor de LLM escolhido em `LLM_PROVIDER`
   (padrão: `groq` → `GROQ_API_KEY`; também aceita `gemini` → `GEMINI_API_KEY` e `anthropic` → `ANTHROPIC_API_KEY`,
   este último exige `LLM_ALLOW_PAID=true`). A chave só é necessária para o notebook 02 e para o app.
4. Rodar os notebooks em ordem, de cima a baixo:
   ```bash
   jupyter notebook notebooks/
   ```
5. (Opcional) Subir a demo web do agente, a partir da raiz do projeto:
   ```bash
   uvicorn app.server:app
   ```
   e abrir <http://localhost:8000>.

O dataset ([`Weni/WeniEval-Benchmark-2.0.0`](https://huggingface.co/datasets/Weni/WeniEval-Benchmark-2.0.0), commit fixado em `src/config.py`) é baixado automaticamente na primeira execução e salvo em `data/weni_eval_2.0.0.parquet`. Não é necessário token: o dataset é público.

As respostas de LLM usadas no notebook 02 ficam em cache em `data/*.parquet`. Como `data/` não é versionado, a primeira execução num clone limpo chama a API do provedor configurado e, por isso, demora mais.

## Deploy da demo (Hugging Face Spaces)

A demo roda num Space com SDK **Gradio** (plano grátis, CPU basic). O Space só executa `space_app.py`, que sobe o servidor FastAPI de `app/server.py` na porta 7860, com a mesma página de `app/static/`. Os arquivos próprios do Space ficam em `deploy/hf_space/` (card, `requirements.txt` e ponto de entrada).

1. Criar um Space com SDK **Gradio** (template em branco) em <https://huggingface.co/new-space>.
2. Em *Settings → Variables and secrets*, criar o secret `GROQ_API_KEY` (ou a chave do provedor definido em `LLM_PROVIDER`).
3. Enviar os arquivos (requer `hf auth login` com um token de escrita):
   ```bash
   hf upload <usuario>/<space> . . --repo-type space --include "app/**" "src/**" --exclude "**/__pycache__/**"
   hf upload <usuario>/<space> deploy/hf_space . --repo-type space
   ```

Na primeira inicialização, o Space baixa o modelo Sentence-BERT (~1 GB) e o dataset, o que leva alguns minutos.

Alternativa com Docker (outros provedores ou teste local): `docker build -t case-agent .` e `docker run -p 7860:7860 --env-file .env case-agent`.

## Conclusões sobre o dataset

_TODO: resumo das principais conclusões da EDA (ver `reports/report.md`)._
