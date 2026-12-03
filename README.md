# VTEX Tech Case: WeniEval-Benchmark 2.0.0

Case técnico para o Estágio em Ciência de Dados (VTEX CX Platform, time de AI Models).

| Etapa | Entregável |
|---|---|
| 1. Análise exploratória | [`notebooks/01_eda_weni_eval.ipynb`](notebooks/01_eda_weni_eval.ipynb) |
| 2. Agente de IA | [`notebooks/02_ai_agent.ipynb`](notebooks/02_ai_agent.ipynb) + demo web em [`app/`](app/) |
| Demo online | <http://caselli-vtex-sac.duckdns.org/> |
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

## Deploy da demo (AWS EC2)

A demo roda num container Docker (`Dockerfile` + `requirements-app.txt`) que só leva `app/` e `src/`. O modelo Sentence-BERT e o dataset são baixados no build. O script `deploy/ec2/setup.sh` instala o Docker, cria 2 GB de swap, faz o build e sobe o container na porta 80.

1. No console da AWS, criar uma instância **Amazon Linux 2023**, tipo **t3.small** (2 GB de RAM; a t3.micro, com 1 GB, não comporta o modelo), disco de **20 GiB** e um *security group* liberando **SSH (22)** para o seu IP e **HTTP (80)** para qualquer origem.
2. Na raiz do projeto (PowerShell), empacotar só o que o container precisa e gerar um `app.env` apenas com o provedor e a chave (via `python-dotenv`, porque o `--env-file` do Docker não remove comentários nem espaços do fim da linha):
   ```powershell
   git archive -o case-agent.tar.gz HEAD Dockerfile .dockerignore requirements-app.txt app src deploy/ec2
   .venv\Scripts\python -c "from dotenv import dotenv_values; v=dotenv_values('.env'); open('app.env','w',newline='\n').write(''.join(f'{k}={v[k]}\n' for k in ('LLM_PROVIDER','LLM_MODEL','GROQ_API_KEY') if v.get(k)))"
   ```
3. Enviar e rodar o setup (o build leva alguns minutos):
   ```powershell
   scp -i <chave.pem> case-agent.tar.gz app.env ec2-user@<ip-publico>:~
   ssh -i <chave.pem> ec2-user@<ip-publico> "mkdir -p case-agent && tar -xzf case-agent.tar.gz -C case-agent && bash case-agent/deploy/ec2/setup.sh"
   ```
4. Abrir `http://<ip-publico>`. Depois, apagar `case-agent.tar.gz` e `app.env` locais (ambos estão no `.gitignore`).

Para atualizar, repita os passos 2 e 3. Para testar localmente: `docker build -t case-agent .` e `docker run -p 7860:7860 --env-file .env case-agent`.

## Conclusões sobre o dataset

O WeniEval parece ser um benchmark sintético para avaliar agentes de atendimento com base de conhecimento (RAG), com cada cenário (`id`) traduzido em pt-br, en-us e es-es.

O dataset não é tão confiável para e-commerce, no sentido de que poucas perguntas de `classification` são sobre o tema (só 7,6% são de comércio/SAC). Mas ele é confiável como base de `text_generation` para e-commerce e de `refusal_input`, seja por comportamento tóxico ou não. Não se trata de descartá-lo, mas de tratar estes problemas antes de avaliar:

- **Vazamento de rótulo:** `data_category`, `data_category_QA` e `chosen_class_id` são redundantes, `chunk_score` só repete a categoria e os campos vazios entregam as linhas tóxicas.
- **Rótulos errados:** 17 em `classification` e 11 recusas que o `content` responde (mais 6 duvidosas).
- **Viés de posição:** responder sempre `A1` acerta 17%, contra 10,2% do acaso; a sobreposição de palavras chega a 72,7% e o SBERT a 87,9%, sem treino.
- **Tradução:** traduções ruins, chunks em espanhol que estão em inglês e 3 ids que não existem nos 3 idiomas.

Detalhes, a avaliação do agente e as limitações estão em [`reports/report.md`](reports/report.md).
