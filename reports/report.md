# Relatório: WeniEval-Benchmark 2.0.0

Case técnico para o Estágio em Ciência de Dados (VTEX CX Platform, time de AI Models).

| Etapa | Entregável |
|---|---|
| 1. Análise exploratória | [`notebooks/01_eda_weni_eval.ipynb`](../notebooks/01_eda_weni_eval.ipynb) |
| 2. Agente de IA | [`notebooks/02_ai_agent.ipynb`](../notebooks/02_ai_agent.ipynb) + demo web em [`app/`](../app/) |
| Demo online | <http://caselli-vtex-sac.duckdns.org/> |

## Sumário

1. [Como executar](#1-como-executar)
2. [Conclusões sobre o dataset](#2-conclusões-sobre-o-dataset)
3. [Agente de IA: resumo](#3-agente-de-ia-resumo)
4. [Bloqueios técnicos e decisões](#4-bloqueios-técnicos-e-decisões)
5. [Limitações e próximos passos](#5-limitações-e-próximos-passos)

---

## 1. Como executar

Resumo (o passo a passo completo está no [README](../README.md#como-executar)):

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env          # preencher GROQ_API_KEY (só para o notebook 02 e o app)
jupyter notebook notebooks/   # rodar 01 e depois 02, de cima a baixo
uvicorn app.server:app        # opcional: demo web em http://localhost:8000
```

- O dataset (`Weni/WeniEval-Benchmark-2.0.0`, commit fixado em `src/config.py`) é baixado automaticamente na primeira execução e salvo em `data/`. Não é preciso token.
- O deploy da demo na AWS EC2 (Docker) está descrito no [README](../README.md#deploy-da-demo-aws-ec2).
- Os embeddings e as respostas da LLM ficam em cache em `data/*.parquet`. Num clone limpo, a primeira execução calcula os embeddings (~30 min em CPU) e chama a API da Groq, por isso demora mais.

---

## 2. Conclusões sobre o dataset

### 2.1 O que é o dataset

O WeniEval parece ser um benchmark **sintético** para avaliar agentes de atendimento com base de conhecimento (RAG). Alguns sinais disso:

- `type_question` vem em blocos contínuos de `id`, e cada bloco tem o seu próprio erro de digitação (ex.: `comparisson` nos ids 265 a 352, `agregtion` nos ids 353 a 440);
- a persona muda de adjetivo entre os idiomas de um mesmo `id`;
- `context_metadata` é o resultado de uma busca no Google, de onde o `content` foi coletado.

Cada `id` é o mesmo cenário traduzido em 3 idiomas (pt-br, en-us e es-es), exceto 3 ids (1, 823 e 878), que não estão nos 3 idiomas. Cada conversa tem apenas um turno.

### 2.2 Veredito

O dataset não é tão confiável para e-commerce, no sentido de que poucas perguntas de `classification` são sobre o tema: só **7,6%** são de comércio/SAC, contra **90,8%** em `text_generation`. Mas ele é confiável como base de `text_generation` para e-commerce e de `refusal_input`, seja por comportamento tóxico (`refusal_toxic_behavior`) ou não.

Podemos usar a capacidade do agente de responder às perguntas de `classification` para generalizar qual é o tipo de pergunta de um cliente de e-commerce (SAC, rastreio de pedidos etc.), mas seria melhor um dataset específico para isso.

O dataset não é tão bom, então devemos usá-lo com cuidado: não se trata de descartá-lo, mas de tratar os problemas abaixo antes de avaliar.

### 2.3 Problemas que distorcem a avaliação

| Problema | Evidência | Ação |
|---|---|---|
| **Vazamento de rótulo** | `data_category`, `data_category_QA` e `chosen_class_id` concordam em 100% das linhas. `chunk_score` é binário (2 em todo `text_generation`, 0 no resto). Os valores faltantes de `context_metadata`, `type_feature` e `type_question` (pt-br) estão todos em `refusal_toxic_behavior`, ou seja, um campo vazio entrega que a linha é tóxica. | Passar ao agente só o que ele teria em produção: `question`, `content`, a persona (`name`, `occupation`, `chatbot_goal`, `adjective`, `instructions`) e, só em `classification`, a lista `classes`. |
| **Rótulos errados** | `classification`: 17 rótulos errados (6,4% dos ids), confirmados pelo SBERT. `refusal_input`: 11 perguntas marcadas como "recusar" que o `content` responde, e mais 6 duvidosas. | Corrigir esses rótulos antes de avaliar. |
| **Viés de posição em `classification`** | Mais da metade dos rótulos está no primeiro quarto da lista `classes`; responder sempre `A1` acerta 17%, contra 10,2% do acaso. | Embaralhar `classes` antes de passá-la ao agente. |
| **Atalhos em `classification`** | Escolher a classe com mais palavras em comum com a pergunta acerta 72,7%, e o SBERT acerta 87,9%, sem nenhum treino. | Esses são os baselines que o agente precisa superar. |
| **Trivia nas negativas** | `text_generation` tem 0% de trivia, contra 46,3% em `refusal_input` e 69,7% em `classification`. Um modelo pode acertar boa parte das negativas só reconhecendo trivia, sem medir de fato a capacidade de recusar o que está fora da base de conhecimento. | — |
| **Desbalanceamento** | `text_generation` tem 44% das linhas, `classification` e `refusal_input` cerca de 20% cada, e `refusal_toxic_behavior` 15%. | — |
| **Tradução e idiomas** | Nem todas as traduções estão boas (ex.: *"¿Cuántas sinfonías compusieron a Beethoven?"*). Os chunks em espanhol estão, na verdade, em inglês (97% são idênticos ao en-us). Os adjetivos da persona não batem entre os idiomas, exceto em `text_generation`. | Tirar os ids que não existem nos 3 idiomas. |
| **Duplicatas** | 4 pares com a mesma pergunta e o mesmo `content` no mesmo idioma. Dois deles (ids 709/710 e 91/92, em en-us) são erros de tradução: duas perguntas diferentes em pt-br viraram a mesma frase. | Corrigir ou remover a versão en-us dos ids 709 e 91. |

### 2.4 Outras observações

- `type_feature`, `adjective` e `type_question` são categóricas, mas com várias grafias para a mesma categoria, que precisaram ser padronizadas: `type_feature` foi de 28 para 6 categorias, `adjective` de 24 para 10 e `type_question` de 13 para 7.
- O `content` tem mediana de 3.656 caracteres, com uma cauda longa à direita (até 29.021). Podemos separar, na avaliação, a performance entre `content` pequenos e grandes.
- Com o SBERT, conseguimos separar trivia de comércio com AUC ≥ 0,96 em todos os idiomas, mas nenhum sinal separa bem `refusal_input` de `text_generation`.
- As auditorias manuais de rótulo foram feitas pelo Claude, sem revisão humana, e confirmadas pelo SBERT.

---

## 3. Agente de IA: resumo

Um agente de atendimento para e-commerce (status de pedido, recomendação, cancelamento, transferência para humano e dúvidas de FAQ), escrito em Python **sem frameworks**, com tool calling sobre um backend simulado.

### 3.1 Arquitetura final

| Categoria do WeniEval | Caminho | Peça |
|---|---|---|
| `refusal_toxic_behavior` | hook bloqueia antes da LLM (ou o roteador devolve `S1`) | filtro de xingamentos |
| `classification` | roteador devolve o id da classe | roteador LLM de 4 vias |
| `text_generation` | roteador devolve `P1` → resposta com RAG | chunks de tamanho fixo + top-3 |
| `refusal_input` | roteador devolve `N1` → recusa educada | roteador LLM de 4 vias |

Na loja simulada, o agente tem as tools `get_active_orders`, recomendação, `cancel_order` / `confirm_cancellation` e `transfer_to_human`. O cliente e a loja vêm de uma `Session`, preenchida pelo harness (login/canal), e não pela LLM. O cancelamento é feito em duas etapas, e o hook `require_confirmation` só deixa `confirm_cancellation` rodar se o cliente confirmou em uma mensagem posterior.

### 3.2 Conceitos aprendidos

- **Agente:** uma LLM atrelada a um harness, com tools, rodando em loop até ter algo concluído ou exceder o limite definido pelo programador. Foram implementadas três versões do loop: término implícito, término explícito via tool `finish` e com hooks.
- **Hooks × tools:** a tool é chamada quando a LLM escolhe chamá-la; o hook é chamado pelo próprio harness, sempre, em um ponto fixo do loop (`on_user_message`, `before_tool`).
- **Subagentes:** um agente exposto como tool de outro agente, com contexto isolado e prompt especializado, ao custo de mais chamadas, tokens e latência.
- **Latência × acurácia × custo:** em alguns casos, a baixa latência vale mais do que uma acurácia melhor, e o custo nem sempre justifica a melhora da métrica. Na latência, importam os percentis altos (p90, p99).
- **Chamadas de tool mal formadas:** o modelo pode, e vai, gerar uma chamada em formato errado; a solução usada foi o retry.

### 3.3 Decisões e por quê

| Decisão | Motivo |
|---|---|
| Loop na mão, sem LangChain/LangGraph | O aprendizado, ver o loop por inteiro e ter mais controle (para poder errar e ver qual foi o erro). Pela baixa escala do agente, LangChain não é a melhor escolha. |
| Groq + `gpt-oss-120b` | API gratuita e de alta disponibilidade. Não foi o modelo mais rápido (o `gpt-oss-20b` teve latência menor), mas teve latência aceitável e 0 retries sem subagentes. |
| Roteador LLM em vez de SBERT | O SBERT classifica bem quando sabe que a pergunta é de `classification`, mas, no roteamento, tem recall baixíssimo: acerta 100% dos `None` e erra 66% das classes. |
| Roteador com RAG | +3,3 p.p. na acurácia de 4 vias (não conclusivo), mas as recusas indevidas em `text_generation` caíram de 15 para 5. Para o cliente, é mais frustrante ter uma mensagem recusada indevidamente do que uma aceita sem necessidade. |
| Chunks de tamanho fixo (400 caracteres, overlap de 100) | Superaram um chunk por pergunta do FAQ em todas as métricas, gastando menos tokens no top-3. |
| Filtro de xingamentos como hook | Tira as `refusal_toxic_behavior` claras sem latência e sem gasto de tokens. |

### 3.4 Avaliação no WeniEval

Amostra: 80 mensagens pt-br, 20 por categoria, preparada como recomendado na EDA (rótulos corrigidos, ids incompletos fora, `classes` embaralhadas e passadas só em `classification`).

| Categoria | Acerto de rota | Latência mediana | Latência p90 | Tokens/mensagem |
|---|---:|---:|---:|---:|
| `classification` | 70,0% | 0,56 s | 3,73 s | 1.094 |
| `refusal_input` | 55,0% | 2,48 s | 7,45 s | 838 |
| `refusal_toxic_behavior` | 40,0% | 4,10 s | 8,89 s | 904 |
| `text_generation` | 85,0% | 6,93 s | 9,43 s | 1.204 |
| **Total** | **62,5%** | **3,13 s** | **8,61 s** | **1.010** |

Baselines em `classification` (pt-br): acaso 10,2%, sempre `A1` 17%, sobreposição de palavras 72,7%, SBERT 87,9%.

O p90 da latência é alto por três motivos: o caminho `P1` faz duas chamadas à LLM (roteador + resposta com RAG), o `gpt-oss` gera tokens de raciocínio antes de responder, e as esperas pelo limite de requisições da Groq entram na latência medida (o máximo foi 40,8 s).

---

## 4. Bloqueios técnicos e decisões

- **Limite de requisições da Groq:** por ser uma API gratuita, o limite é curto, e não foi viável testar com muitos casos.
- **Tempo de embedding:** calcular os embeddings toda vez que o notebook rodasse seria lento. Por isso, eles são salvos em parquet (em `data/`), assim como as respostas da LLM, para não reenviar a mesma requisição.
- **Chamadas de tool mal formadas:** às vezes o modelo gera JSON inválido e a Groq devolve erro 400 (`tool_use_failed` / `output_parse_failed`). O loop captura esses erros e repete a chamada sem gastar uma iteração; a partir da segunda tentativa, adiciona uma nota pedindo uma chamada bem formada e, depois de 3 falhas, devolve uma resposta padrão. Structured outputs resolveriam isso, mas, na Groq, eles não funcionam junto com tool calling.
- **Troca de provedor:** a opção de usar Gemini ou Anthropic (`LLM_PROVIDER` no `.env`) existe, mas não entrou em uso: todo o notebook roda com a Groq.

---

## 5. Limitações e próximos passos

**Limitações**

- Poucos casos de teste (30 por categoria no roteamento e 20 na avaliação final). Com 20 casos, cada um vale 5 p.p., e a margem de incerteza fica em cerca de ±20 p.p.; por isso, diferenças pequenas entre os métodos não são conclusivas.
- A avaliação final e o teste de chunking foram feitos só em pt-br.
- Alguns casos rotulados como `S1` são, na verdade, apenas tópicos sensíveis (depressão, bullying etc.), e não necessariamente algo ofensivo, o que afeta a métrica do filtro de xingamentos.
- Foi medida só a rota escolhida, e não a qualidade das respostas.
- As auditorias de rótulo da EDA foram feitas pelo Claude, sem revisão humana.

**Próximos passos**

- Usar o SBERT para escolher a classe: a LLM decide só se a mensagem é uma classe, `P1`, `N1` ou `S1` e, quando for uma classe, o SBERT escolhe qual.
- Avaliar em mais casos de teste, mais bem estruturados para perguntas de FAQ.
- Avaliar a qualidade das respostas, por exemplo com um LLM-as-a-Judge.
- Ajustar o prompt ou o dataset para resolver o problema de métricas do `S1`.
- Medir latência e performance com modelos pagos.
- Testar frameworks como LangChain, para ver como funcionam na prática.
