# Portfólio de Atendimento com Agentes para Telecomunicações

> **🚀 Live Interactive Demo (UI + Live LangGraph Workflow):**
> **[https://ai-telecom-customer-support.vercel.app](https://ai-telecom-customer-support.vercel.app)**
>
> *Recruiters & Hiring Managers / Recrutadores:* Test the live two-panel studio directly in your browser (supports **PT-BR & EN**):
> - **Left Panel:** Switch customer profiles (including LGPD `opt-in` vs. blocked), chat with the AI agent, see automatic department classification (`FAQ`, `Billing`, `Offer`, `Support/Handoff`), and watch **care-first, usage-based upsell** trigger only after resolution.
> - **Right Panel:** Live animated **LangGraph node schematic**, execution trace, latency, and `UUID` multi-turn session tracking (with **LGPD PII-masked LangSmith observability**).

Projeto independente de portfólio inspirado no atendimento ao cliente no setor
brasileiro de telecomunicações. Sem vínculo com a Claro ou a Vivo. Todos os
clientes, planos, preços e valores de faturas são fictícios. O projeto não inclui
credenciais nem números de telefone pessoais.

## Arquivos

| Arquivo | Finalidade |
| --- | --- |
| `static/index.html` | Interface interativa em 2 painéis (Chat + Upsell à esquerda, esquemático ao vivo do LangGraph à direita, PT-BR/EN) |
| `graph.py` | Orquestração com LangGraph, `ChatOpenAI`, memória multi-turn (`UUID`), guardrails LGPD e tracer LangSmith com PII Masking |
| `postgres.py` | Perfis fictícios de clientes, DDL de referência e consulta SQL opcional |
| `main.py` | Entrada FastAPI (`GET /`, `/api/chat`, `/api/customers`, `/api/observability`, `/webhook/demo`, `/health`) |
| `vercel.json` | Configuração de deploy serverless do FastAPI na Vercel |
| `requirements.txt` | Faixas de versões das dependências; não é um arquivo de versões fixadas (lockfile) |
| `VERIFICATION.md` | Versões verificadas em execução, resultados e limitações restantes |
| `tests/test_integration.py` | Testes de integração da API HTTP com o grafo, consentimento, contrato do adaptador e HLD |
| `requirements-dev.txt` | Dependências de execução e cliente HTTP para testes |
| `.github/workflows/tests.yml` | Verificações de integração com Python 3.11 e 3.13 |

## Arquitetura e escopo

1. A demonstração recebe uma mensagem por `POST /webhook/demo`.
2. `get_random_customer()` seleciona um dos três perfis fictícios.
3. O FastAPI passa os dados desse perfil ao fluxo compilado do LangGraph.
4. Um classificador híbrido (palavras-chave determinísticas de alta prioridade +
   classificação via **OpenAI LLM** quando `OPENAI_API_KEY` está configurada) direciona a
   mensagem para perguntas frequentes (`faq`), faturamento (`billing`), ofertas (`offer`)
   ou suporte (`support`).
5. Cada nó gera a resposta com **OpenAI (`gpt-4o-mini` por padrão)** ancorada nos fatos
   determinísticos do perfil/catálogo — ou usa fallback determinístico automático quando
   `OPENAI_API_KEY` não está definida (ideal para CI e testes offline). Também aceita
   `OPENAI_BASE_URL` para servidores locais compatíveis com a API OpenAI (On-Premise).
6. O grafo mantém memória de conversa multi-turn via `MemorySaver` e `thread_id` (`UUID`),
   retornando a resposta e, quando aplicável, `handoff: true` e a fila simulada em JSON.

Os nós do grafo não fazem consultas ao banco de dados. O adaptador opcional para
PostgreSQL usa uma consulta parametrizada e fica separado do fluxo padrão com
dados fictícios. O DDL está definido em `postgres.py`; nenhuma tabela é criada
automaticamente.

O fluxo de ofertas exige consentimento explícito de marketing, com o valor
booleano `True`, em cada requisição, antes de acessar o cache do catálogo ou
enviar qualquer oferta ao LLM. Consentimento ausente ou em formato inválido
impede a apresentação de ofertas (fail-closed). O fluxo usa um cache limitado
na aplicação (`@lru_cache`, até 32 entradas) apenas para textos públicos de
catálogo, com chaves formadas pelos interesses e por `CATALOGUE_VERSION`, sem
armazenar dados pessoais no cache.

Cada requisição aceita um `thread_id` (`UUID`) opcional para continuar o histórico
da conversa em memória; se omitido, um novo `UUID` é gerado automaticamente. O
encaminhamento do suporte é indicado por `handoff: true` e `queue: "customer_service"`.
O faturamento lê os dados fictícios do perfil recebido.

## Arquitetura de alto nível (HLD)

```mermaid
flowchart TB
    client["Cliente da demonstração<br/>Mensagem JSON"]
    api["main.py · FastAPI<br/>POST /webhook/demo<br/>Validação da mensagem"]
    profiles["postgres.py<br/>Seleção de um perfil fictício por requisição"]
    router["graph.py · LangGraph<br/>START → Classificação por palavras-chave"]

    client --> api
    api --> profiles
    profiles -->|"Perfil do cliente + mensagem"| router

    router -->|"faq"| faq["Perguntas frequentes<br/>Apresentação do plano"]
    router -->|"billing"| billing["Faturamento<br/>Fatura fictícia do perfil"]
    router -->|"offer"| consent{"Consentimento explícito<br/>de marketing?"}
    router -->|"support"| support["Suporte<br/>Encaminhamento humano simulado<br/>Fila: customer_service"]

    consent -->|"Sim"| offers["Ofertas<br/>Consulta ao catálogo por interesses"]
    consent -->|"Não"| refusal["Resposta sem oferta<br/>Consentimento não autorizado"]
    cache["Catálogo pré-carregado<br/>Cache em memória: até 32 entradas<br/>Chave: interesses + versão"] --> offers

    faq --> output["END → Resposta JSON<br/>reply · intent · handoff · queue"]
    billing --> output
    offers --> output
    refusal --> output
    support --> output

    whatsapp["Futuro adaptador WhatsApp<br/>Verificação, autenticação e envio"] -.-> api
    sql["Adaptador PostgreSQL opcional<br/>Consulta parametrizada por ID<br/>Fora do endpoint de demonstração"] -.-> profiles

    classDef optional fill:#fff2cc,stroke:#8a6d3b,stroke-dasharray:5 5,color:#332700;
    classDef catalogue fill:#e1d5e7,stroke:#8064a2,color:#291b35;
    class whatsapp,sql optional;
    class cache catalogue;
```

As setas contínuas representam o fluxo implementado. As setas tracejadas indicam
integrações opcionais ou futuras. O grafo recebe os dados do perfil e não consulta
o banco de dados diretamente. Quando `OPENAI_API_KEY` está configurada, o LangGraph
chama a API da OpenAI (ou endpoint local via `OPENAI_BASE_URL`) com memória
multi-turn por `UUID`; sem a chave, opera em modo fallback determinístico.

## Revisar sem executar

Abra o diagrama e os três arquivos Python no GitHub ou em um editor. A API e o
grafo compilado foram testados no mesmo processo, com dados fictícios. Não foram
verificadas a implantação, uma conexão real com PostgreSQL ou a integração com
WhatsApp. Consulte `VERIFICATION.md` para conhecer o escopo exato das verificações.

## Demonstração local

Use Python 3.11 ou superior em um ambiente virtual. Na pasta do projeto:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
# Opcional: ative o LLM da OpenAI (sem a chave, usa fallback deterministico)
# PowerShell: $env:OPENAI_API_KEY="sk-..."
# Opcional: $env:OPENAI_MODEL="gpt-4o-mini"
# Opcional (LLM local On-Premise): $env:OPENAI_BASE_URL="http://localhost:11434/v1"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Abra [a documentação local da API](http://127.0.0.1:8000/docs) e envie este corpo
para `POST /webhook/demo`:

```json
{"message": "Minha internet esta lenta, preciso de um atendente"}
```

Rota esperada: `support`, com `handoff: true` e `queue: "customer_service"`.
Experimente `Quero ver minha fatura` para faturamento, `Tem alguma oferta?` para
uma oferta (ou recusa por falta de consentimento) e `Ola` para a apresentação de
perguntas frequentes.

As faixas de versões das dependências indicam a compatibilidade pretendida;
não constituem um lockfile nem garantem que todas as combinações de versões
funcionem. As versões exatas testadas estão em `VERIFICATION.md`.

## Executar as verificações de integração

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Os testes usam o cliente HTTP do FastAPI no mesmo processo e o grafo real compilado
do LangGraph. Para verificar faturamento, vendas e consentimento, selecionam os
perfis fictícios de forma determinística; um teste separado verifica a função
real de seleção aleatória. Os testes de contrato do adaptador PostgreSQL simulam
apenas a conexão, portanto não exigem credenciais de banco de dados. A integração
contínua (CI) executa esse comando com Python 3.11 e 3.13 após uma nova instalação
das dependências.

O suporte, incluindo problemas técnicos, cancelamento e pedidos para falar com
um atendente, sempre retorna um encaminhamento simulado. Na API JSON, `offer` é
a intenção correspondente a vendas. O consentimento vem dos dados do perfil do
cliente; a API não aceita nem persiste alterações de consentimento. O classificador
por palavras-chave é intencionalmente limitado e não interpreta livremente a
linguagem natural.

## Integração opcional com PostgreSQL

Para integrar o banco posteriormente, crie `portfolio_customers` usando
`SCHEMA_SQL`, insira registros fictícios, configure `DATABASE_URL` de forma privada
e chame `load_customer_from_postgres(customer_id)` antes de `respond(...)`.
Um identificador desconhecido retorna `None`, e o código que chama a função deve
tratar esse caso. Nunca inclua strings de conexão nos commits. O adaptador não
está exposto pelo endpoint HTTP da demonstração.

## Integração futura com WhatsApp

O endpoint JSON da demonstração não é um webhook da API do WhatsApp Cloud da Meta.
Um adaptador precisaria interpretar os payloads reais, responder ao desafio de
verificação, validar assinaturas, identificar clientes autenticados, eliminar
eventos duplicados e implementar o envio de mensagens pela API. Mantenha essas
responsabilidades fora do grafo. A consulta de faturas reais exige identidade
verificada e autorização; a demonstração com perfis aleatórios deve continuar
restrita a dados fictícios.

## Referências de projeto

- [API de grafos do LangGraph](https://reference.langchain.com/python/langgraph/graph)
- [Corpos de requisição no FastAPI](https://fastapi.tiangolo.com/tutorial/body/)
- [Uso básico do Psycopg](https://www.psycopg.org/psycopg3/docs/basic/usage.html)
- [Linhas como dicionários no Psycopg](https://www.psycopg.org/psycopg3/docs/advanced/rows.html)

## Texto sugerido para o currículo

Protótipo de portfólio de atendimento para telecomunicações com LangGraph,
FastAPI e adaptador PostgreSQL: roteamento por intenção, contexto de cliente
simulado, cache de ofertas e encaminhamento simulado para atendimento humano.
