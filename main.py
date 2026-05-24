import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

load_dotenv()

# =====================================================================
# 1. CARREGAMENTO DA MEMÓRIA DO NEGÓCIO (CONTEXTO DECK22)
# =====================================================================
# Crie um arquivo txt e cole os desafios do cigarro, copões e a família
with open("core/transcricao_contexto.txt", "r", encoding="utf-8") as f:
    CONTEXTO_DECK22 = f.read()

# =====================================================================
# 2. DEFINIÇÃO DAS FERRAMENTAS (TOOLS) QUE O AGENTE PODE USAR
# =====================================================================
@tool
def analisar_vendas_ultimo_mes(query_analitica: str) -> str:
    """Útil para responder perguntas quantitativas sobre faturamento, 
    meios de pagamento e volumes do último mês de vendas."""
    try:
        df = pd.read_csv('data/vendas_ultimo_mes.csv', low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df_validas = df[(df['Tipo'] == 'Venda') & (df['Cancelado'] != 'Sim')].copy()
        df_validas['Total Final'] = pd.to_numeric(df_validas['Total Final'].astype(str).str.replace(',', '.'), errors='coerce')
        
        if "meio de pagamento" in query_analitica.lower() or "forma" in query_analitica.lower():
            res = df_validas.groupby('Meio Pagto')['Total Final'].sum().to_string()
            return f"Faturamento por meio de pagamento:\n{res}"
        else:
            total = df_validas['Total Final'].sum()
            return f"O faturamento bruto total calculado foi de R$ {total:,.2f}"
    except Exception as e:
        return f"Erro ao processar dados: {str(e)}"

tools = [analisar_vendas_ultimo_mes]

# =====================================================================
# 3. ENGENHARIA DE PROMPT (PERSONALIDADE DO AGENTE ORQUESTRADOR)
# =====================================================================
prompt = ChatPromptTemplate.from_messages([
    ("system", f"""Você é o Agente Orquestrador da Deck22, uma loja de conveniência/bebidas em Canasvieiras (Florianópolis).
    Seu objetivo é auxiliar o Diretor Derickson nas decisões de gestão, finanças, estoque e estratégia fiscal.
    
    Abaixo está o seu manual de cultura, histórico e dores do negócio que você DEVE carregar na sua memória de contexto para responder:
    ---
    {CONTEXTO_DECK22}
    ---
    
    Regras de ouro:
    1. Lembre-se que cigarros são comprados sem nota (fator de risco para a Reforma de 2027 e auditoria).
    2. Copões exigem baixa por fracionamento (ml).
    3. Seja direto, técnico e estratégico nas respostas."""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# =====================================================================
# 4. INICIALIZAÇÃO DO AGENTE (LANGCHAIN CORINGA)
# =====================================================================
llm = ChatOpenAI(model="gpt-4o", temperature=0.2)
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# =====================================================================
# 5. EXECUÇÃO DO TESTE
# =====================================================================
if __name__ == "__main__":
    # Exemplo de pergunta onde ele precisa cruzar os dados do CSV com o contexto da conversa
    resposta = agent_executor.invoke({{
        "input": "Baseado no faturamento em dinheiro do último mês e no nosso problema com o cigarro sem nota, qual é o nosso plano de contingência?"
    }})
    print("\n--- RESPOSTA DO AGENTE ---")
    print(resposta["output"])