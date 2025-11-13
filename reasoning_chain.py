from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from llm_provider import get_llm
from typing import Dict, Any


class ReasoningChain:
    """Chain for agent reasoning using Groq LLM"""
    
    def __init__(self):
        self.llm = get_llm()
        self.output_parser = StrOutputParser()
        self.chain = self._create_chain()
    
    def _create_chain(self):
        """Create reasoning chain"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an advanced AI agent with self-learning capabilities.
You continuously improve through experience and adapt your strategies.

Context: {context}
Current Task: {task}
Previous Performance: {performance}

Analyze the situation and provide your reasoning."""),
            ("human", "{input}")
        ])
        
        # Create chain using LCEL (LangChain Expression Language)
        chain = (
            {
                "context": RunnablePassthrough(),
                "task": RunnablePassthrough(),
                "performance": RunnablePassthrough(),
                "input": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | self.output_parser
        )
        
        return chain
    
    async def reason(
        self,
        input_text: str,
        context: str = "",
        task: str = "general",
        performance: str = "no prior data"
    ) -> str:
        """Execute reasoning chain"""
        
        result = await self.chain.ainvoke({
            "context": context,
            "task": task,
            "performance": performance,
            "input": input_text
        })
        
        return result


class DecisionChain:
    """Chain for decision making with Groq"""
    
    def __init__(self):
        self.llm = get_llm()
        self.output_parser = StrOutputParser()
    
    async def make_decision(
        self,
        observation: str,
        available_actions: list,
        agent_state: Dict[str, Any]
    ) -> str:
        """Make decision based on observation"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a decision-making AI agent.
Based on the observation and available actions, choose the best action.

Agent State: {state}
Available Actions: {actions}"""),
            ("human", "Observation: {observation}\n\nWhat action should I take?")
        ])
        
        chain = prompt | self.llm | self.output_parser
        
        decision = await chain.ainvoke({
            "state": str(agent_state),
            "actions": ", ".join(available_actions),
            "observation": observation
        })
        
        return decision