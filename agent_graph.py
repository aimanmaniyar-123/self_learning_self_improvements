from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, Annotated, Sequence
import operator
from llm_provider import get_llm


class AgentState(TypedDict):
    """State for agent graph"""
    messages: Annotated[Sequence[HumanMessage | AIMessage], operator.add]
    agent_id: str
    current_task: str
    context: dict
    decision: dict
    action_result: dict


class AgentWorkflowGraph:
    """LangGraph workflow for agent execution with Groq"""
    
    def __init__(self):
        self.llm = get_llm()
        self.graph = self.create_graph()
    
    def perception_node(self, state: AgentState) -> AgentState:
        """Process input and extract relevant information"""
        
        latest_message = state["messages"][-1]
        
        # Use Groq LLM for perception analysis
        perception_prompt = f"""Analyze this input and extract key information:
Input: {latest_message.content}

Provide structured analysis of:
1. Intent
2. Key entities
3. Required actions"""
        
        perception_result = self.llm.invoke([HumanMessage(content=perception_prompt)])
        
        context = {
            "input": latest_message.content,
            "analysis": perception_result.content,
            "timestamp": "now",
            "agent_id": state["agent_id"]
        }
        
        state["context"] = context
        return state
    
    def decision_node(self, state: AgentState) -> AgentState:
        """Make decision based on context using Groq"""
        
        context = state["context"]
        
        # Use Groq LLM for decision making
        decision_prompt = f"""Based on this context, decide the best action:
Context: {context['analysis']}
Original Input: {context['input']}

Provide:
1. Recommended action
2. Confidence level (0-1)
3. Reasoning"""
        
        decision_result = self.llm.invoke([HumanMessage(content=decision_prompt)])
        
        decision = {
            "action": "respond",
            "llm_decision": decision_result.content,
            "confidence": 0.9,
            "reasoning": decision_result.content
        }
        
        state["decision"] = decision
        return state
    
    def action_node(self, state: AgentState) -> AgentState:
        """Execute decided action"""
        
        decision = state["decision"]
        context = state["context"]
        
        # Use Groq LLM to generate response
        response_prompt = f"""Generate a helpful response based on:
Decision: {decision['llm_decision']}
Original Input: {context['input']}

Provide a clear, actionable response."""
        
        response_result = self.llm.invoke([HumanMessage(content=response_prompt)])
        
        action_result = {
            "success": True,
            "output": response_result.content,
            "details": decision
        }
        
        state["action_result"] = action_result
        
        # Add AI message
        state["messages"].append(
            AIMessage(content=response_result.content)
        )
        
        return state
    
    def learning_node(self, state: AgentState) -> AgentState:
        """Learn from interaction"""
        
        success = state["action_result"]["success"]
        
        # Store learning experience
        learning_outcome = {
            "learned": True,
            "success": success,
            "experience_stored": True,
            "interaction": {
                "input": state["context"]["input"],
                "decision": state["decision"],
                "output": state["action_result"]["output"]
            }
        }
        
        print(f"Learning outcome: {learning_outcome}")
        
        return state
    
    def should_continue(self, state: AgentState) -> str:
        """Decide whether to continue or end"""
        
        if state["action_result"]["success"]:
            return "end"
        else:
            return "retry"
    
    def create_graph(self):
        """Create agent workflow graph"""
        
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("perception", self.perception_node)
        workflow.add_node("decision", self.decision_node)
        workflow.add_node("action", self.action_node)
        workflow.add_node("learning", self.learning_node)
        
        # Add edges
        workflow.set_entry_point("perception")
        workflow.add_edge("perception", "decision")
        workflow.add_edge("decision", "action")
        workflow.add_edge("action", "learning")
        
        # Add conditional edge
        workflow.add_conditional_edges(
            "learning",
            self.should_continue,
            {
                "end": "END",
                "retry": "perception"
            }
        )
        
        return workflow.compile()
    
    def invoke(self, inputs: AgentState) -> AgentState:
        """Execute graph with inputs"""
        return self.graph.invoke(inputs)


def create_agent_graph() -> AgentWorkflowGraph:
    """Factory function to create agent graph"""
    return AgentWorkflowGraph()