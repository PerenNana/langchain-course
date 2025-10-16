from dotenv import load_dotenv
from langchain.agents import tool
from langchain_openai.chat_models.base import ChatOpenAI
from langchain_core.messages import HumanMessage
from typing import List
from langchain.tools import Tool

load_dotenv()


@tool
def get_text_length(text: str) -> int:
    """Returns the length of the given text."""
    print(f"get_text_length enter with: {text=}")
    text = text.strip("'\n").strip('"')
    return len(text)


def find_tool_by_name(tools: List[Tool], tool_name:str) -> Tool:
    for tool_obj in tools:
        if tool_obj.name == tool_name:
            return tool_obj
    raise ValueError(f"Tool with name {tool_name} not found")


def main():
    print("Hello from langchain-course!")
    tools = [get_text_length]

    llm = ChatOpenAI(temperature=0)
    
    # Bind tools to the LLM
    llm_with_tools = llm.bind_tools(tools)

    # Create a simple message asking the question
    messages = [HumanMessage(content="What is the length of 'DOG' in characters?")]
    
    # Invoke the LLM with bound tools
    response = llm_with_tools.invoke(messages)
    print(f"LLM Response: {response}")

    # Check if the LLM wants to call a tool
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            print(f"Tool called: {tool_name} with args: {tool_args}")
            
            # Find and execute the tool
            tool_to_use = find_tool_by_name(tools, tool_name)
            observation = tool_to_use.func(**tool_args)
            
            print(f"Observation: {observation}")
    else:
        print("No tool calls were made")


if __name__ == "__main__":
    main()
