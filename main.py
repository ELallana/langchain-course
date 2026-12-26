from dotenv import load_dotenv

load_dotenv()

from langchain_core import messages
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-6-luna")

# from tavily import TavilyClient
#
# tavily = TavilyClient()
#
# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query: The query to search for
#     Returns:
#         The search results
#         """
#     print(f"Search results for {query}")
#     return tavily.search(query=query)
#tools = [search]

from langchain_tavily import TavilySearch

tools = [TavilySearch()]


agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-course!")
    #msg = HumanMessage(content="What is the weather in Tokyo?")
    msg = HumanMessage(content="Search for 3 job postings for an ai engineer using langchain in Madrid area (Spain) on linkedin and list their details")
    result = agent.invoke({"messages": msg})
    print(result)


if __name__ == "__main__":
    main()
