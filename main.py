from itertools import chain

from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama




def main():
    print("Hello from langchain-course!")
    information = """Bernard Sanders (born September 8, 1941) is an American politician and activist serving as the senior United States senator from Vermont, a seat he has held since 2007. He is the longest-serving independent in U.S. congressional history, but maintains a close relationship with the Democratic Party, having caucused with House and Senate Democrats for most of his congressional career and sought the party's presidential nomination in 2016 and 2020. Ideologically a democratic socialist,[1] Sanders is regarded as one of the leading figures of the 21st-century American progressive movement.

Born into a lower-middle-class family and raised in New York City, Sanders attended Brooklyn College before graduating from the University of Chicago in 1964. While a student, he was a protest organizer for the Congress of Racial Equality (CORE) and the Student Nonviolent Coordinating Committee (SNCC) during the civil rights movement. After settling in Vermont in 1968, he ran unsuccessful third-party political campaigns in the 1970s. He was elected mayor of Burlington in 1981 as an independent and was reelected three times.

Sanders was elected to the United States House of Representatives in 1990, representing Vermont's at-large congressional district. In 1991, he and five other House members co-founded the Congressional Progressive Caucus.[2] Sanders was a U.S. representative for 16 years before being elected to the U.S. Senate in 2006, becoming the first non-Republican elected to Vermont's Class 1 seat since Solomon Foot, a Whig, in 1850. He was reelected in 2012, 2018, and 2024. Sanders also chaired the Senate Veterans' Affairs Committee from 2013 to 2015, the Senate Budget Committee from 2021 to 2023, and the Senate Health, Education, Labor and Pensions Committee from 2023 to 2025. He has been the senior senator and dean of the Vermont congressional delegation since 2023.

Sanders was a candidate for the Democratic presidential nomination in 2016 and 2020, finishing second both times. His 2016 campaign generated enthusiasm and funding from small-dollar donors, helping him win 23 primaries and caucuses.[3] In 2020, his strong showing in early primaries and caucuses made him the front-runner in a large field of Democratic candidates. He became a close ally of Joe Biden after the 2020 primaries.[4][5] Since Donald Trump's non-consecutive reelection as president of the United States in 2024, Sanders has vocally opposed Trump's second administration and what he describes as a right-wing oligarchy, organizing rallies against Trump and his allies, especially Elon Musk, as part of an effort to reshape the Democratic Party.[6][7][8]

Sanders is credited with influencing a leftward shift in the Democratic Party beginning with his 2016 campaign. An advocate of progressive policies, he opposes neoliberalism and authoritarianism. He supports workers' self-management, universal and single-payer healthcare, paid parental leave, tuition-free tertiary education, a Green New Deal, and worker control of production through cooperatives, unions, and democratic public enterprises. On foreign policy, he supports reducing military spending, more diplomacy and international cooperation, and greater emphasis on labor rights and environmental concerns in negotiating international trade agreements. Sanders supports workplace democracy and has praised elements of the Nordic model. He is a member of the Fight Club in the Senate.[9]"""

    summary_template = """
    giving the information {information} about a person, I want you to create:
    1. A short summary
    2. two interesting about the person
    """
    summary_prompt_template = PromptTemplate(input_variables=["information"], template=summary_template)
    #llm = ChatOpenAI(model="gpt-6-luna")
    llm = ChatOllama(temperature=0, model="gemma3:270m")
    #llm = ChatOllama(temperature=0, model="gpt-oss:20b")
    #llm = ChatOllama(temperature=0, model="ornith-1.5:9b")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
