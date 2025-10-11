from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env.


def main():
    print("Hello from langchain-course!")
    information = """
    Nazca Lines, groups of geoglyphs, large line drawings that appear, from a distance, 
    to be etched into Earth’s surface on the arid Pampa Colorada (“Coloured Plain” or “Red Plain”), 
    northwest of the city of Nazca in southern Peru. 
    They extend over an area of nearly 190 square miles (500 square km).
    Most of the Nazca Lines were constructed more than 2,000 years ago by the people of the Nazca culture 
    (c. 200 bce–600 ce), though some clearly predate the Nazca and are considered to be the work of the earlier Paracas culture.
    """

    summary_template = """
    given the information {information} about a desert I want you to create:
    1. a short summary
    2 two interesting facts about the desert
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatOpenAI(temperature=0, model="gpt-4")
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
