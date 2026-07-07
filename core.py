from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model=ChatMistralAI(model='mistral-small-2506')
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a movie information extraction assistant.
        Extract the important details from the movie description.

        Rules:
        - If information is unavailable, write 'Not Mentioned'.
        - Keep the summary concise.
        - Provide the output in a structured format.
        """
    ),
    (
        "human",
        """
        Analyze the following movie description and extract:

        - Movie Name
        - Release Year
        - Genre
        - Director
        - Writer
        - Producer
        - Production Company
        - Lead Cast
        - Supporting Cast
        - Plot Summary
        - Budget
        - Box Office Collection
        - Awards/Achievements
        - IMDb Rating (if mentioned)
        - Final Summary

        Movie Description:
        {paragraph}
        """
    )
])

para=input("Give your Paragraph : ")

final_prompt=prompt.invoke(
    {"paragraph" : para}
)

response=model.invoke(final_prompt)
print(response.content)

