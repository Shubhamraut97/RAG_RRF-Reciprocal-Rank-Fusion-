from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(model="gpt-5-mini", temperature=1)

result = model.invoke("Write a 5 line poem on cricket")

print(result.content)
