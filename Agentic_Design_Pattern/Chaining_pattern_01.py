from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.0)

prompt_extract = ChatPromptTemplate.from_template("Extract the technical specifications from the following text: {text}")
parser_extract = StrOutputParser()
prompt_transform = ChatPromptTemplate.from_template("Transform the following specifications into a JSON object with 'cpu', 'memory', and 'storage' as keys: {specifications}")

extract_chain = prompt_extract | llm | parser_extract

full_chain = {"specifications": extract_chain} | prompt_transform | llm | parser_extract

text = "The new laptop model features a 3.5 GHz octa-core processor, 16GB of RAM, and a 1TB NVMe SSD. It also comes with a high-resolution display, a backlit keyboard, and a long-lasting battery."

result = full_chain.invoke({"text": text})

print(result)