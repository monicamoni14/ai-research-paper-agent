
from llm_connector import generate_response


prompt = "Explain Transformer architecture in simple language."

answer = generate_response(prompt)

print("\nLLM Response:")
print(answer)
