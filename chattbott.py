import numpy as np
from google import genai
from pypdf import PdfReader


client = genai.Client(api_key="AIzaSyAUTlRCezI0rUaesgFoaxH2oREJCjeYGfo")

for m in client.models.list():
    print(m.name)

reader = PdfReader("bok.pdf")
text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text + "\n"

def fråga_boten(fråga, context):
    prompt = f"""Du är en hjälpsam assistent.
Här är dokumentet:
{context}

Fråga: {fråga}
Svar:"""

    response = client.models.generate_content(
        model="models/gemini-flash-lite-latest",
        contents=prompt
    )
    return response.text

while True:
    fråga = input("Fråga: ")
    if fråga.lower() in ["quit", "exit"]:
        break
    svar = fråga_boten(fråga, text)
    print("Bot:", svar)