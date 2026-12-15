"Boiler plate code for backend, human understanding only"

def main() -> None:
    import os
    
    from pydantic import BaseModel
    from groq import Groq
    from dotenv import load_dotenv

    load_dotenv()

    if os.getenv("GROQ_API_KEY") is None:
        raise ValueError("Missing GROQ Environment variable GROQ_API_KEY")

    class Schema(BaseModel):
        pass

    def ask_llm(system_message, user_message):
        system = {"role": "system", "content": system_message}
        user = {"role": "user", "content": user_message}
        messages = [system, user]

        groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
        res = groq.chat.completions.create(
            model = os.getenv("MODEL_NAME"),
            messages = messages,
            temperature = 0,
        )

        return res.choices[0].message.content
    LLM = ask_llm("You are a drone based assistant.", "What is the capital of France?")
    print(LLM)