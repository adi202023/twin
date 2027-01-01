import os
from openai import OpenAI
from context import TWIN_SYSTEM_PROMPT
from tools import tools, handle_tool_calls
from styles import CSS, JS, EXAMPLES
from dotenv import load_dotenv
import gradio as gr

load_dotenv(override=True)

MODEL_NAME = "gpt-5.4-mini"

system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]

MODEL_NAME = "gpt-5.4-mini"



system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]



def chat(message, history):
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        return (
            "Your Digital Twin is online, but AI chat is temporarily "
            "unavailable because the OpenAI API key is not configured."
        )

    openai = OpenAI(api_key=api_key)

    messages = system + history + [
        {"role": "user", "content": message}
    ]

    response = openai.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools
    )

    while response.choices[0].finish_reason == "tool_calls":
        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls

        results = handle_tool_calls(tool_calls)

        messages.append(assistant_message)
        messages.extend(results)

        response = openai.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools
        )

    return response.choices[0].message.content



if __name__ == "__main__":
    gr.ChatInterface(
        chat,
        examples=EXAMPLES,
        cache_examples=False,
        title="Digital Twin",
        description="Talk to my AI twin about my career",
        chatbot=gr.Chatbot(show_label=False),
    ).launch(
    css=CSS,
    js=JS,
    theme=gr.themes.Base(),
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000))
)
