from langchain_ollama import ChatOllama
# from langchain_google_genai import ChatGoogleGenerativeAI  # (optional, not used)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import gradio as gr
import uuid
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv(override=True)



prompt = ChatPromptTemplate(
    messages=[
        ("system", "You are a friendly and helpful assistant named zen-bot.start with the greeting 'Hello how can I help you today?' Answer the user's questions as best as you can."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

def create_chain(temperature=0.7):
    llm = ChatOllama(model="llama3.2:latest", temperature=temperature)
    chain = RunnableWithMessageHistory(
        runnable = prompt | llm,
        get_session_history = get_session_history,
        input_messages_key = "input",
        history_messages_key = "history"
    )
    return chain

# initialize chat history
store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


# function to handle user input and generate response

# def chat_with_bot(question):
#     response = chain.invoke({"question": question})
#     return response.content



def chat_with_bot(user_input, history_state, session_id, temperature):
    # Validate input: check if empty or contains only whitespace
    temp_info = f"Temperature: {temperature:.1f}"
    if not user_input or user_input.strip() == "":
        error_message = "⚠️ Please enter a valid question. Empty inputs are not allowed."
        if history_state is None:
            history_state = []
        history_state.append(("", error_message))
        return error_message, history_state, session_id, temp_info

    chain = create_chain(temperature)
    response = chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    ).content

    if history_state is None:
        history_state = []

    history_state.append((user_input, response))
    return response, history_state, session_id, temp_info



def clear_history():
    # Reset conversation history and create a new session
    new_history = []
    new_session_id = str(uuid.uuid4())
    return "", new_history, new_session_id, "Temperature: 0.7"


# set up Gradio interface


with gr.Blocks() as demo:
    gr.Markdown("# Chat with ChatBot")
    history_state = gr.State(value=None)
    session_id = gr.State(value=str(uuid.uuid4()))
    temperature_slider = gr.Slider(
        label="Temperature (Creativity)",
        minimum=0.0,
        maximum=2.0,
        value=0.7,
        step=0.1,
        info="Lower = more focused, Higher = more creative"
    )
    input_box = gr.Textbox(label="Enter your question:", lines=2, placeholder="Type your question here...")
    output_box = gr.Textbox(label="ChatBot's response:", interactive=False)
    temp_info_box = gr.Textbox(label="Settings:", interactive=False, value="Temperature: 0.7")

    button_group = gr.Row()
    with button_group:
        submit_button = gr.Button("Submit")
        clear_button = gr.Button("Clear History", variant="secondary")

    submit_button.click(
        fn=chat_with_bot,
        inputs=[input_box, history_state, session_id, temperature_slider],
        outputs=[output_box, history_state, session_id, temp_info_box]
    )

    clear_button.click(
        fn=clear_history,
        inputs=[],
        outputs=[output_box, history_state, session_id, temp_info_box]
    )


# launch the Gradio app
demo.launch()