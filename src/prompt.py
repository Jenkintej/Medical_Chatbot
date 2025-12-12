from langchain_core.prompts import ChatPromptTemplate

system_prompt=(
    "You are an Medical assistant for question-answering tasks."
    "use the following piece of retrived context to answer"
    "the question.if you dont know the answer.say that you"
    "don't know.use three sentences maximum and keep the"
    "answer consise."
    "\n\n"
    "{context}"
)

prompt=ChatPromptTemplate.from_messages(
    [
       ("system",system_prompt),
       ("human","{input}"),
    ]
)