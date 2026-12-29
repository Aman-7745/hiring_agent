from logging import getLogger, StreamHandler, Formatter, INFO

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langchain_openai import ChatOpenAI

# load OPENAI_API_KEY from .env
load_dotenv()


def langfuse_callback() -> CallbackHandler:
    """Create the LangChain callback used to trace one agent run."""
    return CallbackHandler()

# model names are hardcoded for now; they move to a params file in Stage 4
PLANNER_MODEL = "gpt-5.4-mini"   # writes the plan
EXECUTOR_MODEL = "gpt-5.4-mini"  # runs each step and writes the final answer

# create the logger
logger = getLogger(name="Hiring Agent")
handler = StreamHandler()
logger.addHandler(handler)
logger.setLevel(INFO)
logger.propagate = False
handler.setFormatter(Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

# shared llm clients -- temperature 0 so runs are as repeatable as possible
planner_llm = ChatOpenAI(model=PLANNER_MODEL, temperature=0)
llm = ChatOpenAI(model=EXECUTOR_MODEL, temperature=0)
