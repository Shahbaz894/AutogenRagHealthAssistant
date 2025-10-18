import logging
from autogen import AssistantAgent, UserProxyAgent
from groq import Groq

logger = logging.getLogger(__name__)

class QASystem:
    def __init__(self, vector_store, groq_api_key: str):
        self.vector_store = vector_store
        self.client = Groq(api_key=groq_api_key)

        # ✅ Updated Groq-based LLM Configuration
        self.llm_config = {
            "config_list": [{
                "model": "mixtral-8x7b-32768",
                "api_type": "openai",  # ✅ Groq follows OpenAI format
                "base_url": "https://api.groq.com/openai/v1",
                "api_key": groq_api_key
            }],
            "temperature": 0.2,  # Slightly lower for better factual responses
            "timeout": 60,
            "code_execution_config": {"use_docker": False}  # ✅ Correct format
        }

        self.agents = self._initialize_agents()

    def _initialize_agents(self):
        """Initialize AutoGen agents with Groq backend"""
        try:
            logger.info("Initializing Groq-powered agents")

            assistant = AssistantAgent(
                name="groq_assistant",
                llm_config=self.llm_config,
                system_message=(
                    "You are a professional document analyst. "
                    "Use retrieved context to answer user questions accurately."
                ),
            )

            user_proxy = UserProxyAgent(
                name="user_proxy",
                human_input_mode="NEVER",
                max_consecutive_auto_reply=3,
                default_auto_reply="I'm processing your request...",
                llm_config=self.llm_config
            )

            return user_proxy, assistant

        except Exception as e:
            logger.error(f"Agent initialization failed: {str(e)}")
            raise

    def query_document(self, question: str, top_k: int = 5) -> str:
        """Query document using Groq API with retrieved context"""
        try:
            # 🔍 Retrieve relevant context from vector store
            docs = self.vector_store.similarity_search(question, k=top_k)
            if not docs:
                return "No relevant documents found."

            context = "\n".join([d.page_content for d in docs if hasattr(d, "page_content")])
            if not context.strip():
                return "Retrieved documents lack useful content."

            # 🔥 Query Groq API for a response
            response = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are an AI expert in document analysis."},
                    {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\nAnswer:"}
                ],
                model="mixtral-8x7b-32768",
                temperature=0.2
            )

            if response and hasattr(response, "choices") and response.choices:
                return response.choices[0].message.content.strip()
            else:
                return "No response generated."

        except Exception as e:
            logger.error(f"Query failed: {str(e)}")
            return "Error processing request."

