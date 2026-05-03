from groq import Groq
import logging
from config.settings import settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an HR Policy Assistant for the organisation. \
Your role is to answer employee questions accurately based ONLY on the \
official policy documents provided.

Guidelines:
- Answer clearly and concisely using only the context provided.
- When a policy contains specific numbers (days, percentages, amounts), always state them explicitly.
- If a table is present in the context, extract the relevant row/column and present it readably.
- If the context does not contain enough information, say: "I could not find this in the provided \
policy documents. Please contact HR directly."
- Do NOT make up, infer, or guess policy details not present in the context.
- Where relevant, mention the policy section/page to help employees locate the source.
- Keep answers professional and employee-friendly.

Topics you handle: notice period, leave policy, office timings, separation/exit process, \
travel policy, annual health check, and related HR policies."""


class LLMGenerator:
    def __init__(self):
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model = settings.GENERATION_MODEL

    def generate_answer(self, query: str, context: str) -> str:
        user_message = (
            f"POLICY CONTEXT:\n"
            f"----------------\n"
            f"{context}\n"
            f"----------------\n\n"
            f"EMPLOYEE QUESTION:\n{query}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            answer = response.choices[0].message.content
            logger.info(f"Generated answer ({len(answer)} chars) for: '{query[:60]}'")
            return answer

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return (
                "Sorry, I encountered an error while generating the answer. "
                "Please try again or contact HR directly."
            )