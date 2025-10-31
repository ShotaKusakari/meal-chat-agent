import os
from typing import Dict, Any, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from state import MealPlanState
from config import GEMINI_MODEL

class SummarizationAgent:
    """
    ユーザーの入力、AIの出力、既存の会話要約を組み合わせて、新しい会話要約を生成するエージェント。
    """
    def __init__(self):
        """
        エージェントの初期化。
        Geminiモデルと文字列パーサーを設定します。
        """
        try:
            self.llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.1)
            self.parser = StrOutputParser()
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """
あなたは会話履歴を要約するアシスタントです。
以下の情報に基づいて、これまでの会話の重要なポイントを簡潔に要約してください。
ユーザーは献立生成AIと会話しています。
"""),
                ("human", """
これまでの会話の要約:
{existing_summary}

今回のユーザーの入力:
{user_input}

今回のAIの出力:
{ai_output}

新しい会話の要約:
""")
            ])
            self.chain = self.prompt | self.llm | self.parser
        except Exception as e:
            print(f"SummarizationAgentの初期化中にエラーが発生しました: {e}")
            raise

    def run(self, state: MealPlanState, final_ai_response_text: str) -> Dict[str, Any]:
        """
        会話履歴を要約し、Stateを更新します。

        Args:
            state (MealPlanState): 現在のLangGraphの状態。
            final_ai_response_text (str): 今回のターンでのAIの最終出力。

        Returns:
            Dict[str, Any]: 更新されたStateの一部（chat_history_summary）。
        """
        try:
            existing_summary = state.chat_history_summary if state.chat_history_summary else "なし"
            
            new_summary = self.chain.invoke({
                "existing_summary": existing_summary,
                "user_input": state.user_request_raw,
                "ai_output": final_ai_response_text
            })
            return {"chat_history_summary": new_summary}
        except Exception as e:
            print(f"要約エージェントの実行中にエラーが発生しました: {e}")
            return {"error_message": f"要約エラー: {e}"}
