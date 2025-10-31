import os
from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from state import MealPlanState, UserRequest
from config import GEMINI_MODEL

class TaskDecompositionAgent:
    """
    ユーザーからの自然言語リクエストを解析し、構造化されたUserRequestオブジェクトに変換するエージェント。
    過去の会話履歴も考慮して解析を行います。
    """
    def __init__(self):
        """
        エージェントの初期化。
        GeminiモデルとPydanticパーサーを設定します。
        """
        try:
            self.llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.3)
            self.parser = PydanticOutputParser(pydantic_object=UserRequest)
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", "あなたはユーザーのリクエストを献立生成AIが理解できる形式に変換するアシスタントです。\n"\
                           "過去の会話履歴も考慮し、現在のユーザーの意図を正確に汲み取ってください。\n"\
                           "出力は以下のフォーマットに従ってください:\n{format_instructions}\n"\
                           "期間、食事タイプ、主要食材の好み、予算制約、避けるべき食材、食材の多様性に関する要望を抽出してください。\n"\
                           "もしユーザーが既存の献立やレシピの修正を求めている場合は、modification_targetとmodification_detailsを設定してください。\n"\
                           "期間が指定されていない場合は'1日'と仮定してください。食事タイプが指定されていない場合は'夕食'と仮定してください。"),
                ("human", "過去の会話履歴:\n{chat_history_summary}\n\n現在のユーザーリクエスト:\n{user_request_raw}")
            ])
            self.chain = self.prompt | self.llm | self.parser
        except Exception as e:
            print(f"TaskDecompositionAgentの初期化中にエラーが発生しました: {e}")
            raise

    def run(self, state: MealPlanState) -> Dict[str, Any]:
        """
        ユーザーリクエストを解析し、Stateを更新します。

        Args:
            state (MealPlanState): 現在のLangGraphの状態。

        Returns:
            Dict[str, Any]: 更新されたStateの一部（parsed_input）。
        """
        try:
            # chat_history_summaryがNoneの場合は空文字列を渡す
            chat_history = state.chat_history_summary if state.chat_history_summary else "なし"
            
            parsed_input = self.chain.invoke({
                "user_request_raw": state.user_request_raw,
                "chat_history_summary": chat_history,
                "format_instructions": self.parser.get_format_instructions()
            })
            return {"parsed_input": parsed_input}
        except Exception as e:
            print(f"タスク細分化エージェントの実行中にエラーが発生しました: {e}")
            return {"error_message": f"タスク細分化エラー: {e}"}
