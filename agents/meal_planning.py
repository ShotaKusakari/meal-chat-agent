import os
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from state import MealPlanState, MealPlanItem, UserRequest, MealPlanDraft
from config import GEMINI_MODEL

class MealPlanningAgent:
    """
    解析されたユーザーリクエストに基づき、献立の骨子を計画するエージェント。
    食材の偏りや予算制約を考慮します。
    """
    def __init__(self):
        """
        エージェントの初期化。
        GeminiモデルとPydanticパーサーを設定します。
        """
        try:
            self.llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.7)
            self.parser = PydanticOutputParser(pydantic_object=MealPlanDraft)
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """
あなたは献立計画を立てるアシスタントです。
ユーザーの要望と過去の会話履歴を考慮し、指定された期間の夕食の献立の骨子を計画してください。
特に、安価な食材を優先し、食材の偏りがないように多様な食材を組み合わせてください。
出力は以下のフォーマットに従ってください:
{format_instructions}
各項目には、曜日、主要食材、料理のスタイル、簡単なメモを含めてください。
もし修正リクエストがある場合は、その内容を考慮して献立を再計画してください。
"""),
                ("human", "過去の会話履歴:\n{chat_history_summary}\n\nユーザーの要望:\n{parsed_input}")
            ])
            self.chain = self.prompt | self.llm | self.parser
        except Exception as e:
            print(f"MealPlanningAgentの初期化中にエラーが発生しました: {e}")
            raise

    def run(self, state: MealPlanState) -> Dict[str, Any]:
        """
        献立計画を生成し、Stateを更新します。

        Args:
            state (MealPlanState): 現在のLangGraphの状態。

        Returns:
            Dict[str, Any]: 更新されたStateの一部（meal_plan_draft）。
        """
        try:
            if not state.parsed_input:
                raise ValueError("parsed_inputがStateに存在しません。")
            
            chat_history = state.chat_history_summary if state.chat_history_summary else "なし"

            meal_plan_draft = self.chain.invoke({
                "parsed_input": state.parsed_input.model_dump_json(indent=2),
                "chat_history_summary": chat_history,
                "format_instructions": self.parser.get_format_instructions()
            })
            return {"meal_plan_draft": meal_plan_draft}
        except Exception as e:
            print(f"献立生成エージェントの実行中にエラーが発生しました: {e}")
            return {"error_message": f"献立生成エラー: {e}"}
