import os
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from state import MealPlanState, ShoppingList, ShoppingListItem
from config import GEMINI_MODEL

class ShoppingListAgent:
    """
    生成されたレシピから必要な食材を抽出し、重複を排除して買い物リストを作成するエージェント。
    """
    def __init__(self):
        """
        エージェントの初期化。
        GeminiモデルとPydanticパーサーを設定します。
        """
        try:
            self.llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.3)
            self.parser = PydanticOutputParser(pydantic_object=ShoppingList)
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """
あなたは買い物リストを作成するアシスタントです。
提供されたレシピのリストから、必要な食材を抽出し、重複を排除してカテゴリ別に整理された買い物リストを作成してください。
出力は以下のフォーマットに従ってください:
{format_instructions}
"""),
                ("human", "レシピのリスト:\n{recipes_json}")
            ])
            self.chain = self.prompt | self.llm | self.parser
        except Exception as e:
            print(f"ShoppingListAgentの初期化中にエラーが発生しました: {e}")
            raise

    def run(self, state: MealPlanState) -> Dict[str, Any]:
        """
        買い物リストを生成し、Stateを更新します。

        Args:
            state (MealPlanState): 現在のLangGraphの状態。

        Returns:
            Dict[str, Any]: 更新されたStateの一部（shopping_list）。
        """
        try:
            if not state.recipes or not state.recipes.recipes:
                raise ValueError("レシピがStateに存在しません。")
            
            shopping_list = self.chain.invoke({
                "recipes_json": state.recipes.model_dump_json(indent=2),
                "format_instructions": self.parser.get_format_instructions()
            })
            return {"shopping_list": shopping_list}
        except Exception as e:
            print(f"買い物リストエージェントの実行中にエラーが発生しました: {e}")
            return {"error_message": f"買い物リスト生成エラー: {e}"}
