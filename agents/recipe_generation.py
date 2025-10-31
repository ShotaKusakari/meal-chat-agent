import os
from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from state import MealPlanState, Recipe, Recipes
from config import GEMINI_MODEL

class RecipeGenerationAgent:
    """
    献立計画の各項目に基づき、具体的なレシピ（メニュー名、材料、作り方）を生成するエージェント。
    安価な食材を優先し、一般的なレシピを生成します。
    """
    def __init__(self):
        """
        エージェントの初期化。
        GeminiモデルとPydanticパーサーを設定します。
        """
        try:
            self.llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.7)
            self.parser = PydanticOutputParser(pydantic_object=Recipes)
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """
あなたはレシピを生成するアシスタントです。
献立計画の各項目に基づき、具体的なレシピ（メニュー名、材料、作り方）を生成してください。
安価な食材を優先し、一般的な家庭で作りやすいレシピを考案してください。
出力は以下のフォーマットに従ってください:
{format_instructions}
もし修正リクエストがある場合は、その内容を考慮してレシピを再生成してください。
"""),
                ("human", "過去の会話履歴:\n{chat_history_summary}\n\n献立計画:\n{meal_plan_item_json}")
            ])
            self.chain = self.prompt | self.llm | self.parser
        except Exception as e:
            print(f"RecipeGenerationAgentの初期化中にエラーが発生しました: {e}")
            raise

    def run(self, state: MealPlanState) -> Dict[str, Any]:
        """
        レシピを生成し、Stateを更新します。

        Args:
            state (MealPlanState): 現在のLangGraphの状態。

        Returns:
            Dict[str, Any]: 更新されたStateの一部（recipes）。
        """
        try:
            if not state.meal_plan_draft or not state.meal_plan_draft.plan:
                raise ValueError("meal_plan_draftがStateに存在しません。")
            
            chat_history = state.chat_history_summary if state.chat_history_summary else "なし"
            generated_recipes = []

            for item in state.meal_plan_draft.plan:
                # 各献立項目に対してレシピを生成
                recipes_for_item = self.chain.invoke({
                    "meal_plan_item_json": item.model_dump_json(indent=2),
                    "chat_history_summary": chat_history,
                    "format_instructions": self.parser.get_format_instructions()
                })
                generated_recipes.extend(recipes_for_item.recipes) # Recipesオブジェクトからリストを取り出す
            
            return {"recipes": Recipes(recipes=generated_recipes)}
        except Exception as e:
            print(f"レシピ生成エージェントの実行中にエラーが発生しました: {e}")
            return {"error_message": f"レシピ生成エラー: {e}"}
