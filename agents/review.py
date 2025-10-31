import os
from typing import Dict, Any, Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from state import MealPlanState, UserRequest
from config import GEMINI_MODEL

class ReviewAgent:
    """
    各エージェントの出力をレビューし、ユーザーの初期要件が満たされているかを確認するエージェント。
    問題があれば、修正指示を出します。
    """
    def __init__(self):
        """
        エージェントの初期化。
        GeminiモデルとJSONパーサーを設定します。
        """
        try:
            self.llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.2)
            self.parser = JsonOutputParser()
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", """
あなたは献立生成AIのレビュー担当者です。
以下のユーザーの初期要望と、現在の生成結果を比較し、問題がないか確認してください。
問題がある場合は、その理由と、どの部分を修正すべきか（例: 献立計画、レシピ）を具体的に指示してください。
出力はJSON形式で、以下のキーを含めてください:
- "status": "ok" または "ng"
- "feedback": 問題がない場合は"問題ありません。"、問題がある場合は具体的なフィードバック
- "retry_target": "meal_plan" または "recipe" または "none" (問題がない場合)

ユーザーの初期要望:\n{parsed_input_json}\n
過去の会話履歴:\n{chat_history_summary}
"""),
                ("human", "レビュー対象:\n{review_target_json}")
            ])
            self.chain = self.prompt | self.llm | self.parser
        except Exception as e:
            print(f"ReviewAgentの初期化中にエラーが発生しました: {e}")
            raise

    def run(self, state: MealPlanState, review_target: Literal["meal_plan", "recipes", "final_output"]) -> Dict[str, Any]:
        """
        指定されたレビュー対象を評価し、Stateを更新します。

        Args:
            state (MealPlanState): 現在のLangGraphの状態。
            review_target (Literal["meal_plan", "recipes", "final_output"]): レビューの対象。

        Returns:
            Dict[str, Any]: 更新されたStateの一部（review_feedback、meal_plan_retry_count、recipe_retry_count）。
        """
        try:
            if not state.parsed_input:
                raise ValueError("parsed_inputがStateに存在しません。レビューできません。")
            
            chat_history = state.chat_history_summary if state.chat_history_summary else "なし"

            review_target_data = None
            if review_target == "meal_plan":
                review_target_data = state.meal_plan_draft.model_dump_json(indent=2) if state.meal_plan_draft else "なし"
            elif review_target == "recipes":
                review_target_data = state.recipes.model_dump_json(indent=2) if state.recipes else "なし"
            elif review_target == "final_output":
                # 最終出力のレビューは、献立、レシピ、買い物リスト全体を対象とする
                review_target_data = {
                    "meal_plan_draft": state.meal_plan_draft.model_dump() if state.meal_plan_draft else None,
                    "recipes": state.recipes.model_dump() if state.recipes else None,
                    "shopping_list": state.shopping_list.model_dump() if state.shopping_list else None,
                }
                review_target_data = str(review_target_data) # JSONOutputParserに渡すため文字列化

            if review_target_data is None:
                raise ValueError(f"レビュー対象 {review_target} のデータがStateに存在しません。")

            review_result = self.chain.invoke({
                "parsed_input_json": state.parsed_input.model_dump_json(indent=2),
                "chat_history_summary": chat_history,
                "review_target_json": review_target_data
            })

            feedback = review_result.get("feedback", "レビュー結果が不明です。")
            status = review_result.get("status", "ng")
            retry_target = review_result.get("retry_target", "none")

            updates = {"review_feedback": feedback}
            if status == "ng":
                if retry_target == "meal_plan":
                    updates["meal_plan_retry_count"] = state.meal_plan_retry_count + 1
                elif retry_target == "recipe":
                    updates["recipe_retry_count"] = state.recipe_retry_count + 1
            
            return updates
        except Exception as e:
            print(f"レビューエージェントの実行中にエラーが発生しました: {e}")
            return {"error_message": f"レビューエラー: {e}"}
