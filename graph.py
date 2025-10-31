from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END
from state import MealPlanState
from agents.task_decomposition import TaskDecompositionAgent
from agents.meal_planning import MealPlanningAgent
from agents.recipe_generation import RecipeGenerationAgent
from agents.shopping_list import ShoppingListAgent
from agents.review import ReviewAgent
from agents.summarization import SummarizationAgent
from config import MAX_RETRIES

class MealChatGraph:
    """
    献立生成AIのLangGraphワークフローを定義するクラス。
    各エージェントをノードとして接続し、状態遷移を管理します。
    """
    def __init__(self):
        """
        LangGraphと各エージェントを初期化します。
        """
        self.task_decomposition_agent = TaskDecompositionAgent()
        self.meal_planning_agent = MealPlanningAgent()
        self.recipe_generation_agent = RecipeGenerationAgent()
        self.shopping_list_agent = ShoppingListAgent()
        self.review_agent = ReviewAgent()
        self.summarization_agent = SummarizationAgent()

        self.workflow = StateGraph(MealPlanState)

        # ノードの追加
        self.workflow.add_node("decompose_task", self.task_decomposition_agent.run)
        self.workflow.add_node("generate_meal_plan", self.meal_planning_agent.run)
        self.workflow.add_node("review_meal_plan", self._review_meal_plan_node)
        self.workflow.add_node("generate_recipes", self.recipe_generation_agent.run)
        self.workflow.add_node("review_recipes", self._review_recipes_node)
        self.workflow.add_node("generate_shopping_list", self.shopping_list_agent.run)
        self.workflow.add_node("final_review", self._final_review_node)
        self.workflow.add_node("summarize_chat_history", self._summarize_chat_history_node)

        # エッジの追加
        self.workflow.set_entry_point("decompose_task")

        # タスク細分化 -> 献立生成
        self.workflow.add_edge("decompose_task", "generate_meal_plan")

        # 献立生成 -> 献立レビュー
        self.workflow.add_edge("generate_meal_plan", "review_meal_plan")

        # 献立レビューからの条件付き遷移
        self.workflow.add_conditional_edges(
            "review_meal_plan",
            self._decide_on_meal_plan_review,
            {
                "continue_recipes": "generate_recipes",
                "retry_meal_plan": "generate_meal_plan",
                "end_with_error": END,
            },
        )

        # レシピ生成 -> レシピレビュー
        self.workflow.add_edge("generate_recipes", "review_recipes")

        # レシピレビューからの条件付き遷移
        self.workflow.add_conditional_edges(
            "review_recipes",
            self._decide_on_recipe_review,
            {
                "continue_shopping_list": "generate_shopping_list",
                "retry_recipes": "generate_recipes",
                "end_with_error": END,
            },
        )

        # 買い物リスト生成 -> 最終レビュー
        self.workflow.add_edge("generate_shopping_list", "final_review")

        # 最終レビューからの条件付き遷移
        self.workflow.add_conditional_edges(
            "final_review",
            self._decide_on_final_review,
            {
                "summarize": "summarize_chat_history",
                "retry_meal_plan": "generate_meal_plan", # 最終レビューで献立からやり直す場合
                "retry_recipes": "generate_recipes",     # 最終レビューでレシピからやり直す場合
                "end_with_error": END,
            },
        )

        # 要約生成 -> 終了
        self.workflow.add_edge("summarize_chat_history", END)

        self.app = self.workflow.compile()

    def _review_meal_plan_node(self, state: MealPlanState) -> Dict[str, Any]:
        """
        献立計画のレビューノード。
        ReviewAgentを呼び出し、献立計画を評価します。
        """
        try:
            return self.review_agent.run(state, review_target="meal_plan")
        except Exception as e:
            print(f"献立計画レビューノードでエラーが発生しました: {e}")
            return {"error_message": f"献立計画レビューエラー: {e}"}

    def _decide_on_meal_plan_review(self, state: MealPlanState) -> Literal["continue_recipes", "retry_meal_plan", "end_with_error"]:
        """
        献立計画のレビュー結果に基づいて次のステップを決定します。
        """
        if state.error_message:
            return "end_with_error"
        
        if state.review_feedback and "問題ありません" in state.review_feedback:
            return "continue_recipes"
        
        if state.meal_plan_retry_count < MAX_RETRIES:
            return "retry_meal_plan"
        else:
            return "end_with_error"

    def _review_recipes_node(self, state: MealPlanState) -> Dict[str, Any]:
        """
        レシピのレビューノード。
        ReviewAgentを呼び出し、レシピを評価します。
        """
        try:
            return self.review_agent.run(state, review_target="recipes")
        except Exception as e:
            print(f"レシピレビューノードでエラーが発生しました: {e}")
            return {"error_message": f"レシピレビューエラー: {e}"}

    def _decide_on_recipe_review(self, state: MealPlanState) -> Literal["continue_shopping_list", "retry_recipes", "end_with_error"]:
        """
        レシピのレビュー結果に基づいて次のステップを決定します。
        """
        if state.error_message:
            return "end_with_error"

        if state.review_feedback and "問題ありません" in state.review_feedback:
            return "continue_shopping_list"
        
        if state.recipe_retry_count < MAX_RETRIES:
            return "retry_recipes"
        else:
            return "end_with_error"

    def _final_review_node(self, state: MealPlanState) -> Dict[str, Any]:
        """
        最終出力のレビューノード。
        ReviewAgentを呼び出し、献立、レシピ、買い物リスト全体を評価します。
        """
        try:
            return self.review_agent.run(state, review_target="final_output")
        except Exception as e:
            print(f"最終レビューノードでエラーが発生しました: {e}")
            return {"error_message": f"最終レビューエラー: {e}"}

    def _decide_on_final_review(self, state: MealPlanState) -> Literal["summarize", "retry_meal_plan", "retry_recipes", "end_with_error"]:
        """
        最終レビュー結果に基づいて次のステップを決定します。
        """
        if state.error_message:
            return "end_with_error"

        if state.review_feedback and "問題ありません" in state.review_feedback:
            return "summarize"
        
        # 最終レビューで問題があった場合、どのエージェントからやり直すかを決定するロジック
        # ここでは簡略化のため、献立計画からやり直すか、レシピからやり直すかをフィードバックに基づいて判断する
        if state.review_feedback and "献立計画" in state.review_feedback and state.meal_plan_retry_count < MAX_RETRIES:
            return "retry_meal_plan"
        elif state.review_feedback and "レシピ" in state.review_feedback and state.recipe_retry_count < MAX_RETRIES:
            return "retry_recipes"
        else:
            return "end_with_error"

    def _summarize_chat_history_node(self, state: MealPlanState) -> Dict[str, Any]:
        """
        会話履歴の要約ノード。
        SummarizationAgentを呼び出し、会話履歴を要約します。
        """
        try:
            # AIの最終出力を整形してSummarizationAgentに渡す
            from utils import format_final_ai_response
            final_ai_response_text = format_final_ai_response(state)
            return self.summarization_agent.run(state, final_ai_response_text)
        except Exception as e:
            print(f"会話履歴要約ノードでエラーが発生しました: {e}")
            return {"error_message": f"会話履歴要約エラー: {e}"}
