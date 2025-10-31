from typing import Any, Dict
from state import MealPlanState

def format_state_for_display(state: MealPlanState) -> str:
    """
    現在のMealPlanStateを整形して表示用の文字列に変換します。

    Args:
        state (MealPlanState): 現在のLangGraphの状態。

    Returns:
        str: 整形された状態の文字列。
    """
    output = []
    output.append("--- 現在のState ---")
    output.append(f"ユーザーリクエスト: {state.user_request_raw}")
    if state.parsed_input:
        output.append(f"解析された入力: {state.parsed_input.model_dump_json(indent=2)}")
    if state.meal_plan_draft:
        output.append(f"献立計画ドラフト:\n{state.meal_plan_draft.model_dump_json(indent=2)}")
    if state.recipes:
        output.append(f"レシピ:\n{state.recipes.model_dump_json(indent=2)}")
    if state.shopping_list:
        output.append(f"買い物リスト:\n{state.shopping_list.model_dump_json(indent=2)}")
    if state.review_feedback:
        output.append(f"レビューフィードバック: {state.review_feedback}")
    if state.error_message:
        output.append(f"エラーメッセージ: {state.error_message}")
    if state.chat_history_summary:
        output.append(f"会話履歴要約: {state.chat_history_summary}")
    output.append("-------------------")
    return "\n".join(output)

def format_final_ai_response(state: MealPlanState) -> str:
    """
    AIがユーザーに提示する最終出力を整形します。

    Args:
        state (MealPlanState): 現在のLangGraphの状態。

    Returns:
        str: 整形された最終出力の文字列。
    """
    response_parts = []
    if state.meal_plan_draft:
        response_parts.append("### 献立計画 ###")
        for item in state.meal_plan_draft.plan:
            response_parts.append(f"- {item.day}: {item.main_ingredient}を使った{item.cuisine_style} ({item.notes})")
    
    if state.recipes:
        response_parts.append("\n### レシピ ###")
        for recipe in state.recipes.recipes:
            response_parts.append(f"\n#### {recipe.day}の献立: {recipe.menu_name} ####")
            response_parts.append("材料:")
            for ingredient in recipe.ingredients:
                response_parts.append(f"- {ingredient.name}: {ingredient.quantity}")
            response_parts.append("作り方:")
            for i, instruction in enumerate(recipe.instructions):
                response_parts.append(f"{i+1}. {instruction}")

    if state.shopping_list:
        response_parts.append("\n### 買い物リスト ###")
        for item in state.shopping_list.items:
            response_parts.append(f"- {item.category}:")
            for ingredient in item.items:
                response_parts.append(f"  - {ingredient}")

    return "\n".join(response_parts)
