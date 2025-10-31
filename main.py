import os
from state import MealPlanState, UserRequest
from graph import MealChatGraph
from utils import format_state_for_display, format_final_ai_response
from config import MAX_RETRIES

def main():
    """
    献立生成AIアプリケーションのメインエントリーポイント。
    ユーザーからの入力を受け取り、LangGraphを実行し、結果を表示します。
    """
    print("献立生成AIを開始します。終了するには 'exit' と入力してください。")
    
    # 初期状態の作成
    # Pydanticモデルのデフォルト値を考慮して初期化
    current_state = MealPlanState(
        user_request_raw="",
        parsed_input=None,
        meal_plan_draft=None,
        recipes=None,
        shopping_list=None,
        review_feedback=None,
        meal_plan_retry_count=0,
        recipe_retry_count=0,
        error_message=None,
        chat_history_summary=None
    )
    
    # LangGraphの構築
    meal_chat_graph = MealChatGraph()
    app = meal_chat_graph.app

    while True:
        user_input = input("\nあなた: ")
        if user_input.lower() == 'exit':
            print("献立生成AIを終了します。")
            break

        try:
            # ユーザー入力をStateに設定し、既存のchat_history_summaryを引き継ぐ
            current_state.user_request_raw = user_input

            # LangGraphの実行
            # invoke()は最終的なStateの辞書表現を返すため、MealPlanStateオブジェクトに変換する
            result_dict = app.invoke(current_state)
            final_state = MealPlanState(**result_dict)

            # 最終結果の表示
            if final_state.error_message:
                print(f"エラーが発生しました: {final_state.error_message}")
            else:
                print("\nAIからの献立提案:")
                print(format_final_ai_response(final_state))
            
            # 会話履歴の要約を次のターンに引き継ぐ
            current_state.chat_history_summary = final_state.chat_history_summary
            # 次のターンに備えてuser_request_rawをクリア
            current_state.user_request_raw = ""
            # その他の状態もクリア
            current_state.parsed_input = None
            current_state.meal_plan_draft = None
            current_state.recipes = None
            current_state.shopping_list = None
            current_state.review_feedback = None
            current_state.meal_plan_retry_count = 0
            current_state.recipe_retry_count = 0
            current_state.error_message = None

        except Exception as e:
            print(f"アプリケーションの実行中に予期せぬエラーが発生しました: {e}")
            # エラー発生時も会話履歴は引き継がない
            current_state.chat_history_summary = None
            # その他の状態もクリア
            current_state.user_request_raw = ""
            current_state.parsed_input = None
            current_state.meal_plan_draft = None
            current_state.recipes = None
            current_state.shopping_list = None
            current_state.review_feedback = None
            current_state.meal_plan_retry_count = 0
            current_state.recipe_retry_count = 0
            current_state.error_message = None

if __name__ == "__main__":
    main()
