from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

# ユーザーからのリクエストを構造化したもの
class UserRequest(BaseModel):
    period: Optional[str] = Field(None, description="例: '1週間', '5日間', '1日'")
    meal_type: Optional[str] = Field(None, description="例: '夕食'")
    main_ingredients_preference: Optional[List[str]] = Field(None, description="例: ['鶏肉', '野菜']")
    budget_constraint: Optional[str] = Field(None, description="例: '安価'")
    avoid_ingredients: Optional[List[str]] = Field(None, description="例: ['魚']")
    ingredient_diversity_preference: Optional[bool] = Field(None, description="例: True")
    modification_target: Optional[str] = Field(None, description="修正リクエストの場合、どの部分を修正したいかを示すフィールド。例: 'meal_plan', 'recipe', 'shopping_list'")
    modification_details: Optional[str] = Field(None, description="修正リクエストの詳細。例: '月曜日の献立を和食に変更', '鶏むね肉のレシピを簡単なものに'")

# 献立計画の各項目
class MealPlanItem(BaseModel):
    day: str = Field(..., description="例: '月曜'")
    main_ingredient: str = Field(..., description="例: '鶏肉'")
    cuisine_style: str = Field(..., description="例: '和食'")
    notes: str = Field(..., description="例: '安価で簡単なもの'")

# 献立計画のドラフト全体をラップするPydanticモデル
class MealPlanDraft(BaseModel):
    plan: List[MealPlanItem] = Field(..., description="献立計画のアイテムのリスト")

# レシピの材料
class RecipeIngredient(BaseModel):
    name: str = Field(..., description="例: '鶏むね肉'")
    quantity: str = Field(..., description="例: '300g'")

# 各日のレシピ
class Recipe(BaseModel):
    day: str = Field(..., description="例: '月曜'")
    menu_name: str = Field(..., description="例: '鶏むね肉の照り焼き'")
    ingredients: List[RecipeIngredient]
    instructions: List[str]

# レシピのリスト全体をラップするPydanticモデル
class Recipes(BaseModel):
    recipes: List[Recipe] = Field(..., description="レシピのリスト")

# 買い物リストの項目
class ShoppingListItem(BaseModel):
    category: str = Field(..., description="例: '肉', '野菜', '調味料'")
    items: List[str]

# 買い物リスト全体をラップするPydanticモデル
class ShoppingList(BaseModel):
    items: List[ShoppingListItem] = Field(..., description="買い物リストのアイテムのリスト")

# LangGraphの全体の状態
class MealPlanState(BaseModel):
    user_request_raw: str = Field(..., description="ユーザーの元の入力（修正リクエストも含む）")
    parsed_input: Optional[UserRequest] = Field(None, description="タスク細分化エージェントの出力")
    meal_plan_draft: Optional[MealPlanDraft] = Field(None, description="献立生成エージェントの出力")
    recipes: Optional[Recipes] = Field(None, description="各日のレシピ情報")
    shopping_list: Optional[ShoppingList] = Field(None, description="最終的な買い物リスト")
    review_feedback: Optional[str] = Field(None, description="レビューエージェントからのフィードバック（最新のもの）")
    meal_plan_retry_count: int = Field(0, description="献立生成の再試行回数")
    recipe_retry_count: int = Field(0, description="レシピ生成の再試行回数")
    error_message: Optional[str] = Field(None, description="エラーメッセージ")
    chat_history_summary: Optional[str] = Field(None, description="過去の会話の要約（LLMで生成）")
