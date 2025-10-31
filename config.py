import os
from dotenv import load_dotenv

load_dotenv()

# Gemini APIキーを環境変数から取得
# os.environ["GOOGLE_API_KEY"]にセットすることで、LangChainが自動的に利用します。
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY is None:
    raise ValueError("GEMINI_API_KEY環境変数が設定されていません。")
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# 使用するGeminiモデル
GEMINI_MODEL = "gemini-2.5-flash-lite"

# 各エージェントの再試行最大回数
MAX_RETRIES = 3
