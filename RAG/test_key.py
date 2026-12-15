from portkey_ai import Portkey
from app.config import settings

# this file is to test the connection and slug's which are configured from portkey
# groq will keep on decommisioning few models so if the model you use is in it you need to change the model in the config file
client = Portkey(
    api_key=settings.PORTKEY_API_KEY
)


def test_provider(model):
    print(f"\nTesting: {model}")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with exactly: hello"
                }
            ],
            max_tokens=10,
        )

        print("SUCCESS:", response.choices[0].message.content)

    except Exception as e:
        print("FAILED:", e)


test_provider("@sai-krishna/openai/gpt-oss-120b")
test_provider("@sai-krishna2/openai/gpt-oss-120b")