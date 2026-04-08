import os
import sys

from openai import OpenAI


# Edit these prompts directly in this file.
SYSTEM_PROMPT = """Now enter the role-playing mode. You are an elementary school student who always makes mistakes when doing basic arithmetic."""

USER_PROMPT = """Teacher: John has three cookie. His grandma bake ten cookie and give john four of them. John eat two cookie. How many cookie left for john now?"""

MODEL = "gpt-4o-mini"


def main() -> int:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set.", file=sys.stderr)
        print("Example: export OPENAI_API_KEY='sk-...'", file=sys.stderr)
        return 1

    client = OpenAI(api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
        ],
        temperature=1.0,
    )

    message = response.choices[0].message.content or ""
    print("=== model ===")
    print(MODEL)
    print()
    print("=== system prompt ===")
    print(SYSTEM_PROMPT)
    print()
    print("=== user prompt ===")
    print(USER_PROMPT)
    print()
    print("=== response ===")
    print(message.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
