import os
import sys
import yaml
import openai

PROMPT_TEMPLATE_PATH = "prompt_template.txt"


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_prompt(novel_text):
    with open(PROMPT_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        template = f.read()
    return template.replace("{{novel_text}}", novel_text)


def call_llm(prompt):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置 OPENAI_API_KEY 环境变量")

    client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": "你是一个小说转剧本的助手。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=2500,
    )

    message = response.choices[0].message
    if isinstance(message, dict):
        return message.get("content", "").strip()
    return getattr(message, "content", "").strip()


def save_yaml(output_path, yaml_text):
    try:
        data = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise RuntimeError(f"生成结果不是有效 YAML：{exc}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)
    return data


def main():
    if len(sys.argv) != 3:
        print("用法: python app.py <input_novel.txt> <output_script.yaml>")
        sys.exit(1)

    input_path, output_path = sys.argv[1], sys.argv[2]
    novel_text = load_text(input_path)
    prompt = build_prompt(novel_text)
    print("正在调用大语言模型生成剧本 YAML，请稍候...\n")
    yaml_text = call_llm(prompt)
    save_yaml(output_path, yaml_text)
    print(f"生成完成：{output_path}")


if __name__ == "__main__":
    main()
