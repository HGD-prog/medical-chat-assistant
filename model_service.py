import os
import dashscope
from dashscope import Generation, MultiModalConversation
from dashscope.api_entities.dashscope_response import Role

API_KEY = "sk-e07917feff1f4f9aaa8cfd551138d24b"
dashscope.api_key = API_KEY

def medical_text_consult(prompt, history=None):
    if history is None:
        history = []
    system = {"role": Role.SYSTEM, "content": "你是专业全科医师，回答专业、严谨、温和。"}
    messages = [system] + history + [{"role": "user", "content": prompt}]
    try:
        r = Generation.call(model="qwen-turbo", messages=messages, result_format="message", temperature=0.2)
        return r.output.choices[0].message.content
    except:
        return "❌ 服务异常"

def medical_image_consult(img_path, question):
    if not os.path.exists(img_path):
        return "❌ 图片不存在"
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"file://{os.path.abspath(img_path)}"},
                {"text": f"你是专业医生，帮我解读：{question}"}
            ]
        }
    ]
    try:
        r = MultiModalConversation.call(model="qwen-vl-plus", messages=messages)
        return r.output.choices[0].message.content[0]["text"]
    except:
        return "❌ 分析失败"