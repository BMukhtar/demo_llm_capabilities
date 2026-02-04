from transformers import AutoTokenizer

# Загружаем токенизаторы
tokenizer_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-235B-A22B-Instruct", trust_remote_code=True)
tokenizer_llama = AutoTokenizer.from_pretrained("nvidia/Llama-3.3-70B-Instruct-FP8")

text_ru = """
Небо затянуло хтонью, и в воздухе повисла промозглая сырость. Мой старый приятель, известный своим скудоумием и любовью к пустословию, сидел напротив и увлечённо рассуждал о превратностях судьбы. Его речь была полна витиеватых оборотов, за которыми скрывалась обыкновенная ахинея.
Я чувствовал, как во мне нарастает сплин. Чтобы хоть как-то отвлечься от этого сумасбродства, я принялся разглядывать кочергу, стоявшую у камина. Внезапно в дверь постучали — это был местный юродивый, чей нелепый вид всегда вызывал у соседей оторопь
"""

# Qwen tokenization
tokens_ru_qwen = tokenizer_qwen.encode(text_ru)

# Llama tokenization
tokens_ru_llama = tokenizer_llama.encode(text_ru)

print("=== Qwen 3-VL ===")
print(f"RU: {len(tokens_ru_qwen)} токенов -> {tokens_ru_qwen}") 

print("\n=== Llama 3.3 70B ===")
print(f"RU: {len(tokens_ru_llama)} токенов -> {tokens_ru_llama}") 

print("\n=== Сравнение ===")
print(f"RU: Qwen {len(tokens_ru_qwen)} vs Llama {len(tokens_ru_llama)} токенов")
