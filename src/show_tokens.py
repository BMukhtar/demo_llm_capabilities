from transformers import AutoTokenizer

# Загружаем токенизатор Qwen-VL
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-235B-A22B-Instruct", trust_remote_code=True)

text_en = "Net Profit"
text_ru = "Чистая прибыль"

tokens_en = tokenizer.encode(text_en)
tokens_ru = tokenizer.encode(text_ru)

# Decode each token ID to readable text
tokens_en_decoded = [tokenizer.decode([tid]) for tid in tokens_en]
tokens_ru_decoded = [tokenizer.decode([tid]) for tid in tokens_ru]

print(f"EN: {len(tokens_en)} токенов -> {tokens_en}")
print(f"EN tokens (decoded): {tokens_en_decoded}")

print(f"\nRU: {len(tokens_ru)} токенов -> {tokens_ru}") 
print(f"RU tokens (decoded): {tokens_ru_decoded}") 

"""
Вывод:
EN: 2 токенов -> [6954, 57782]
EN tokens (decoded): ['Net', ' Profit']

RU: 6 токенов -> [72819, 34011, 35397, 36305, 125604, 28018]
RU tokens (decoded): ['Ч', 'ист', 'ая', ' при', 'бы', 'ль']
"""
