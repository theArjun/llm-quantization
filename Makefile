.PHONY: download convert-fp16 convert-int8 convert-int4 generate-fp16 generate-int8 generate-int4

PROMPT ?= Explain how Python decorators work.

download:
	hf download Qwen/Qwen2.5-1.5B-Instruct \
		--local-dir ./models/qwen-original

convert-fp16:
	mlx_lm.convert \
		--hf-path ./models/qwen-original \
		--mlx-path ./models/qwen-fp16 \
		--dtype float16

convert-int8:
	mlx_lm.convert \
		--hf-path ./models/qwen-original \
		--mlx-path ./models/qwen-int8 \
		--quantize \
		--q-bits 8

convert-int4:
	mlx_lm.convert \
		--hf-path ./models/qwen-original \
		--mlx-path ./models/qwen-int4 \
		--quantize \
		--q-bits 4

generate-fp16 generate-int8 generate-int4: generate-%:
	mlx_lm.generate \
		--model ./models/qwen-$* \
		--prompt "$(PROMPT)" \
		--max-tokens 150
