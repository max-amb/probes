from transformers import pipeline


def main():
    generator = pipeline("text-generation", model="gpt2")
    prompt = input("Enter a prompt: ")
    result = generator(prompt, max_new_tokens=1000)[0]["generated_text"]
    print(result)


if __name__ == "__main__":
    main()
